# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict, Tuple, Union

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

from torchao.prototype.blockwise_fp8_training.kernels import (
    quant_kernel_configs_with_groups,
)

EPS = 1e-12
quant_kernel_configs = [
    triton.Config({}, num_warps=4, num_stages=2),
    triton.Config({}, num_warps=8, num_stages=2),
]
MAX_FP8_E4M3 = 448.0
MIN_FP8_E4M3 = -448.0


@triton.autotune(configs=quant_kernel_configs, key=["M", "N"])
@triton.jit
def triton_fp8_blockwise_moe_weight_quant_rhs_kernel(
    x_ptr,
    x_stride_expert,
    x_stride_out,
    x_stride_in,
    y_ptr,
    y_stride_expert,
    y_stride_out,
    y_stride_in,
    s_ptr,
    s_stride_expert,
    s_stride_out,
    s_stride_in,
    E: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_e = tl.program_id(axis=0)
    pid_m = tl.program_id(axis=1)
    pid_n = tl.program_id(axis=2)

    offs_m = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    x_ptr_e = x_ptr + pid_e * x_stride_expert
    y_ptr_e = y_ptr + pid_e * y_stride_expert

    x_offsets = offs_m[:, None] * x_stride_out + offs_n[None, :] * x_stride_in
    y_offsets = offs_m[:, None] * y_stride_out + offs_n[None, :] * y_stride_in

    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x = tl.load(x_ptr_e + x_offsets, mask=x_mask)

    amax = tl.clamp(tl.max(tl.abs(x)), min=EPS, max=float("inf")).to(tl.float64)
    scale = (448.0 / amax).to(tl.float32)
    y = x * scale
    y = tl.clamp(y, min=-448.0, max=448.0).to(y_ptr.dtype.element_ty)

    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(y_ptr_e + y_offsets, y, mask=y_mask)

    s_offset = pid_e * s_stride_expert + pid_m * s_stride_out + pid_n * s_stride_in
    tl.store(s_ptr + s_offset, tl.div_rn(1.0, scale))


@triton_op("torchao::triton_fp8_blockwise_moe_weight_quant_rhs", mutates_args={})
def triton_fp8_blockwise_moe_weight_quant_rhs(
    x: torch.Tensor, block_size: int = 128, dtype: torch.dtype = torch.float8_e4m3fn
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 3, "Input tensor must have 3 dimensions (experts, d_out, d_in)"

    experts, d_out, d_in = x.shape
    assert d_out % block_size == 0 and d_in % block_size == 0, (
        f"d_out and d_in must be divisible by block_size (block_size={block_size})"
    )
    assert dtype in [torch.float8_e4m3fn], "dtype must be torch.float8_e4m3fn"

    y = torch.empty_like(x, dtype=dtype)

    m_blocks = triton.cdiv(d_out, block_size)
    n_blocks = triton.cdiv(d_in, block_size)
    s = torch.empty(
        (experts, m_blocks, n_blocks),
        dtype=torch.float32,
        device=x.device,
    )

    grid = lambda meta: (
        experts,
        triton.cdiv(d_out, meta["BLOCK_SIZE"]),
        triton.cdiv(d_in, meta["BLOCK_SIZE"]),
    )

    wrap_triton(triton_fp8_blockwise_moe_weight_quant_rhs_kernel)[grid](
        x,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        y,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        s,
        s.stride(0),
        s.stride(1),
        s.stride(2),
        experts,
        d_out,
        d_in,
        BLOCK_SIZE=block_size,
        EPS=EPS,
    )
    return y, s


def _blockwise_fp8_quantize_moe_loop(
    x: torch.Tensor,
    block_size: int,
    dtype: torch.dtype,
    y_out: torch.Tensor,
    s_out: torch.Tensor,
) -> None:
    experts, d_out, d_in = x.shape
    m_blocks = (d_out + block_size - 1) // block_size
    n_blocks = (d_in + block_size - 1) // block_size

    for expert in range(experts):
        for m_block in range(m_blocks):
            m_start = m_block * block_size
            m_stop = min(m_start + block_size, d_out)
            for n_block in range(n_blocks):
                n_start = n_block * block_size
                n_stop = min(n_start + block_size, d_in)

                block = x[expert, m_start:m_stop, n_start:n_stop]
                if block.numel() == 0:
                    continue

                amax = torch.clamp(block.abs().float().amax(), min=EPS)
                scale = MAX_FP8_E4M3 / amax
                quant_block = torch.clamp(
                    block * scale,
                    min=MIN_FP8_E4M3,
                    max=MAX_FP8_E4M3,
                ).to(dtype)

                y_out[expert, m_start:m_stop, n_start:n_stop].copy_(quant_block)
                s_out[expert, m_block, n_block] = (1.0 / scale).to(torch.float32)


def reference_fp8_blockwise_moe_weight_quant_rhs(
    x: torch.Tensor, block_size: int = 128, dtype: torch.dtype = torch.float8_e4m3fn
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert x.dim() == 3, "Input tensor must have 3 dimensions (experts, d_out, d_in)"

    experts, d_out, d_in = x.shape
    assert d_out % block_size == 0 and d_in % block_size == 0, (
        f"d_out and d_in must be divisible by block_size (block_size={block_size})"
    )
    assert dtype in [torch.float8_e4m3fn], "dtype must be torch.float8_e4m3fn"

    y = torch.empty_like(x, dtype=dtype)
    m_blocks = (d_out + block_size - 1) // block_size
    n_blocks = (d_in + block_size - 1) // block_size
    s = torch.empty(
        (experts, m_blocks, n_blocks),
        dtype=torch.float32,
        device=x.device,
    )

    _blockwise_fp8_quantize_moe_loop(
        x=x,
        block_size=block_size,
        dtype=dtype,
        y_out=y,
        s_out=s,
    )
    return y, s

    # below is the reference implementation uinsg deep_gemm.utils.per_block_cast_to_fp8
    # B_t = x
    # num_groups, n, k = B_t.shape
    # device = B_t.device
    # from deep_gemm.utils import per_block_cast_to_fp8

    # B_t_scaled = torch.empty_like(B_t, dtype=torch.float8_e4m3fn)
    # scale_rows = (n + 127) // 128
    # scale_cols = (k + 127) // 128
    # B_t_scales = torch.empty(
    #     (num_groups, scale_rows, scale_cols),
    #     device=device,
    #     dtype=torch.float32,
    # )
    # for group in range(num_groups):
    #     quantized, scales = per_block_cast_to_fp8(
    #         B_t[group], use_ue8m0=False
    #     )
    #     B_t_scaled[group] = quantized
    #     B_t_scales[group] = scales

    # return B_t_scaled, B_t_scales


def compare_moe_quant_results(
    x: torch.Tensor,
    block_size: int = 128,
    dtype: torch.dtype = torch.float8_e4m3fn,
    scale_atol: float = 1e-6,
    scale_rtol: float = 1e-6,
) -> Dict[str, Union[bool, float]]:
    y_kernel, s_kernel = triton_fp8_blockwise_moe_weight_quant_rhs(
        x, block_size=block_size, dtype=dtype
    )
    y_ref, s_ref = reference_fp8_blockwise_moe_weight_quant_rhs(
        x, block_size=block_size, dtype=dtype
    )

    scales_diff = (s_kernel - s_ref).abs()

    return {
        "y_equal": torch.equal(y_kernel, y_ref),
        "s_close": torch.allclose(s_kernel, s_ref, atol=scale_atol, rtol=scale_rtol),
        "max_scale_diff": scales_diff.max().item(),
        "y_stride_match_input": y_kernel.stride() == x.stride(),
        "s_stride_match_ref": s_kernel.stride() == s_ref.stride(),
    }


# --- Transposed RHS (MoE): (E, M, N) -> (E, N, M) with column-major inner layout
# --- K-major Transposed RHS (MoE): x(E, N, K) -> y(E, K, N), inner K-major (stride_K=1, stride_N=K)


@triton.autotune(configs=quant_kernel_configs, key=["K", "N"])
@triton.jit
def triton_fp8_blockwise_moe_weight_quant_transposed_rhs_kernel(
    x_ptr,
    x_stride_e,
    x_stride_n,
    x_stride_k,  # x: (E, N, K)
    y_ptr,
    y_stride_e,
    y_stride_k,
    y_stride_n,  # y: (E, K, N) with K-major (stride_k=1, stride_n=K)
    s_ptr,
    s_stride_e,
    s_stride_kb,
    s_stride_nb,  # s: (E, Kb, Nb) with Nb-major (stride_nb=1, stride_kb=Nb)
    E: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EPS: tl.constexpr,
):
    pid_e = tl.program_id(axis=0)
    pid_k = tl.program_id(axis=1)
    pid_n = tl.program_id(axis=2)

    offs_k = pid_k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_n = pid_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Base pointers per expert
    x_base = x_ptr + pid_e * x_stride_e
    y_base = y_ptr + pid_e * y_stride_e

    # Load a (K x N) tile (rows=k, cols=n) from x(E,N,K) using strides (n,k)
    x_offsets = offs_k[:, None] * x_stride_k + offs_n[None, :] * x_stride_n
    x_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
    x_tile = tl.load(x_base + x_offsets, mask=x_mask)

    max_fp8_e4m3 = 448.0
    min_fp8_e4m3 = -448.0

    # Per-tile amax → scale (FP8 e4m3fn); clamp range from your constants
    amax = tl.clamp(tl.max(tl.abs(x_tile)), min=EPS, max=float("inf")).to(tl.float64)
    scale = (max_fp8_e4m3 / amax).to(tl.float32)

    y_tile = x_tile * scale
    y_tile = tl.clamp(y_tile, min=min_fp8_e4m3, max=max_fp8_e4m3).to(
        y_ptr.dtype.element_ty
    )

    y_tile_T = tl.trans(y_tile)  # (n, k)
    mask_T = tl.trans(x_mask)  # (n, k)

    # Store to y at (k, n) with K-major inner layout
    y_offsets = offs_n[:, None] * y_stride_n + offs_k[None, :] * y_stride_k
    tl.store(y_base + y_offsets, y_tile_T, mask=mask_T)

    # Store inverse scale into s with Nb-major block indexing: (Kb, Nb) strides (Nb, 1)
    s_off = pid_e * s_stride_e + pid_k * s_stride_kb + pid_n * s_stride_nb
    tl.store(s_ptr + s_off, tl.div_rn(1.0, scale))


@triton_op(
    "torchao::triton_fp8_blockwise_moe_weight_quant_transposed_rhs", mutates_args={}
)
def triton_fp8_blockwise_moe_weight_quant_transposed_rhs(
    x: torch.Tensor, block_size: int = 128, dtype: torch.dtype = torch.float8_e4m3fn
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
      x: (E, N, K)  == B_t
    Returns:
      y: (E, K, N) FP8 with K-major inner layout (stride_K = 1, stride_N = K)
      s: (E, Kb, Nb) per-block inverse scales with Nb-major layout (stride_Nb = 1)
    """
    assert x.dim() == 3, "Expected (experts, N, K)"
    E, N, K = x.shape
    assert (N % block_size == 0) and (K % block_size == 0), (
        f"N and K must be divisible by block_size (block_size={block_size})"
    )
    assert dtype in [torch.float8_e4m3fn], "dtype must be torch.float8_e4m3fn"

    # Allocate K-major output (E, K, N): per-expert stride, then stride_K=1, stride_N=K
    y = torch.empty((E, K, N), dtype=dtype, device=x.device)
    y = y.as_strided(y.size(), (K * N, N, 1))

    # Per-block inverse scales: (E, Kb, Nb) with Nb-major inner layout
    k_blocks = (K + block_size - 1) // block_size
    n_blocks = (N + block_size - 1) // block_size
    s = torch.empty((E, k_blocks, n_blocks), dtype=torch.float32, device=x.device)
    s = s.as_strided(s.size(), (k_blocks * n_blocks, n_blocks, 1))  # Nb-major

    grid = lambda meta: (
        E,
        triton.cdiv(K, meta["BLOCK_SIZE"]),
        triton.cdiv(N, meta["BLOCK_SIZE"]),
    )

    wrap_triton(triton_fp8_blockwise_moe_weight_quant_transposed_rhs_kernel)[grid](
        x,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        y,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        s,
        s.stride(0),
        s.stride(1),
        s.stride(2),
        E,
        K,
        N,
        BLOCK_SIZE=block_size,
        EPS=EPS,
    )
    return y, s


# --- Transposed RHS: activation quantisation ---------------------------------
@triton.autotune(configs=quant_kernel_configs_with_groups, key=["K"])
@triton.jit
def triton_fp8_blockwise_act_quant_rhs_kernel_T(
    x_ptr,
    x_stride_dim_0,
    x_stride_dim_1,
    y_ptr,
    y_stride_dim_0,
    y_stride_dim_1,
    s_ptr,
    s_stride_dim_0,
    s_stride_dim_1,
    M,  # rows of X
    K: tl.constexpr,  # cols of X
    BLOCK_SIZE: tl.constexpr,  # scaling group along K (block_size)
    NUM_GROUPS: tl.constexpr,  # parallelisation along K
    EPS: tl.constexpr,
):
    """
    Read X in row-major (M x K).
    Write Y as transposed dims (K x M) in column-major (RHS layout).
    Write scales S as (K, ceil_div(M, BLOCK_SIZE)) in column-major: index by (k, m_block).
    """
    # Program ids (match your transposed-LHS kernel’s tiling). :
    pid_m = tl.program_id(axis=0)  # blocks over M (BLOCK_SIZE rows at a time)
    pid_k = tl.program_id(axis=1)  # groups over K (NUM_GROUPS cols at a time)

    # Load (BLOCK_SIZE x NUM_GROUPS) tile from X (row-major).
    m_offs = pid_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    k_offs = pid_k * NUM_GROUPS + tl.arange(0, NUM_GROUPS)
    x_offs = m_offs[:, None] * x_stride_dim_0 + k_offs[None, :] * x_stride_dim_1
    x_mask = (m_offs[:, None] < M) & (k_offs[None, :] < K)
    x = tl.load(x_ptr + x_offs, mask=x_mask)

    # FP8 e4m3 scaling (column-wise over the tile).
    max_fp8_e4m3 = 448.0
    min_fp8_e4m3 = -448.0
    amax = tl.clamp(tl.max(tl.abs(x), axis=0), min=EPS, max=float("inf")).to(tl.float64)
    scale = (max_fp8_e4m3 / amax).to(tl.float32)  # shape: (NUM_GROUPS,)
    y_tile = x * scale[None, :]
    y_tile = tl.clamp(y_tile, min=min_fp8_e4m3, max=max_fp8_e4m3).to(
        y_ptr.dtype.element_ty
    )

    # Store Y with transposed dims (K x M) in column-major (same addressing as transposed-LHS).
    y_offs = k_offs[:, None] * y_stride_dim_0 + m_offs[None, :] * y_stride_dim_1
    y_mask = (k_offs[:, None] < K) & (m_offs[None, :] < M)
    tl.store(y_ptr + y_offs, y_tile.trans(1, 0), mask=y_mask)

    # Write reciprocal scales S(k, m_block) in column-major (stride (1, K)).
    scale_k_offs = k_offs  # along K
    scale_m_block = pid_m  # along ceil_div(M, BLOCK_SIZE)
    s_offs = scale_k_offs * s_stride_dim_0 + scale_m_block * s_stride_dim_1
    s_mask = scale_k_offs < K
    tl.store(s_ptr + s_offs, tl.div_rn(1.0, scale), mask=s_mask)


@triton_op("torchao::triton_fp8_blockwise_act_quant_rhs_T", mutates_args={})
def triton_fp8_blockwise_act_quant_rhs_T(
    x: torch.Tensor, block_size: int = 128, dtype: torch.dtype = torch.float8_e4m3fn
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Input:  X in row-major with shape (M, K)
    Output: Y with transposed dims (K, M) in **column-major** (RHS layout),
            S with shape (K, ceil_div(M, block_size)) in **column-major** (stride (1, K)).
    """
    assert x.is_contiguous(), "Input tensor must be contiguous"
    # K must be divisible by block_size (column-wise scaling along K).
    assert x.size(1) % block_size == 0, (
        f"Second dimension size (K) must be divisible by block_size (block_size={block_size})"
    )
    assert dtype in [torch.float8_e4m3fn], "dtype must be torch.float8_e4m3fn"

    M, K = x.shape

    # Y: (K, M) in column-major, same layout used by your RHS wrapper.
    y = torch.empty(K, M, dtype=dtype, device=x.device)
    y = y.as_strided(y.size(), (1, y.size(0)))

    # S: (K, M_blocks) in column-major, mirroring transposed-LHS expectations.
    M_blocks = triton.cdiv(M, block_size)
    s = x.new_empty(K, M_blocks, dtype=torch.float32).as_strided(
        (K, M_blocks),
        (1, K),
    )

    # Grid mirrors your transposed-LHS launcher.
    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_SIZE"]),
        triton.cdiv(K, meta["NUM_GROUPS"]),
    )

    wrap_triton(triton_fp8_blockwise_act_quant_rhs_kernel_T)[grid](
        x,
        x.stride(0),
        x.stride(1),
        y,
        y.stride(0),
        y.stride(1),
        s,
        s.stride(0),
        s.stride(1),
        M,
        K=K,
        BLOCK_SIZE=block_size,  # scaling group size (along K)
        EPS=EPS,
    )
    return y, s


#
#
#
#
#
#
#


def _pack_kmajor_per_expert_1d_from_transposed(
    x_t_fp8: torch.Tensor,  # (D, M)  features × tokens (cols are tokens)
    tokens_per_expert: torch.Tensor,  # (E,)    int32/64, sum == M
) -> torch.Tensor:
    """
    Pack a transposed 2D tensor (D, M) into a flat 1D buffer in per-expert K-major order.

    Expected column layout: tokens are contiguous per expert, i.e. the first m_0 columns
    belong to expert 0, then m_1 for expert 1, etc. This matches the routing implied by
    tokens_per_expert.

    Output layout per expert e: for x_e in R^{D × m_e}, write x_e^T.flatten()
    into out[base : base + m_e*D], with destination index:
        dest = base + j * m_e + p
      where base = (sum_{q < e} m_q) * D,  j in [0, D),  p in [0, m_e).
    """
    assert x_t_fp8.dim() == 2, "x_t_fp8 must be 2D (D, M)"
    D, M = x_t_fp8.shape
    ks = tokens_per_expert.to(dtype=torch.int64, device=x_t_fp8.device)
    assert int(ks.sum().item()) == M, (
        "sum(tokens_per_expert) must equal M (x_t_fp8.size(1))"
    )

    device = x_t_fp8.device

    # Per-expert starting *column* indices (since columns are tokens now)
    expert_col_start = torch.cumsum(ks, dim=0) - ks  # (E,)
    # Expand to per-column metadata
    col_expert_start = torch.repeat_interleave(expert_col_start, ks)  # (M,)
    col_expert_cols = torch.repeat_interleave(ks, ks)  # (M,)
    col_pos_in_expert = (
        torch.arange(M, device=device, dtype=torch.int64) - col_expert_start
    )  # (M,)

    # Destination indices for K-major packing: base + j*m_e + p
    # Here: base = (sum_{q<e} m_q) * D  = col_expert_start * D  (because m_q are column counts)
    j = torch.arange(D, device=device, dtype=torch.int64)  # (D,)
    base = col_expert_start * D  # (M,)
    # Broadcast over feature rows (j) and token columns (c)
    # dest[j, c] = base[c] + j * m_e(c) + p(c)
    dest = (
        base[None, :]
        + j[:, None] * col_expert_cols[None, :]
        + col_pos_in_expert[None, :]
    )  # (D, M)

    out = torch.empty(M * D, dtype=x_t_fp8.dtype, device=device)
    # Source is (D, M); flatten with row-major => src_idx = j*M + c
    out.scatter_(0, dest.reshape(-1), x_t_fp8.reshape(-1))
    return out


@triton.autotune(configs=quant_kernel_configs_with_groups, key=["K"])
@triton.jit
def _fp8_rhsT_pack1d_kernel_e_tiled(
    x_ptr,  # X: (M, K), row-major
    x_stride_0,
    x_stride_1,
    out1d_ptr,  # flat FP8 buffer of size M*K
    s_ptr,  # scales S: (K, M_blocks), column-major stride (1, K)
    s_stride_0,
    s_stride_1,
    ks_ptr,  # (E,) int64, tokens per expert (multiples of BLOCK_SIZE)
    starts_ptr,  # (E,) int64, expert starts (multiples of BLOCK_SIZE)
    E,  # int32
    M,  # int32
    K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # 128
    NUM_GROUPS: tl.constexpr,  # groups along K
    EPS: tl.constexpr,
):
    # Program IDs
    pid_e = tl.program_id(0)  # expert id
    pid_t = tl.program_id(1)  # 128-token tile within expert
    pid_k = tl.program_id(2)  # group along K

    # Load expert start/length
    start_e = tl.load(starts_ptr + pid_e).to(tl.int64)  # token start index
    me = tl.load(ks_ptr + pid_e).to(tl.int64)  # tokens for this expert

    # Number of 128-token tiles in this expert
    tiles_e = me // BLOCK_SIZE
    if pid_t >= tiles_e:
        return

    # Offsets in M for this tile (always fully inside one expert by alignment)
    m_offs = (start_e + pid_t * BLOCK_SIZE).to(tl.int64) + tl.arange(0, BLOCK_SIZE)
    # Safety mask (kept even if M is padded)
    m_mask = m_offs < M

    # Offsets in K for this group
    k_offs = pid_k * NUM_GROUPS + tl.arange(0, NUM_GROUPS)
    k_mask = k_offs < K

    # Load tile of X
    x_ptrs = x_ptr + m_offs[:, None] * x_stride_0 + k_offs[None, :] * x_stride_1
    x_mask = m_mask[:, None] & k_mask[None, :]
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Blockwise per-K scaling (rhs_T behaviour)
    max_fp8 = 448.0
    min_fp8 = -448.0
    amax = tl.max(tl.abs(x), axis=0)
    amax = tl.maximum(amax, EPS).to(tl.float32)
    scale = max_fp8 / amax
    y = x * scale[None, :]
    y = tl.maximum(tl.minimum(y, max_fp8), min_fp8)  # clamp without tl.clip

    # Pack to K-major per expert:
    # base = start_e * K; pos = t*BLOCK_SIZE + arange(128)
    base = (start_e * K).to(tl.int64)
    pos = (pid_t * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)

    # Vectorised 2-D pointer store (no per-column tensor indexing)
    out_ptrs = out1d_ptr + (base + k_offs[None, :].to(tl.int64) * me) + pos[:, None]
    tl.store(
        out_ptrs, y, mask=x_mask
    )  # backend handles fp32->fp8 via out pointer dtype

    # Store reciprocal scales at (K, M_blocks) with stride (1, K)
    tile_id = (start_e // BLOCK_SIZE).to(tl.int32) + pid_t
    s_offs = k_offs * s_stride_0 + tile_id * s_stride_1
    tl.store(s_ptr + s_offs, 1.0 / scale, mask=k_mask)


@triton_op(
    "torchao::triton_fp8_blockwise_act_quant_rhs_T_pack_kmajor_1d_fused",
    mutates_args={},
)
def triton_fp8_blockwise_act_quant_rhs_T_pack_kmajor_1d_fused(
    x: torch.Tensor,  # (M, K), contiguous row-major
    tokens_per_expert: torch.Tensor,  # (E,), each multiple of 128, sum == M
    block_size: int = 128,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Aligned fused path:
      - Assumes M, each m_e (tokens per expert), and starts are multiples of 128.
      - Launches a 3-D grid over (expert, 128-token tiles within expert, K-groups).
      - Fuses metadata; no _build_pack_metadata_from_tokens_per_expert is needed.
      - Writes scales as (K, M_blocks) with stride (1, K), matching existing fused path.
    """
    assert x.is_contiguous(), "x must be contiguous (row-major MxK)"
    assert dtype in (torch.float8_e4m3fn,), "dtype must be torch.float8_e4m3fn"
    assert block_size == 128, "this aligned kernel assumes block_size == 128"

    M, K = x.shape
    ks = tokens_per_expert.to(dtype=torch.int64, device=x.device)
    assert int(ks.sum().item()) == M, "sum(tokens_per_expert) must equal M"
    # Optional strict checks (uncomment if you want hard guarantees)
    # assert torch.all(ks % block_size == 0), "each tokens_per_expert must be multiple of 128"

    starts = torch.cumsum(ks, dim=0) - ks  # (E,), multiples of 128 by precondition
    E = int(ks.numel())

    # Output buffers
    out_1d = torch.empty(M * K, dtype=dtype, device=x.device)
    M_blocks = triton.cdiv(M, block_size)  # equals M // 128 under padding
    s = x.new_empty(K, M_blocks, dtype=torch.float32).as_strided(
        size=(K, M_blocks),
        stride=(1, K),
    )

    # Grid: (E, max tiles per expert, K groups) — use meta-driven NUM_GROUPS
    tiles_per_e = (ks // block_size).to(torch.int32)
    max_tiles = int(tiles_per_e.max().item())
    grid = lambda meta: (E, max_tiles, triton.cdiv(K, meta["NUM_GROUPS"]))

    wrap_triton(_fp8_rhsT_pack1d_kernel_e_tiled)[grid](
        x,
        x.stride(0),
        x.stride(1),
        out_1d,
        s,
        s.stride(0),
        s.stride(1),
        ks,
        starts,
        E,
        M,
        K=K,
        BLOCK_SIZE=block_size,
        EPS=EPS,  # use your existing constant
    )
    """
    ref implementation:
    (A_t_scaled, A_scales_T) = triton_fp8_blockwise_act_quant_rhs_T(A)
    A_scaled_1d = _pack_kmajor_per_expert_1d_from_transposed(
        A_t_scaled, tokens_per_expert
    )
    """
    return out_1d, s


if __name__ == "__main__":
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("        ==== testing blockwise_weight_quant_rhs for MoE weights ====")
    experts, d_out, d_in = 4, 256, 256
    weights = torch.randn(
        experts, d_out, d_in, device=device, dtype=torch.float32
    ).contiguous()
    results = compare_moe_quant_results(weights, block_size=128)
    print(f"     ==== compare_moe_quant_results ==== {results}")

    print(" ***** checking the act_quant_transposed_rhs ====")
    M, N = 16384, 7168
    x = torch.randn(M, N, device=device, dtype=torch.bfloat16).contiguous()

    from torchao.prototype.blockwise_fp8_training.kernels import (
        triton_fp8_blockwise_act_quant_rhs,
    )

    A_scaled, A_scales = triton_fp8_blockwise_act_quant_rhs_T(x)
    A_scaled_ref, A_scales_ref = triton_fp8_blockwise_act_quant_rhs(x)

    A_scaled_ref = A_scaled_ref.t()
    A_scales_ref = A_scales_ref.t()

    print(f"A_scaled.shape: {A_scaled.shape}, A_scaled_ref.shape: {A_scaled_ref.shape}")
    print(f"A_scales.shape: {A_scales.shape}, A_scales_ref.shape: {A_scales_ref.shape}")

    def calc_diff(x: torch.Tensor, y: torch.Tensor):
        x, y = x.double(), y.double()
        denominator = (x * x + y * y).sum()
        sim = 2 * (x * y).sum() / denominator
        return 1 - sim

    diff_A_scaled = calc_diff(A_scaled, A_scaled_ref)
    diff_A_scales = calc_diff(A_scales, A_scales_ref)
    print(f"     ==== diff_A_scaled ==== {diff_A_scaled}")
    print(f"     ==== diff_A_scales ==== {diff_A_scales}")
