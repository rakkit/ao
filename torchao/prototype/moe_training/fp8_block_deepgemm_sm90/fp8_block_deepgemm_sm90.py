# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

from typing import Optional

import torch
from torch import Tensor

from torchao.prototype.blockwise_fp8_training.kernels import (
    triton_fp8_blockwise_act_quant_lhs,
)

from .fp8_block_deepgemm_sm90_kernels import (
    triton_fp8_blockwise_act_quant_rhs_T_pack_kmajor_1d_fused,
    triton_fp8_blockwise_moe_weight_quant_rhs,
    triton_fp8_blockwise_moe_weight_quant_transposed_rhs,
)


class _Float8BlockwiseGroupedMM_DeepGemmSM90(torch.autograd.Function):
    """
    Differentiable implementation of grouped GEMM with dynamic float8 quantization.
    Use Block-wise FP8 quantization.
    - Need <m, n, k> % block_size == 0, where block_size is fixed to 128.
    - Need to use DeepGemm backend.
    """

    @staticmethod
    def forward(
        ctx,
        A: Tensor,
        B_t: Tensor,
        offs: Tensor,
        out_dtype: Optional[torch.dtype] = torch.bfloat16,
    ) -> Tensor:
        """
        A: (M, K), bf16
        B_t: (E, N, K), bf16, have to be in column-major layout
        offs: (num_groups), 1D tensor of int32, the number of tokens in each group
        out_dtype: (bfloat16, float32)
        """

        # PACKING:
        # B_t = B_t.transpose(-2, -1).contiguous()
        # make B_t to be row-major layout

        block_size = 128  # DeepGemm use block_size = 128
        assert offs.dtype == torch.int32, f"offs must be int32, got {offs.dtype}"
        assert offs.dim() == 1, f"offs must be 1D, got {offs.dim()}D"
        assert A.dim() == 2, f"activations must be 2D, got {A.dim()}D"
        assert B_t.dim() == 3, f"experts must be 3D, got {B_t.dim()}D"

        assert A.dtype is torch.bfloat16, f"unsupported activation dtype {A.dtype}"
        assert B_t.dtype is torch.bfloat16, f"unsupported expert dtype {B_t.dtype}"

        assert A.size(-1) % block_size == 0, (
            f"activations last dim must be divisible by {block_size}, got {A.shape}"
        )

        assert B_t.size(-2) % block_size == 0, (
            f"expert K dim must be divisible by {block_size}, got {B_t.shape}"
        )

        assert B_t.size(-1) % block_size == 0, (
            f"expert last dim must be divisible by {block_size}, got {B_t.shape}"
        )

        # deep_gemm will check the layout of A and B_t
        # _is_column_major(A)
        # _is_column_major(B_t)

        # recover from offs to m_indices
        # counts = torch.diff(offs, prepend=offs.new_zeros(1))
        # group_ids = torch.arange(offs.numel(), device=offs.device, dtype=torch.int32)
        # m_indices = torch.repeat_interleave(group_ids, counts)
        # ====

        rows = torch.arange(A.size(0), device=A.device, dtype=offs.dtype)
        # Map each row to its group: bucket index of rows in offs (right=True),
        # then shift to 0-based group ids. Rows >= offs[-1] (padded) map to last group.
        m_indices = torch.bucketize(rows, offs, right=True) - 1
        m_indices = m_indices.clamp_min(0).to(torch.int32)  # shape [M]

        #! TODO (Fix me), deep-geem use EPS=1e-4 but triton kernels use EPS=1e-12
        A_scaled, A_scales = triton_fp8_blockwise_act_quant_lhs(A)
        B_t_scaled, B_t_scales = triton_fp8_blockwise_moe_weight_quant_rhs(B_t)

        # Run the actual scaled grouped gemm
        out_buffer = torch.empty(
            (A.size(0), B_t.size(-2)),
            device=A.device,
            dtype=torch.bfloat16,
        )

        torch.ops.deepgemm.m_grouped_fp8_gemm_nt_contiguous(
            A_scaled,
            A_scales,
            B_t_scaled,
            B_t_scales,
            out_buffer,
            m_indices,
        )

        ctx.save_for_backward(A, B_t, m_indices)
        ctx.out_dtype = out_dtype
        return out_buffer.to(out_dtype)

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """
        Inputs saved from forward:
            A    : (M, K), bf16
            B_t  : (E, N, K), bf16
            m_indices : (M,), int32  # per-row expert ids
        """
        A, B_t, m_indices = ctx.saved_tensors
        if grad_output.dtype is not torch.bfloat16:
            grad_output = grad_output.to(torch.bfloat16)
        # ============================================================
        # ---- grad_A: dA = dY @ B = (M,N) @ (N,K)  = dY @ B_t^T ----
        grad_A = torch.empty_like(A)
        grad_out_scaled, grad_out_scales = triton_fp8_blockwise_act_quant_lhs(
            grad_output
        )

        B_scaled_nt, B_scales_nt = triton_fp8_blockwise_moe_weight_quant_transposed_rhs(
            B_t
        )

        torch.ops.deepgemm.m_grouped_fp8_gemm_nt_contiguous(
            grad_out_scaled,
            grad_out_scales,
            B_scaled_nt,
            B_scales_nt,
            grad_A,
            m_indices,
        )

        # ============================================================
        # ---- grad_B_t[e] = dY_e^T @ A_e  -> (N, K) per expert ----
        # tokens_per_expert[e] = number of rows belonging to expert e; sum == M
        tokens_per_expert = torch.bincount(m_indices, minlength=B_t.size(0))
        #! TODO (Fix me), Torch's Compile will broken something
        tokens_per_expert_list = [int(x) for x in tokens_per_expert.tolist()]
        tokens_per_expert = torch.tensor(
            tokens_per_expert_list, dtype=torch.int32, device=A.device
        )
        dY_scaled_1d, dY_scales_T = (
            triton_fp8_blockwise_act_quant_rhs_T_pack_kmajor_1d_fused(
                grad_output, tokens_per_expert
            )
        )

        A_scaled_1d, A_scales_T = (
            triton_fp8_blockwise_act_quant_rhs_T_pack_kmajor_1d_fused(
                A, tokens_per_expert
            )
        )

        # Accumulator in fp32 for numerical stability; shaped like B_t
        grad_B_t_fp32_accum = torch.empty(
            B_t.shape, dtype=torch.float32, device=A.device
        )

        # actually implementaion is sm90_fp8_k_grouped_gemm_1d1d which takes 1d_1d input
        torch.ops.deepgemm.k_grouped_fp8_gemm_nt_contiguous(
            dY_scaled_1d,
            dY_scales_T,
            A_scaled_1d,
            A_scales_T,
            grad_B_t_fp32_accum,
            tokens_per_expert_list,
            tokens_per_expert,
            grad_B_t_fp32_accum,
        )

        # grad_B_t = grad_B_t_fp32_accum.to(ctx.out_dtype).transpose(-2, -1).contiguous()
        grad_B_t = grad_B_t_fp32_accum.to(ctx.out_dtype)
        grad_A = grad_A.to(ctx.out_dtype)
        return grad_A, grad_B_t, None, None


#! TODO (Fix me), make full graph compile work
def float8_blockwise_grouped_mm_deepgemm_sm90(
    activations: Tensor,
    expert_weights_t: Tensor,
    offs: Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    return _Float8BlockwiseGroupedMM_DeepGemmSM90.apply(
        activations,
        expert_weights_t,
        offs,
        out_dtype,
    )
