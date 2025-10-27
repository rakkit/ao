# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD 3-Clause license found in the
# LICENSE file in the root directory of this source tree.

# ==============================================================================
# This files registers the deepgemm libs into torch.ops to make compiler happy
# It should be used and only used on Hopper (SM90) GPUs
# we have the following functions registered:
# - m_grouped_fp8_gemm_nt_contiguous
# - k_grouped_fp8_gemm_nt_contiguous [deepgemm only support NT layout for SM90]


import deep_gemm
import torch
from torch.library import Library, impl, register_fake

lib = Library("deepgemm", "DEF")
lib.define(
    "m_grouped_fp8_gemm_nt_contiguous(Tensor A_scaled, Tensor A_scales, "
    "Tensor B_t_scaled, Tensor B_t_scales, "
    "Tensor out_buffer, Tensor m_indices) -> Tensor"
)


@register_fake("deepgemm::m_grouped_fp8_gemm_nt_contiguous")
def _abstract(A_scaled, A_scales, B_t_scaled, B_t_scales, out_buffer, m_indices):
    return torch.empty_strided(
        out_buffer.shape, out_buffer.stride(), dtype=out_buffer.dtype, device="meta"
    )


@impl("deepgemm::m_grouped_fp8_gemm_nt_contiguous", "CUDA")
def _cuda(A_scaled, A_scales, B_t_scaled, B_t_scales, out_buffer, m_indices):
    disable_ue8m0_cast = True
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (A_scaled, A_scales),
        (B_t_scaled, B_t_scales),
        out_buffer,
        m_indices,
        disable_ue8m0_cast=disable_ue8m0_cast,
    )
    return out_buffer


# deepgemm only support NT layout for SM90
# Register k_grouped_fp8_gemm_nt_contiguous
lib.define(
    "k_grouped_fp8_gemm_nt_contiguous("
    "Tensor A_scaled, Tensor A_scales, "
    "Tensor B_t_scaled, Tensor B_t_scales, "
    "Tensor d_fp32, int[] ks, Tensor ks_tensor, Tensor c_fp32"
    ") -> Tensor"
)


@impl("deepgemm::k_grouped_fp8_gemm_nt_contiguous", "Meta")
def _meta_nt(A_scaled, A_scales, B_t_scaled, B_t_scales, d_fp32, ks, ks_tensor, c_fp32):
    return torch.empty_strided(
        d_fp32.shape, d_fp32.stride(), dtype=d_fp32.dtype, device="meta"
    )


@impl("deepgemm::k_grouped_fp8_gemm_nt_contiguous", "CUDA")
def _cuda_nt(A_scaled, A_scales, B_t_scaled, B_t_scales, d_fp32, ks, ks_tensor, c_fp32):
    deep_gemm.k_grouped_fp8_gemm_nt_contiguous(
        (A_scaled, A_scales),
        (B_t_scaled, B_t_scales),
        d_fp32,
        ks,
        ks_tensor,
        c_fp32,
    )
    return d_fp32
