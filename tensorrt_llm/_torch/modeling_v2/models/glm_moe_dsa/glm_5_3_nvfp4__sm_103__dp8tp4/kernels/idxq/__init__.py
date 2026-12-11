# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the idxq kernel (ledger F3, ``kernel.py``): compile cache and launch."""

from typing import Optional

import torch

from .kernel import HEAD_DIM, HEADS, K_IN, N_OUT, ROPE_DIM, IdxQKernel

SMEM_LIMIT = 232448
MAX_ROWS = 64
#: idxq v2 (kernel.py ``v2``): the same arithmetic as v1 with less serial code after the PDL wait (vprof/IDXPROJ.md,
#: n_mma check). Lab gate passed (JHB 2818996: bit for bit v1 at R 7-56 x 2 seeds, the PDL chain and a 200-launch graph
#: replay; 37 / 37 checks), so it is the default.
V2 = True

_COMPILED = {}
_DUMMY = {}


def n_mma_for(rows: int) -> int:
    """MMA N: 8, else a multiple of 16 (CuTe DSL 4.8 does not lower odd multiples of 8 at M 128)."""
    return 8 if rows <= 8 else (rows + 15) // 16 * 16


def max_stages(n_mma: int, cluster_k: int) -> int:
    kc_max = (K_IN // 64 + cluster_k - 1) // cluster_k
    best = 0
    for s in range(1, kc_max + 1):
        if IdxQKernel.smem_estimate(n_mma, cluster_k, s) <= SMEM_LIMIT:
            best = s
    return best


def _compiled(
    n_mma, cluster_k, stages, ue8m0, bf16_out, pos64, use_pdl, l2_prefetch, ceil_split, v2=False
):
    key = (n_mma, cluster_k, stages, ue8m0, bf16_out, pos64, use_pdl, l2_prefetch, ceil_split, v2)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    kern = IdxQKernel(
        n_mma, cluster_k=cluster_k, stages=stages, ue8m0=ue8m0, bf16_out=bf16_out, pos64=pos64, use_pdl=use_pdl,
        l2_prefetch=l2_prefetch, ceil_split=ceil_split, v2=v2,
    )  # fmt: skip
    p = make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    z64, z32 = cutlass.Int64(0), cutlass.Int32(1)
    fn = cute.compile(
        kern.run, p, z64, z64, z64, z64, z64, z64, z64, z64, cutlass.Float32(1.0), z32, cutlass.Int32(K_IN),
        cutlass.Int32(160), stream,
    )  # fmt: skip
    _COMPILED[key] = fn
    return fn


def idx_q(
    qr: torch.Tensor,
    w: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    weight_scale_factor: float,
    ue8m0: bool,
    *,
    cluster_k: int = 4,
    stages: Optional[int] = None,
    q_bf16: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
    l2_prefetch: bool = True,
    ceil_split: bool = False,
    v2: Optional[bool] = None,
):
    """wq_b + the indexer query quantization on the current stream (``kernel.py``; ``v2`` None = module ``V2``).

    ``qr`` [R, 2048] BF16 (unit column stride, 16-byte aligned rows), ``w`` the wq_b weight [4096, 2048] BF16
    contiguous, ``head_weights`` [R, 32] BF16 with unit column stride (the wk | weights_proj output's last 32 columns),
    ``positions`` [R] int32 / int64, ``cos_sin`` [max_positions, 64] FP32 contiguous (cos | sin). ``q_bf16`` (optional)
    [R, 4096] BF16 contiguous also receives the GEMM's BF16 output (checks).

    Returns ``(q_fp8 [R, 32, 128] e4m3, q_scale [R, 32, 1] fp32, weights [R, 32] fp32)``: IndexerQKQuant's query
    outputs.
    """
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    rows = int(qr.shape[0])
    assert 1 <= rows <= MAX_ROWS
    assert (
        qr.dtype == torch.bfloat16
        and qr.stride(1) == 1
        and qr.shape[1] == K_IN
        and qr.data_ptr() % 16 == 0
    )
    assert qr.stride(0) % 8 == 0
    assert w.dtype == torch.bfloat16 and w.is_contiguous() and tuple(w.shape) == (N_OUT, K_IN)
    assert (
        head_weights.dtype == torch.bfloat16
        and head_weights.stride(1) == 1
        and head_weights.shape == (rows, HEADS)
    )
    assert (
        positions.dtype in (torch.int32, torch.int64)
        and positions.numel() >= rows
        and positions.is_contiguous()
    )
    assert (
        cos_sin.dtype == torch.float32 and cos_sin.is_contiguous() and cos_sin.shape[-1] == ROPE_DIM
    )
    dev = qr.device
    q_fp8 = torch.empty((rows, HEADS, HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev)
    q_scale = torch.empty((rows, HEADS, 1), dtype=torch.float32, device=dev)
    w_out = torch.empty((rows, HEADS), dtype=torch.float32, device=dev)
    if q_bf16 is not None:
        assert (
            q_bf16.dtype == torch.bfloat16
            and q_bf16.is_contiguous()
            and q_bf16.shape == (rows, N_OUT)
        )
    n_mma = n_mma_for(rows)
    if stages is None:
        stages = max_stages(n_mma, cluster_k)
    assert stages >= 1, f"idxq: no shared-memory schedule for {rows} rows at C = {cluster_k}"
    fn = _compiled(
        n_mma, cluster_k, stages, bool(ue8m0), q_bf16 is not None, positions.dtype == torch.int64, use_pdl,
        l2_prefetch, ceil_split, V2 if v2 is None else bool(v2),
    )  # fmt: skip
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        make_ptr(cutlass.BFloat16, w.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(qr.data_ptr()),
        cutlass.Int64(head_weights.data_ptr()),
        cutlass.Int64(positions.data_ptr()),
        cutlass.Int64(cos_sin.data_ptr()),
        cutlass.Int64(q_fp8.data_ptr()),
        cutlass.Int64(q_scale.data_ptr()),
        cutlass.Int64(w_out.data_ptr()),
        cutlass.Int64(q_bf16.data_ptr() if q_bf16 is not None else q_fp8.data_ptr()),
        cutlass.Float32(float(weight_scale_factor)),
        cutlass.Int32(rows),
        cutlass.Int32(qr.stride(0)),
        cutlass.Int32(head_weights.stride(0)),
        stream,
    )
    return q_fp8, q_scale, w_out


__all__ = ["MAX_ROWS", "V2", "idx_q", "max_stages", "n_mma_for"]
