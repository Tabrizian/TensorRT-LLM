# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host side of the qchain kernel (ledger Q-P2, ``kernel.py``): compile cache and launch."""

from typing import Optional

import torch

from .kernel import HEADS, Q_STRIDE, QB_K, QB_N, UK_K, UK_N, QChainKernel

SMEM_LIMIT = 232448
MAX_ROWS = 64

_COMPILED = {}
_DUMMY = {}


def n_mma_for(rows: int) -> int:
    """MMA N: 8, else a multiple of 16 (stream_gemm's rule: CuTe DSL 4.8 does not lower odd multiples of 8 at M 128)."""
    return 8 if rows <= 8 else (rows + 15) // 16 * 16


def max_stages(n_mma: int, fuse_qb: bool, cluster_k: int) -> int:
    best = 0
    for s in range(1, 9):
        if QChainKernel.smem_estimate(n_mma, fuse_qb, cluster_k, s) <= SMEM_LIMIT:
            best = s
    return best


def _compiled(n_mma, fuse_qb, cluster_k, stages, ceil_split, bf16_out, use_pdl):
    key = (n_mma, fuse_qb, cluster_k, stages, ceil_split, bf16_out, use_pdl)
    fn = _COMPILED.get(key)
    if fn is not None:
        return fn
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    kern = QChainKernel(
        n_mma, fuse_qb, cluster_k=cluster_k, stages=stages, ceil_split=ceil_split, bf16_out=bf16_out,
        use_pdl=use_pdl,
    )  # fmt: skip
    p = make_ptr(cutlass.BFloat16, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    z64, z32 = cutlass.Int64(0), cutlass.Int32(1)
    fn = cute.compile(
        kern.run, p, p, z64, z64, z64, z64, z64, z64, z64, z32, cutlass.Int32(QB_K), z32, stream
    )
    _COMPILED[key] = fn
    return fn


def qchain(
    q_out: torch.Tensor,
    w_uk: torch.Tensor,
    quant_q: torch.Tensor,
    cos_sin: torch.Tensor,
    kv_lens: torch.Tensor,
    rows_per_seq: int,
    qr: Optional[torch.Tensor] = None,
    w_qb: Optional[torch.Tensor] = None,
    counters: Optional[torch.Tensor] = None,
    cluster_k: int = 4,
    stages: Optional[int] = None,
    ceil_split: bool = True,
    fused_q: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
) -> None:
    """The query chain on the current stream (``kernel.py``).

    ``q_out`` [R, 4096] BF16 (contiguous rows): q_b's output, written here when ``qr`` / ``w_qb`` are given (Q-P2b:
    the fused q_b) and read otherwise (Q-P2a). ``w_uk`` [16, 512, 192] BF16 contiguous. ``quant_q`` [R, 16, 576] one
    byte per element, contiguous: receives the FP8 nope (from w_uk) and rope (q_pe RoPE) columns. ``cos_sin``: the
    rotary table (float32, 64 float2 per position), ``kv_lens`` int32 per sequence, ``rows_per_seq`` verify rows per
    sequence (row r is at position ``kv_lens[r // rps] - rps + r % rps``). ``counters`` int32 [32] zero-initialized,
    kept for the process (fused only). ``fused_q`` [R, 16, 576] BF16 (optional): also the BF16 w_uk output."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    rows = int(quant_q.shape[0])
    fuse = qr is not None
    assert 1 <= rows <= MAX_ROWS and rows % rows_per_seq == 0
    assert (
        q_out.dtype == torch.bfloat16
        and q_out.is_contiguous()
        and q_out.shape[1] == QB_N
        and q_out.shape[0] >= rows
    )
    assert (
        w_uk.dtype == torch.bfloat16
        and w_uk.is_contiguous()
        and tuple(w_uk.shape) == (HEADS, UK_N, UK_K)
    )
    assert (
        quant_q.element_size() == 1
        and quant_q.is_contiguous()
        and tuple(quant_q.shape[1:]) == (HEADS, Q_STRIDE)
    )
    assert cos_sin.dtype == torch.float32 and cos_sin.is_contiguous()
    assert kv_lens.dtype == torch.int32 and kv_lens.numel() >= rows // rows_per_seq
    if fused_q is not None:
        assert (
            fused_q.dtype == torch.bfloat16
            and fused_q.is_contiguous()
            and fused_q.shape == quant_q.shape
        )
    if fuse:
        assert (
            w_qb is not None
            and counters is not None
            and counters.dtype == torch.int32
            and counters.numel() >= 2 * HEADS
        )
        assert (
            qr.dtype == torch.bfloat16
            and qr.stride(1) == 1
            and qr.shape[1] == QB_K
            and qr.shape[0] >= rows
        )
        assert (
            w_qb.dtype == torch.bfloat16
            and w_qb.is_contiguous()
            and tuple(w_qb.shape) == (QB_N, QB_K)
        )
    n_mma = n_mma_for(rows)
    if stages is None:
        stages = max_stages(n_mma, fuse, cluster_k) if fuse else 1
    assert stages >= 1
    fn = _compiled(
        n_mma, fuse, cluster_k if fuse else 1, stages, ceil_split, fused_q is not None, use_pdl
    )
    dev = quant_q.device
    if dev.index not in _DUMMY:
        _DUMMY[dev.index] = torch.zeros(64, dtype=torch.int32, device=dev)
    dummy = _DUMMY[dev.index]
    wqb = w_qb if fuse else w_uk
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    fn(
        make_ptr(cutlass.BFloat16, wqb.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, w_uk.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Int64(qr.data_ptr() if fuse else 0),
        cutlass.Int64(q_out.data_ptr()),
        cutlass.Int64(quant_q.data_ptr()),
        cutlass.Int64(fused_q.data_ptr() if fused_q is not None else 0),
        cutlass.Int64(cos_sin.data_ptr()),
        cutlass.Int64(kv_lens.data_ptr()),
        cutlass.Int64((counters if fuse else dummy).data_ptr()),
        cutlass.Int32(rows),
        cutlass.Int32(qr.stride(0) if fuse else QB_K),
        cutlass.Int32(rows_per_seq),
        stream,
    )


__all__ = ["MAX_ROWS", "max_stages", "n_mma_for", "qchain"]
