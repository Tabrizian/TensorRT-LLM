# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP group transitions of a GLM-5.3 MoE layer on row slices (GB300, SM103).

Under attention-DP groups (``adp_groups``, ``t`` ranks per group) every rank of a group computes a partial o_proj
output for all ``R`` rows of the group, and each rank runs the MoE on a ``w = ceil(R / t)``-row slice of them (rank
``r`` owns rows ``[r * w, (r + 1) * w)``; ``adp_groups.row_slice``). The built-in path all-reduces the partial over
the group, runs the residual add + RMSNorm on all ``R`` rows on every rank, slices, runs the MoE, all-gathers the
MoE output and runs the next residual add + RMSNorm on all ``R`` rows again. With the row-slice layout the residual
stream only ever needs the owner's rows, so the layer becomes

    partial[R, H] --(reduce-scatter + residual add + RMSNorm)--> normed[w, H], residual[w, H]   (this kernel 1)
    normed[w, H]  --(MoE on the slice + fused tail: top-k reduce + shared add + residual add + next RMSNorm)-->
    next_normed[w, H] --(all-gather of rows)--> next_normed[t * w, H] (the next attention's input; kernel 2)

one exchange and one norm per transition instead of two of each, with the residual held per slice.

Both kernels are one-shot Lamport exchanges on one symmetric-memory workspace of the group (``GroupWorkspace``):
three slots, each ``[t, max_rows * H]`` BF16 per rank, the in-band ``-0.0`` sentinel readiness of the TEP4 target's
TP4 collectives (``glm_5_2_nvfp4__sm_103__tep4/kernels/comm``), and a device slot counter that every launch of
either kernel reads and advances, so the two interleave in one CUDA graph. A launch clears the slot the previous
launch used (its peers wrote it, and they write it next only two launches later, after this rank's next launch has
pushed), so no clear can race a peer's push.

Kernel 1 (``GroupRSAddRMSNormKernel``), one CTA per group row ``j < t * w``: a CTA whose row another rank owns
stores this rank's partial row (sanitized: ``-0.0`` -> ``+0.0``) into this rank's region of the owner's slot; a CTA
of an owned row waits for the other ranks' rows, sums the ``t`` partials in rank order 0..t-1 in FP32 and rounds once
(the one-shot all-reduce's arithmetic), then runs FlashInfer's ``FusedAddRMSNormKernel`` arithmetic on that row with
the residual: ``h = fp32(ar) + fp32(residual)``, ``residual = bf16(h)``, ``out = bf16(h * rstd * w)`` with the sum
of squares over FlashInfer's per-thread column sets (as ``topk_reduce_add_rmsnorm``). Rows past ``R`` (the last
slice's padding) get zero outputs and residuals.

Kernel 2 (``GroupAllGatherRowsKernel``), one CTA per group row ``j < t * w``: the owner's CTA stores its sanitized
row into its region of every peer's slot and into the output; a peer's CTA waits for the row in its own slot and
stores it. Every rank of the group then holds the same bytes.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import List, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op
from cutlass.experimental import primitives as _prims
from flashinfer.norm.kernels.fused_add_rmsnorm import FusedAddRMSNormKernel
from flashinfer.norm.utils import row_reduce_sum_multirow

from ..glm_5_2_nvfp4__sm_103__tep4.kernels.comm import tp4_allreduce_fused_rms as _ar

_VEC = 8  # BF16 elements per 16-byte vector
_ALIGN = 16
_PING_PONG = _ar._PING_PONG_SIZE  # 3 slots
_NEG_ZERO = _ar._NEGATIVE_ZERO_BF16_BITS
_SIGNAL_COUNTER = _ar._SIGNAL_COUNTER_INDEX
_SIGNAL_VALUE = _ar._SIGNAL_VALUE_INDEX
_SIGNAL_SLOT_COUNTS = _ar._SIGNAL_SLOT_COUNTS_INDEX
_SIGNAL_STATE_SIZE = _ar._SIGNAL_STATE_SIZE


# X (exchanges gap, vprof/EXCH.md): measurement and resident-RS switches, all off by default.
#: In-band "not written yet" marker of the resident RS's o_proj output buffer (bf16 0xFFFF, a NaN payload that
#: cvt.rn.bf16.f32 never produces: it returns the canonical 0x7FFF).
_X_UNWRITTEN = -1
#: Stamp record per CTA (int64): 0 entry, 1 after the PDL wait (resident: same point, no wait), 2 after the slot
#: clear, 3 own data in (pusher: its row of the partial; owner: its own partial vector), 4 loop done (pusher: pushes
#: issued; owner: peers summed + residual), 5 after the row barrier (owner), 6 after the output stores (owner),
#: 7 after the slot advance, 8 meta (row | owner flag << 16), 9-12 thread 0's arrival time per source (owner).
_X_STAMP_WORDS = 16
_X_STAMP_RING = 8192


@_dsl_user_op
def _x_now(*, loc=None, ip=None) -> Int64:
    return Int64(
        _llvm.inline_asm(
            _T.i64(),
            [],
            "mov.u64 $0, %globaltimer;",
            "=l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _x_written(values):
    ready = cutlass.Boolean(True)
    for lane in cutlass.range_constexpr(_VEC):
        ready = ready & (values[lane].bitcast(cutlass.Int16) != cutlass.Int16(_X_UNWRITTEN))
    return ready


def _aligned(tensor: cute.Tensor, byte_alignment: int) -> cute.Tensor:
    pointer = tensor.iterator
    return cute.make_tensor(
        cute.make_ptr(
            pointer.dtype, pointer.toint(), pointer.memspace, assumed_align=byte_alignment
        ),
        tensor.layout,
    )


@cute.jit
def _sanitize(values):
    clean = cutlass.Array(cutlass.BFloat16, _VEC, alignment=_ALIGN)
    neg_zero_bits = cutlass.Int16(_NEG_ZERO)
    for lane in cutlass.range_constexpr(_VEC):
        lane_value = values[lane]
        if lane_value.bitcast(cutlass.Int16) == neg_zero_bits:
            lane_value = cutlass.BFloat16(0.0)
        clean[lane] = lane_value
    return clean


@cute.jit
def _clear_previous_slot(
    signal_state,
    local_buffer,
    signal_i64,
    numel_i64,
    flat_tid,
    flat_stride,
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD: cutlass.Constexpr[int],
):
    """Reset the slot the previous launch used (its recorded vector count per peer region) to the sentinel."""
    prev_slot = (signal_i64 + Int64(_PING_PONG - 1)) % Int64(_PING_PONG)
    count_ptr = (signal_state.iterator + Int64(_SIGNAL_SLOT_COUNTS) + prev_slot).llvm_ptr
    count = cute.arch.load(count_ptr, Int32, sem="acquire", scope="gpu")
    base = prev_slot * Int64(WORLD) * numel_i64
    neg = cutlass.Array(cutlass.BFloat16, _VEC, alignment=_ALIGN)
    for lane in cutlass.range_constexpr(_VEC):
        neg[lane] = cutlass.Int16(_NEG_ZERO).bitcast(cutlass.BFloat16)
    idx = flat_tid
    while idx < count:
        for source in cutlass.range_constexpr(WORLD):
            if cutlass.const_expr(source != LOCAL_RANK):
                local_buffer.store(
                    neg[0:_VEC, cutlass.align(_ALIGN)],
                    base + Int64(source) * numel_i64 + Int64(idx) * Int64(_VEC),
                    _VEC,
                    alignment=_ALIGN,
                    is_volatile=True,
                )
        idx = idx + flat_stride


@cute.jit
def _clear_slot_with_count(
    local_buffer,
    prev_slot,
    count,
    numel_i64,
    flat_tid,
    flat_stride,
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD: cutlass.Constexpr[int],
):
    """``_clear_previous_slot`` with the slot and its recorded vector count already in hand (X early2)."""
    base = prev_slot * Int64(WORLD) * numel_i64
    neg = cutlass.Array(cutlass.BFloat16, _VEC, alignment=_ALIGN)
    for lane in cutlass.range_constexpr(_VEC):
        neg[lane] = cutlass.Int16(_NEG_ZERO).bitcast(cutlass.BFloat16)
    idx = flat_tid
    while idx < count:
        for source in cutlass.range_constexpr(WORLD):
            if cutlass.const_expr(source != LOCAL_RANK):
                local_buffer.store(
                    neg[0:_VEC, cutlass.align(_ALIGN)],
                    base + Int64(source) * numel_i64 + Int64(idx) * Int64(_VEC),
                    _VEC,
                    alignment=_ALIGN,
                    is_volatile=True,
                )
        idx = idx + flat_stride


@cute.jit
def _finish_advance_if_last(
    entered_before,
    state_counter_ptr,
    state_signal_ptr,
    signal_state,
    signal_i32,
    ping_slot,
    active_vectors,
    grid_x,
):
    """The second half of ``_advance_signal_if_last_cta`` for an arrival issued earlier (X early2): the CTA whose
    arrival saw ``grid_x - 1`` earlier ones records this slot's vector count, resets the counter and advances the
    signal (the same three release stores)."""
    if entered_before == grid_x - Int32(1):
        ping_count_ptr = (
            signal_state.iterator + Int64(_SIGNAL_SLOT_COUNTS) + Int64(ping_slot)
        ).llvm_ptr
        next_signal = (signal_i32 + Int32(1)) % Int32(_PING_PONG)
        cute.arch.store(ping_count_ptr, active_vectors, sem="release", scope="gpu")
        cute.arch.store(state_counter_ptr, Int32(0), sem="release", scope="gpu")
        cute.arch.store(state_signal_ptr, next_signal, sem="release", scope="gpu")


class GroupRSAddRMSNormKernel:
    """Reduce-scatter of the group's o_proj partials + residual add + RMSNorm of the owned rows (one launch).

    ``oracle_local`` (P3 removal oracle, timing only, never in a counted run): the same launch, grid and per-CTA
    loads / stores with the exchange taken off the critical path. A CTA of a row another rank owns stores its
    sanitized partial row into this rank's OWN region of its own slot (local HBM instead of NVLink; no rank reads that
    region); a CTA of an owned row reads each peer region of its own slot once with no readiness poll (it holds the
    cleared sentinel, -0.0, so the sum is this rank's partial alone) and runs the same add + RMSNorm. The PDL wait on
    o_proj, the slot clear and the slot counter are unchanged. Outputs are wrong (finite)."""

    def __init__(
        self,
        hidden_size: int,
        local_rank: int,
        world: int,
        oracle_local: bool = False,
        resident: bool = False,
        stamps: bool = False,
        early: bool = False,
        early2: bool = False,
    ):
        reference = FusedAddRMSNormKernel(cutlass.BFloat16, hidden_size, weight_bias=0.0)
        if reference.cluster_n != 1 or reference.vec_size != _VEC:
            raise ValueError(
                f"hidden size {hidden_size} is not one CTA per row in FusedAddRMSNormKernel"
            )
        num_vectors = hidden_size // _VEC
        num_threads = _num_threads(hidden_size, reference.threads_per_row)
        if num_threads == 0:
            raise ValueError(f"no CTA size tiles the {num_vectors} vectors of a row")
        if reference.threads_per_row * reference.num_vec_blocks * _VEC != hidden_size:
            raise ValueError("FusedAddRMSNormKernel does not cover the row exactly")
        self.H = hidden_size
        self.local_rank = local_rank
        self.world = world
        self.oracle_local = oracle_local
        # X resident: no PDL wait on o_proj; every CTA polls its row of the o_proj output (written into the
        # workspace's sentinel buffer, ``_X_UNWRITTEN``) and puts the marker back after reading it.
        self.resident = resident
        # X stamps: %globaltimer per CTA into a per-width ring (``_X_STAMP_WORDS`` int64 per CTA).
        self.stamps = stamps
        # X early: the slot signal read, the CTA arrival / slot advance, the previous slot's clear and the owned
        # row's residual load run before the PDL wait (resident: before the data poll), off the o_proj -> RS path.
        # They touch nothing o_proj writes; their producers (the previous transition, the previous MoE tail) finished
        # layers earlier. Same arithmetic: bitwise. Precondition: the previous group transition has completed when
        # this kernel starts, i.e. every kernel between them waits before it triggers its dependents (o_proj on
        # cuBLAS does). Never launch it as the PDL dependent of another transition kernel: that one triggers right
        # after its wait while it still polls the slot this kernel clears (a hang, JHB 2815981).
        self.early = early or early2
        # X early2 (trim of early's pre-wait chain, same arithmetic): the owned row's residual load is issued first,
        # the three slot counts are loaded (relaxed: their writers, earlier launches, have completed) next to the slot
        # signal instead of after it, and thread 0's arrival atomic is a release (no acquire stall) whose result is
        # read only at the kernel's end, where the last arrival makes the same three release stores.
        self.early2 = early2
        self.num_threads = num_threads
        self.vectors_per_thread = num_vectors // num_threads
        self.weight_bias = reference.weight_bias
        self.ref_threads_per_row = reference.threads_per_row
        self.ref_warps_per_row = reference.warps_per_row
        self.ref_vec_blocks = reference.num_vec_blocks

    def _smem_size_in_bytes(self) -> int:
        return self.H * 4 + self.ref_warps_per_row * 4 + 16

    @cute.jit
    def __call__(
        self,
        mPartial: cute.Tensor,
        mResidual: cute.Tensor,
        mOut: cute.Tensor,
        mW: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        rows: Int32,
        width: Int32,
        eps: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPartial,
            mResidual,
            mOut,
            mW,
            buffers,
            signal_state,
            rows,
            width,
            eps,
            stamp_addr,
            enable_pdl,
        ).launch(
            grid=[width * Int32(self.world), 1, 1],
            block=[self.num_threads, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPartial: cute.Tensor,
        mResidual: cute.Tensor,
        mOut: cute.Tensor,
        mW: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        rows: Int32,
        width: Int32,
        eps: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.warp_idx()
        st0 = Int64(0)
        st1 = Int64(0)
        st2 = Int64(0)
        st3 = Int64(0)
        st4 = Int64(0)
        st5 = Int64(0)
        st6 = Int64(0)
        arr0 = Int64(0)
        arr1 = Int64(0)
        arr2 = Int64(0)
        arr3 = Int64(0)
        if cutlass.const_expr(self.stamps):
            st0 = _x_now()

        H = self.H
        LOCAL_RANK: cutlass.Constexpr[int] = self.local_rank
        WORLD: cutlass.Constexpr[int] = self.world
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        ref_threads_per_row: cutlass.Constexpr[int] = self.ref_threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.ref_warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.ref_vec_blocks
        weight_bias = self.weight_bias

        smem = cutlass.utils.SmemAllocator()
        sH = smem.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((1, ref_warps_per_row)), byte_alignment=4
        )
        sRstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=4)
        vH = cute.zipped_divide(sH, (_VEC,))

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        buffer_arrays = [cutlass.make_array_view(b) for b in buffers]
        local_buffer = buffer_arrays[LOCAL_RANK]
        partial_array = cutlass.make_array_view(mPartial)
        numel_i64 = Int64(cute.size(buffers[0], mode=[2]))

        # The norm weight is a parameter: load it before the wait.
        gW = cute.zipped_divide(mW, (_VEC,))
        w_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        for i in cutlass.range_constexpr(vectors_per_thread):
            v = tidx + i * num_threads
            cute.copy(bf16_atom, _aligned(gW[(None,), v], vec_bytes), w_vec[None, i])

        state_counter_ptr = (signal_state.iterator + Int64(_SIGNAL_COUNTER)).llvm_ptr
        state_signal_ptr = (signal_state.iterator + Int64(_SIGNAL_VALUE)).llvm_ptr
        row = bidx
        owner = row // width
        local_row = row - owner * width
        res_pre = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        entered_before = Int32(0)
        if cutlass.const_expr(self.early2):
            if owner == Int32(LOCAL_RANK):
                if row < rows:
                    gResPre2 = cute.zipped_divide(mResidual[local_row, None], (_VEC,))
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        cute.copy(
                            bf16_atom, _aligned(gResPre2[(None,), v], vec_bytes), res_pre[None, i]
                        )
            counts_base = signal_state.iterator + Int64(_SIGNAL_SLOT_COUNTS)
            count0 = cute.arch.load(
                (counts_base + Int64(0)).llvm_ptr, Int32, sem="relaxed", scope="gpu"
            )
            count1 = cute.arch.load(
                (counts_base + Int64(1)).llvm_ptr, Int32, sem="relaxed", scope="gpu"
            )
            count2 = cute.arch.load(
                (counts_base + Int64(2)).llvm_ptr, Int32, sem="relaxed", scope="gpu"
            )
            signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
            signal_i64 = Int64(signal_i32)
            ping_slot = signal_i64 % Int64(_PING_PONG)
            ping_base = ping_slot * Int64(WORLD) * numel_i64
            # Every thread of this CTA has its signal before thread 0 arrives (the last arrival advances it).
            cute.arch.barrier()
            if tidx == 0:
                entered_before = _prims.atomicrmw(
                    _prims.AtomicOp.ADD,
                    state_counter_ptr,
                    Int32(1),
                    mem_order=_prims.MemOrder.RELEASE,
                    syncscope=_prims.MemScope.GPU,
                )
            prev_slot = (signal_i64 + Int64(_PING_PONG - 1)) % Int64(_PING_PONG)
            prev_count = count2
            if prev_slot == Int64(0):
                prev_count = count0
            if prev_slot == Int64(1):
                prev_count = count1
            _clear_slot_with_count(
                local_buffer,
                prev_slot,
                prev_count,
                numel_i64,
                bidx * num_threads + tidx,
                grid_x * num_threads,
                LOCAL_RANK,
                WORLD,
            )
        elif cutlass.const_expr(self.early):
            signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
            signal_i64 = Int64(signal_i32)
            ping_slot = signal_i64 % Int64(_PING_PONG)
            ping_base = ping_slot * Int64(WORLD) * numel_i64
            # Every thread of this CTA has its signal before thread 0 arrives (the last arrival advances it).
            cute.arch.barrier()
            if tidx == 0:
                _ar._advance_signal_if_last_cta(
                    state_counter_ptr,
                    state_signal_ptr,
                    signal_state,
                    signal_i32,
                    ping_slot,
                    width * Int32(H // _VEC),
                    grid_x,
                )
            _clear_previous_slot(
                signal_state,
                local_buffer,
                signal_i64,
                numel_i64,
                bidx * num_threads + tidx,
                grid_x * num_threads,
                LOCAL_RANK,
                WORLD,
            )
            if owner == Int32(LOCAL_RANK):
                if row < rows:
                    gResPre = cute.zipped_divide(mResidual[local_row, None], (_VEC,))
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        cute.copy(
                            bf16_atom, _aligned(gResPre[(None,), v], vec_bytes), res_pre[None, i]
                        )

        if cutlass.const_expr(enable_pdl):
            if cutlass.const_expr(not self.resident):
                cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.stamps):
            st1 = _x_now()

        if cutlass.const_expr(not self.early):
            signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
            signal_i64 = Int64(signal_i32)
            ping_slot = signal_i64 % Int64(_PING_PONG)
            ping_base = ping_slot * Int64(WORLD) * numel_i64

            _clear_previous_slot(
                signal_state,
                local_buffer,
                signal_i64,
                numel_i64,
                bidx * num_threads + tidx,
                grid_x * num_threads,
                LOCAL_RANK,
                WORLD,
            )
        if cutlass.const_expr(self.stamps):
            st2 = _x_now()
        unwritten = cutlass.Array(cutlass.BFloat16, _VEC, alignment=_ALIGN)
        for lane in cutlass.range_constexpr(_VEC):
            unwritten[lane] = cutlass.Int16(_X_UNWRITTEN).bitcast(cutlass.BFloat16)

        row_base = Int64(local_row) * Int64(H)
        if owner != Int32(LOCAL_RANK):
            # Push this rank's partial of a row another rank owns into this rank's region of its slot.
            if row < rows:
                for i in cutlass.range_constexpr(vectors_per_thread):
                    v = tidx + i * num_threads
                    poff = Int64(row) * Int64(H) + Int64(v * _VEC)
                    if cutlass.const_expr(self.resident):
                        values = partial_array.load(poff, _VEC, alignment=_ALIGN, is_volatile=True)
                        while not _x_written(values):
                            values = partial_array.load(
                                poff, _VEC, alignment=_ALIGN, is_volatile=True
                            )
                        partial_array.store(
                            unwritten[0:_VEC, cutlass.align(_ALIGN)],
                            poff,
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                    else:
                        values = partial_array.load(poff, _VEC, alignment=_ALIGN)
                    if cutlass.const_expr(self.stamps):
                        st3 = _x_now()
                    clean = _sanitize(values)
                    if cutlass.const_expr(self.oracle_local):
                        # Oracle: the same 16-byte store into this rank's own (never read) region of its own slot.
                        local_buffer.store(
                            clean[0:_VEC, cutlass.align(_ALIGN)],
                            ping_base + Int64(LOCAL_RANK) * numel_i64 + row_base + Int64(v * _VEC),
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                    for target in cutlass.range_constexpr(0 if self.oracle_local else WORLD):
                        if cutlass.const_expr(target != LOCAL_RANK):
                            if owner == Int32(target):
                                buffer_arrays[target].store(
                                    clean[0:_VEC, cutlass.align(_ALIGN)],
                                    ping_base
                                    + Int64(LOCAL_RANK) * numel_i64
                                    + row_base
                                    + Int64(v * _VEC),
                                    _VEC,
                                    alignment=_ALIGN,
                                    is_volatile=True,
                                )
                if cutlass.const_expr(self.stamps):
                    st4 = _x_now()
        else:
            gResidual = cute.zipped_divide(mResidual[local_row, None], (_VEC,))
            gOut = cute.zipped_divide(mOut[local_row, None], (_VEC,))
            if row < rows:
                h_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), Float32)
                for i in cutlass.range_constexpr(vectors_per_thread):
                    v = tidx + i * num_threads
                    poff = Int64(row) * Int64(H) + Int64(v * _VEC)
                    if cutlass.const_expr(self.resident):
                        own = partial_array.load(poff, _VEC, alignment=_ALIGN, is_volatile=True)
                        while not _x_written(own):
                            own = partial_array.load(poff, _VEC, alignment=_ALIGN, is_volatile=True)
                        partial_array.store(
                            unwritten[0:_VEC, cutlass.align(_ALIGN)],
                            poff,
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                    else:
                        own = partial_array.load(poff, _VEC, alignment=_ALIGN)
                    if cutlass.const_expr(self.stamps):
                        st3 = _x_now()
                    own_clean = _sanitize(own)
                    # Sum in rank order 0..t-1 in FP32 from a +0.0 seed, rounded once (the one-shot all-reduce).
                    acc = cute.make_rmem_tensor((_VEC,), Float32)
                    acc.fill(0.0)
                    for source in cutlass.range_constexpr(WORLD):
                        if cutlass.const_expr(source == LOCAL_RANK):
                            for lane in cutlass.range_constexpr(_VEC):
                                acc[lane] = acc[lane] + Float32(own_clean[lane])
                        else:
                            offset = (
                                ping_base + Int64(source) * numel_i64 + row_base + Int64(v * _VEC)
                            )
                            peer = local_buffer.load(
                                offset, _VEC, alignment=_ALIGN, is_volatile=True
                            )
                            if cutlass.const_expr(not self.oracle_local):
                                while not _ar._all_bf16x8_lanes_ready(peer):
                                    peer = local_buffer.load(
                                        offset, _VEC, alignment=_ALIGN, is_volatile=True
                                    )
                            if cutlass.const_expr(self.stamps):
                                if cutlass.const_expr(source == 0):
                                    arr0 = _x_now()
                                if cutlass.const_expr(source == 1):
                                    arr1 = _x_now()
                                if cutlass.const_expr(source == 2):
                                    arr2 = _x_now()
                                if cutlass.const_expr(source == 3):
                                    arr3 = _x_now()
                            for lane in cutlass.range_constexpr(_VEC):
                                acc[lane] = acc[lane] + Float32(peer[lane])
                    ar = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                    ar.store(acc.load().to(cutlass.BFloat16))
                    residual_in = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                    if cutlass.const_expr(self.early):
                        residual_in.store(res_pre[None, i].load())
                    else:
                        cute.copy(
                            bf16_atom, _aligned(gResidual[(None,), v], vec_bytes), residual_in
                        )
                    # FusedAddRMSNormKernel: h = input + residual in FP32; the residual keeps bf16(h).
                    h = ar.load().to(Float32) + residual_in.load().to(Float32)
                    h_vec[None, i].store(h)
                    residual_out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                    residual_out.store(h.to(cutlass.BFloat16))
                    cute.copy(bf16_atom, residual_out, _aligned(gResidual[(None,), v], vec_bytes))
                    cute.autovec_copy(h_vec[None, i], vH[(None,), v])
                if cutlass.const_expr(self.stamps):
                    st4 = _x_now()

                cute.arch.barrier()
                if cutlass.const_expr(self.stamps):
                    st5 = _x_now()
                if warp_idx < ref_warps_per_row:
                    fragment = cute.make_rmem_tensor((_VEC, ref_vec_blocks), Float32)
                    for b in cutlass.range_constexpr(ref_vec_blocks):
                        cute.autovec_copy(
                            vH[(None,), tidx + b * ref_threads_per_row], fragment[None, b]
                        )
                    h_rows = fragment.load()
                    h_sq = h_rows * h_rows
                    sum_sq = row_reduce_sum_multirow(
                        h_sq, ref_threads_per_row, reduction_buffer, None, 1
                    )
                    mean_sq = sum_sq / Float32(H)
                    rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
                    if tidx == 0:
                        sRstd[0] = rstd
                else:
                    cute.arch.barrier()
                cute.arch.barrier()
                rstd = sRstd[0]
                for i in cutlass.range_constexpr(vectors_per_thread):
                    v = tidx + i * num_threads
                    w = w_vec[None, i].load().to(Float32)
                    y = h_vec[None, i].load() * rstd * (w + Float32(weight_bias))
                    out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                    out.store(y.to(cutlass.BFloat16))
                    cute.copy(bf16_atom, out, _aligned(gOut[(None,), v], vec_bytes))
                if cutlass.const_expr(self.stamps):
                    st6 = _x_now()
            else:
                # A padding row of the last slice: zero rows.
                zero = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                zero.fill(0)
                for i in cutlass.range_constexpr(vectors_per_thread):
                    v = tidx + i * num_threads
                    cute.copy(bf16_atom, zero, _aligned(gOut[(None,), v], vec_bytes))
                    cute.copy(bf16_atom, zero, _aligned(gResidual[(None,), v], vec_bytes))

        if tidx == 0:
            # Every peer region of this slot received width rows.
            if cutlass.const_expr(self.early2):
                _finish_advance_if_last(
                    entered_before,
                    state_counter_ptr,
                    state_signal_ptr,
                    signal_state,
                    signal_i32,
                    ping_slot,
                    width * Int32(H // _VEC),
                    grid_x,
                )
            if cutlass.const_expr(not self.early):
                _ar._advance_signal_if_last_cta(
                    state_counter_ptr,
                    state_signal_ptr,
                    signal_state,
                    signal_i32,
                    ping_slot,
                    width * Int32(H // _VEC),
                    grid_x,
                )
            if cutlass.const_expr(self.stamps):
                if stamp_addr != Int64(0):
                    st7 = _x_now()
                    # Launch number of this width's ring: CTA arrivals / grid (each launch of a ring has one grid).
                    ctr_ptr = cute.make_ptr(
                        Int64, stamp_addr, cute.AddressSpace.gmem, assumed_align=8
                    )
                    k = _prims.atomicrmw(
                        _prims.AtomicOp.ADD,
                        ctr_ptr.llvm_ptr,
                        Int64(1),
                        mem_order=_prims.MemOrder.RELAXED,
                        syncscope=_prims.MemScope.GPU,
                    )
                    launch = (k // Int64(grid_x)) % Int64(_X_STAMP_RING)
                    rec = cute.make_tensor(
                        cute.make_ptr(
                            Int64,
                            stamp_addr
                            + Int64(64)
                            + (launch * Int64(grid_x) + Int64(bidx)) * Int64(_X_STAMP_WORDS * 8),
                            cute.AddressSpace.gmem,
                            assumed_align=8,
                        ),
                        cute.make_layout((_X_STAMP_WORDS,)),
                    )
                    rec[0] = st0
                    rec[1] = st1
                    rec[2] = st2
                    rec[3] = st3
                    rec[4] = st4
                    rec[5] = st5
                    rec[6] = st6
                    rec[7] = st7
                    is_owner = Int64(0)
                    if owner == Int32(LOCAL_RANK):
                        is_owner = Int64(1)
                    rec[8] = Int64(row) + is_owner * Int64(65536) + Int64(rows) * Int64(1 << 32)
                    rec[9] = arr0
                    rec[10] = arr1
                    rec[11] = arr2
                    rec[12] = arr3
                    rec[13] = Int64(LOCAL_RANK)
                    rec[14] = k
                    rec[15] = Int64(grid_x)


@_dsl_user_op
def _x_nanosleep(ns: int, *, loc=None, ip=None) -> None:
    _llvm.inline_asm(
        None,
        [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _x_poll_written(array, offset, POLL_NS: cutlass.Constexpr[int]):
    """Volatile 16-byte reads of ``array[offset:offset + 8]`` until no lane holds ``_X_UNWRITTEN`` (resident RS)."""
    values = array.load(offset, _VEC, alignment=_ALIGN, is_volatile=True)
    while not _x_written(values):
        if cutlass.const_expr(POLL_NS > 0):
            _x_nanosleep(POLL_NS)
        values = array.load(offset, _VEC, alignment=_ALIGN, is_volatile=True)
    return values


@cute.jit
def _x_spin_ns(delay_ns: cutlass.Constexpr[int]):
    """Lab-only: busy-wait ``delay_ns`` on %globaltimer (the race test's delayed CTAs)."""
    t0 = _x_now()
    tnow = _x_now()
    while tnow - t0 < Int64(delay_ns):
        tnow = _x_now()


class GroupRSAddRMSNormEarly3Kernel(GroupRSAddRMSNormKernel):
    """X2a: the early RS with its pre-wait bookkeeping on one extra warp (``num_threads + 32`` threads per CTA).

    Every memory operation and memory order of ``GroupRSAddRMSNormKernel(early=True)`` is kept: every thread reads
    the slot signal with ld.acquire.gpu, one CTA barrier, then ONE thread performs the acq_rel arrival atomic and, if it
    is the last arrival, the three release stores (``_advance_signal_if_last_cta``), and the previous slot is cleared
    after an ld.acquire.gpu of its recorded count that follows the signal's acquire (``_clear_previous_slot``). What
    moves is which threads do it: lane 0 of the extra warp arrives and advances, and the extra warp's 32 lanes of
    every CTA share the clear (flat index ``bidx * 32 + lane``, stride ``grid * 32``), so the 768 vector threads only
    read the signal, pass the barrier, prefetch the owned row's residual and take the PDL wait. The extra warp touches
    no vector and follows the same CTA barriers as the other threads. ``debug_delay_ns`` (lab race test only,
    constexpr): odd CTAs read the signal late, their extra warp clears late and their vector threads push late."""

    def __init__(
        self,
        hidden_size: int,
        local_rank: int,
        world: int,
        stamps: bool = False,
        debug_delay_ns: int = 0,
        resident: bool = False,
        poll_ns: int = 64,
    ):
        super().__init__(
            hidden_size, local_rank, world, resident=resident, stamps=stamps, early=True
        )
        self.debug_delay_ns = debug_delay_ns
        # X2c resident (stage-2 oracle): no PDL wait; each vector thread polls its 16-byte vector of the o_proj output
        # (the workspace's sentinel buffer) with a ``poll_ns`` nanosleep backoff and puts the marker back after reading.
        self.poll_ns = poll_ns

    @cute.jit
    def __call__(
        self,
        mPartial: cute.Tensor,
        mResidual: cute.Tensor,
        mOut: cute.Tensor,
        mW: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        rows: Int32,
        width: Int32,
        eps: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mPartial,
            mResidual,
            mOut,
            mW,
            buffers,
            signal_state,
            rows,
            width,
            eps,
            stamp_addr,
            enable_pdl,
        ).launch(
            grid=[width * Int32(self.world), 1, 1],
            block=[self.num_threads + 32, 1, 1],
            smem=self._smem_size_in_bytes(),
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPartial: cute.Tensor,
        mResidual: cute.Tensor,
        mOut: cute.Tensor,
        mW: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        rows: Int32,
        width: Int32,
        eps: Float32,
        stamp_addr: Int64,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        warp_idx = cute.arch.warp_idx()
        st0 = Int64(0)
        st1 = Int64(0)
        st2 = Int64(0)
        st3 = Int64(0)
        st4 = Int64(0)
        st5 = Int64(0)
        st6 = Int64(0)
        arr0 = Int64(0)
        arr1 = Int64(0)
        arr2 = Int64(0)
        arr3 = Int64(0)
        if cutlass.const_expr(self.stamps):
            st0 = _x_now()

        H = self.H
        LOCAL_RANK: cutlass.Constexpr[int] = self.local_rank
        WORLD: cutlass.Constexpr[int] = self.world
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread
        ref_threads_per_row: cutlass.Constexpr[int] = self.ref_threads_per_row
        ref_warps_per_row: cutlass.Constexpr[int] = self.ref_warps_per_row
        ref_vec_blocks: cutlass.Constexpr[int] = self.ref_vec_blocks
        DELAY: cutlass.Constexpr[int] = self.debug_delay_ns
        weight_bias = self.weight_bias

        smem = cutlass.utils.SmemAllocator()
        sH = smem.allocate_tensor(Float32, cute.make_layout((H,)), byte_alignment=16)
        reduction_buffer = smem.allocate_tensor(
            Float32, cute.make_layout((1, ref_warps_per_row)), byte_alignment=4
        )
        sRstd = smem.allocate_tensor(Float32, cute.make_layout((1,)), byte_alignment=4)
        vH = cute.zipped_divide(sH, (_VEC,))

        bf16_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128
        )
        vec_bytes = _VEC * cutlass.BFloat16.width // 8

        buffer_arrays = [cutlass.make_array_view(b) for b in buffers]
        local_buffer = buffer_arrays[LOCAL_RANK]
        partial_array = cutlass.make_array_view(mPartial)
        numel_i64 = Int64(cute.size(buffers[0], mode=[2]))

        # The norm weight is a parameter: load it before the wait (vector threads only).
        gW = cute.zipped_divide(mW, (_VEC,))
        w_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        if tidx < Int32(num_threads):
            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                cute.copy(bf16_atom, _aligned(gW[(None,), v], vec_bytes), w_vec[None, i])

        state_counter_ptr = (signal_state.iterator + Int64(_SIGNAL_COUNTER)).llvm_ptr
        state_signal_ptr = (signal_state.iterator + Int64(_SIGNAL_VALUE)).llvm_ptr
        row = bidx
        owner = row // width
        local_row = row - owner * width
        res_pre = cute.make_rmem_tensor((_VEC, vectors_per_thread), cutlass.BFloat16)
        if cutlass.const_expr(DELAY > 0):
            if bidx % Int32(2) == Int32(1):
                _x_spin_ns(DELAY)
        signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
        signal_i64 = Int64(signal_i32)
        ping_slot = signal_i64 % Int64(_PING_PONG)
        ping_base = ping_slot * Int64(WORLD) * numel_i64
        # Every thread of this CTA has its signal before the extra warp's lane 0 arrives (the last arrival advances).
        cute.arch.barrier()
        if tidx >= Int32(num_threads):
            lane = tidx - Int32(num_threads)
            if lane == Int32(0):
                _ar._advance_signal_if_last_cta(
                    state_counter_ptr,
                    state_signal_ptr,
                    signal_state,
                    signal_i32,
                    ping_slot,
                    width * Int32(H // _VEC),
                    grid_x,
                )
            if cutlass.const_expr(DELAY > 0):
                if bidx % Int32(2) == Int32(1):
                    _x_spin_ns(DELAY)
            _clear_previous_slot(
                signal_state,
                local_buffer,
                signal_i64,
                numel_i64,
                bidx * Int32(32) + lane,
                grid_x * Int32(32),
                LOCAL_RANK,
                WORLD,
            )
        else:
            if owner == Int32(LOCAL_RANK):
                if row < rows:
                    gResPre = cute.zipped_divide(mResidual[local_row, None], (_VEC,))
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        cute.copy(
                            bf16_atom, _aligned(gResPre[(None,), v], vec_bytes), res_pre[None, i]
                        )

        if cutlass.const_expr(enable_pdl):
            if cutlass.const_expr(not self.resident):
                cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.stamps):
            st1 = _x_now()
            st2 = st1
        POLL_NS: cutlass.Constexpr[int] = self.poll_ns
        unwritten = cutlass.Array(cutlass.BFloat16, _VEC, alignment=_ALIGN)
        for lane in cutlass.range_constexpr(_VEC):
            unwritten[lane] = cutlass.Int16(_X_UNWRITTEN).bitcast(cutlass.BFloat16)

        row_base = Int64(local_row) * Int64(H)
        if owner != Int32(LOCAL_RANK):
            # Push this rank's partial of a row another rank owns into this rank's region of its slot.
            if row < rows:
                if tidx < Int32(num_threads):
                    if cutlass.const_expr(DELAY > 0):
                        if bidx % Int32(2) == Int32(1):
                            _x_spin_ns(DELAY)
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        poff = Int64(row) * Int64(H) + Int64(v * _VEC)
                        if cutlass.const_expr(self.resident):
                            values = _x_poll_written(partial_array, poff, POLL_NS)
                            partial_array.store(
                                unwritten[0:_VEC, cutlass.align(_ALIGN)],
                                poff,
                                _VEC,
                                alignment=_ALIGN,
                                is_volatile=True,
                            )
                        else:
                            values = partial_array.load(poff, _VEC, alignment=_ALIGN)
                        if cutlass.const_expr(self.stamps):
                            st3 = _x_now()
                        clean = _sanitize(values)
                        for target in cutlass.range_constexpr(WORLD):
                            if cutlass.const_expr(target != LOCAL_RANK):
                                if owner == Int32(target):
                                    buffer_arrays[target].store(
                                        clean[0:_VEC, cutlass.align(_ALIGN)],
                                        ping_base
                                        + Int64(LOCAL_RANK) * numel_i64
                                        + row_base
                                        + Int64(v * _VEC),
                                        _VEC,
                                        alignment=_ALIGN,
                                        is_volatile=True,
                                    )
                    if cutlass.const_expr(self.stamps):
                        st4 = _x_now()
        else:
            gResidual = cute.zipped_divide(mResidual[local_row, None], (_VEC,))
            gOut = cute.zipped_divide(mOut[local_row, None], (_VEC,))
            if row < rows:
                h_vec = cute.make_rmem_tensor((_VEC, vectors_per_thread), Float32)
                if tidx < Int32(num_threads):
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        poff = Int64(row) * Int64(H) + Int64(v * _VEC)
                        if cutlass.const_expr(self.resident):
                            own = _x_poll_written(partial_array, poff, POLL_NS)
                            partial_array.store(
                                unwritten[0:_VEC, cutlass.align(_ALIGN)],
                                poff,
                                _VEC,
                                alignment=_ALIGN,
                                is_volatile=True,
                            )
                        else:
                            own = partial_array.load(poff, _VEC, alignment=_ALIGN)
                        if cutlass.const_expr(self.stamps):
                            st3 = _x_now()
                        own_clean = _sanitize(own)
                        # Sum in rank order 0..t-1 in FP32 from a +0.0 seed, rounded once (the one-shot all-reduce).
                        acc = cute.make_rmem_tensor((_VEC,), Float32)
                        acc.fill(0.0)
                        for source in cutlass.range_constexpr(WORLD):
                            if cutlass.const_expr(source == LOCAL_RANK):
                                for lane in cutlass.range_constexpr(_VEC):
                                    acc[lane] = acc[lane] + Float32(own_clean[lane])
                            else:
                                offset = (
                                    ping_base
                                    + Int64(source) * numel_i64
                                    + row_base
                                    + Int64(v * _VEC)
                                )
                                peer = local_buffer.load(
                                    offset, _VEC, alignment=_ALIGN, is_volatile=True
                                )
                                while not _ar._all_bf16x8_lanes_ready(peer):
                                    peer = local_buffer.load(
                                        offset, _VEC, alignment=_ALIGN, is_volatile=True
                                    )
                                if cutlass.const_expr(self.stamps):
                                    if cutlass.const_expr(source == 0):
                                        arr0 = _x_now()
                                    if cutlass.const_expr(source == 1):
                                        arr1 = _x_now()
                                    if cutlass.const_expr(source == 2):
                                        arr2 = _x_now()
                                    if cutlass.const_expr(source == 3):
                                        arr3 = _x_now()
                                for lane in cutlass.range_constexpr(_VEC):
                                    acc[lane] = acc[lane] + Float32(peer[lane])
                        ar = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                        ar.store(acc.load().to(cutlass.BFloat16))
                        residual_in = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                        residual_in.store(res_pre[None, i].load())
                        # FusedAddRMSNormKernel: h = input + residual in FP32; the residual keeps bf16(h).
                        h = ar.load().to(Float32) + residual_in.load().to(Float32)
                        h_vec[None, i].store(h)
                        residual_out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                        residual_out.store(h.to(cutlass.BFloat16))
                        cute.copy(
                            bf16_atom, residual_out, _aligned(gResidual[(None,), v], vec_bytes)
                        )
                        cute.autovec_copy(h_vec[None, i], vH[(None,), v])
                if cutlass.const_expr(self.stamps):
                    st4 = _x_now()

                cute.arch.barrier()
                if cutlass.const_expr(self.stamps):
                    st5 = _x_now()
                if warp_idx < ref_warps_per_row:
                    fragment = cute.make_rmem_tensor((_VEC, ref_vec_blocks), Float32)
                    for b in cutlass.range_constexpr(ref_vec_blocks):
                        cute.autovec_copy(
                            vH[(None,), tidx + b * ref_threads_per_row], fragment[None, b]
                        )
                    h_rows = fragment.load()
                    h_sq = h_rows * h_rows
                    sum_sq = row_reduce_sum_multirow(
                        h_sq, ref_threads_per_row, reduction_buffer, None, 1
                    )
                    mean_sq = sum_sq / Float32(H)
                    rstd = cute.math.rsqrt(mean_sq + eps, fastmath=True)
                    if tidx == 0:
                        sRstd[0] = rstd
                else:
                    cute.arch.barrier()
                cute.arch.barrier()
                rstd = sRstd[0]
                if tidx < Int32(num_threads):
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        w = w_vec[None, i].load().to(Float32)
                        y = h_vec[None, i].load() * rstd * (w + Float32(weight_bias))
                        out = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                        out.store(y.to(cutlass.BFloat16))
                        cute.copy(bf16_atom, out, _aligned(gOut[(None,), v], vec_bytes))
                if cutlass.const_expr(self.stamps):
                    st6 = _x_now()
            else:
                # A padding row of the last slice: zero rows.
                if tidx < Int32(num_threads):
                    zero = cute.make_rmem_tensor((_VEC,), cutlass.BFloat16)
                    zero.fill(0)
                    for i in cutlass.range_constexpr(vectors_per_thread):
                        v = tidx + i * num_threads
                        cute.copy(bf16_atom, zero, _aligned(gOut[(None,), v], vec_bytes))
                        cute.copy(bf16_atom, zero, _aligned(gResidual[(None,), v], vec_bytes))

        if cutlass.const_expr(self.stamps):
            if tidx == 0:
                if stamp_addr != Int64(0):
                    st7 = _x_now()
                    ctr_ptr = cute.make_ptr(
                        Int64, stamp_addr, cute.AddressSpace.gmem, assumed_align=8
                    )
                    k = _prims.atomicrmw(
                        _prims.AtomicOp.ADD,
                        ctr_ptr.llvm_ptr,
                        Int64(1),
                        mem_order=_prims.MemOrder.RELAXED,
                        syncscope=_prims.MemScope.GPU,
                    )
                    launch = (k // Int64(grid_x)) % Int64(_X_STAMP_RING)
                    rec = cute.make_tensor(
                        cute.make_ptr(
                            Int64,
                            stamp_addr
                            + Int64(64)
                            + (launch * Int64(grid_x) + Int64(bidx)) * Int64(_X_STAMP_WORDS * 8),
                            cute.AddressSpace.gmem,
                            assumed_align=8,
                        ),
                        cute.make_layout((_X_STAMP_WORDS,)),
                    )
                    rec[0] = st0
                    rec[1] = st1
                    rec[2] = st2
                    rec[3] = st3
                    rec[4] = st4
                    rec[5] = st5
                    rec[6] = st6
                    rec[7] = st7
                    is_owner = Int64(0)
                    if owner == Int32(LOCAL_RANK):
                        is_owner = Int64(1)
                    rec[8] = Int64(row) + is_owner * Int64(65536) + Int64(rows) * Int64(1 << 32)
                    rec[9] = arr0
                    rec[10] = arr1
                    rec[11] = arr2
                    rec[12] = arr3
                    rec[13] = Int64(LOCAL_RANK)
                    rec[14] = k
                    rec[15] = Int64(grid_x)


class GroupAllGatherRowsKernel:
    """All-gather of the group's row slices: ``out[s * w + i] = in_s[i]`` (one launch). With ``pre_pushed`` the
    producer already stored this rank's rows into the peers' slot and the output's own block (``tail_push``): the
    launch only polls and copies the peer rows."""

    def __init__(self, hidden_size: int, local_rank: int, world: int, pre_pushed: bool = False):
        num_vectors = hidden_size // _VEC
        num_threads = 0
        for warps in range(32, 0, -1):
            if num_vectors % (warps * 32) == 0:
                num_threads = warps * 32
                break
        if num_threads == 0:
            raise ValueError(f"no CTA size tiles the {num_vectors} vectors of a row")
        self.H = hidden_size
        self.local_rank = local_rank
        self.world = world
        self.pre_pushed = pre_pushed
        self.num_threads = num_threads
        self.vectors_per_thread = num_vectors // num_threads

    @cute.jit
    def __call__(
        self,
        mIn: cute.Tensor,
        mOut: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        width: Int32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(mIn, mOut, buffers, signal_state, width, enable_pdl).launch(
            grid=[width * Int32(self.world), 1, 1],
            block=[self.num_threads, 1, 1],
            stream=stream,
            use_pdl=enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mIn: cute.Tensor,
        mOut: cute.Tensor,
        buffers: List[cute.Tensor],
        signal_state: cute.Tensor,
        width: Int32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()

        H = self.H
        LOCAL_RANK: cutlass.Constexpr[int] = self.local_rank
        WORLD: cutlass.Constexpr[int] = self.world
        num_threads: cutlass.Constexpr[int] = self.num_threads
        vectors_per_thread: cutlass.Constexpr[int] = self.vectors_per_thread

        buffer_arrays = [cutlass.make_array_view(b) for b in buffers]
        local_buffer = buffer_arrays[LOCAL_RANK]
        in_array = cutlass.make_array_view(mIn)
        out_array = cutlass.make_array_view(mOut)
        numel_i64 = Int64(cute.size(buffers[0], mode=[2]))

        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        state_counter_ptr = (signal_state.iterator + Int64(_SIGNAL_COUNTER)).llvm_ptr
        state_signal_ptr = (signal_state.iterator + Int64(_SIGNAL_VALUE)).llvm_ptr
        signal_i32 = cute.arch.load(state_signal_ptr, Int32, sem="acquire", scope="gpu")
        signal_i64 = Int64(signal_i32)
        ping_slot = signal_i64 % Int64(_PING_PONG)
        ping_base = ping_slot * Int64(WORLD) * numel_i64

        _clear_previous_slot(
            signal_state,
            local_buffer,
            signal_i64,
            numel_i64,
            bidx * num_threads + tidx,
            grid_x * num_threads,
            LOCAL_RANK,
            WORLD,
        )

        row = bidx
        owner = row // width
        local_row = row - owner * width
        row_base = Int64(local_row) * Int64(H)
        out_base = Int64(row) * Int64(H)
        if owner == Int32(LOCAL_RANK):
            for i in cutlass.range_constexpr(0 if self.pre_pushed else vectors_per_thread):
                v = tidx + i * num_threads
                values = in_array.load(row_base + Int64(v * _VEC), _VEC, alignment=_ALIGN)
                clean = _sanitize(values)
                for target in cutlass.range_constexpr(WORLD):
                    if cutlass.const_expr(target != LOCAL_RANK):
                        buffer_arrays[target].store(
                            clean[0:_VEC, cutlass.align(_ALIGN)],
                            ping_base + Int64(LOCAL_RANK) * numel_i64 + row_base + Int64(v * _VEC),
                            _VEC,
                            alignment=_ALIGN,
                            is_volatile=True,
                        )
                out_array.store(
                    clean[0:_VEC, cutlass.align(_ALIGN)],
                    out_base + Int64(v * _VEC),
                    _VEC,
                    alignment=_ALIGN,
                )
        else:
            for i in cutlass.range_constexpr(vectors_per_thread):
                v = tidx + i * num_threads
                offset = ping_base + Int64(owner) * numel_i64 + row_base + Int64(v * _VEC)
                peer = local_buffer.load(offset, _VEC, alignment=_ALIGN, is_volatile=True)
                while not _ar._all_bf16x8_lanes_ready(peer):
                    peer = local_buffer.load(offset, _VEC, alignment=_ALIGN, is_volatile=True)
                copy = cutlass.Array(cutlass.BFloat16, _VEC, alignment=_ALIGN)
                for lane in cutlass.range_constexpr(_VEC):
                    copy[lane] = peer[lane]
                out_array.store(
                    copy[0:_VEC, cutlass.align(_ALIGN)],
                    out_base + Int64(v * _VEC),
                    _VEC,
                    alignment=_ALIGN,
                )

        if tidx == 0:
            _ar._advance_signal_if_last_cta(
                state_counter_ptr,
                state_signal_ptr,
                signal_state,
                signal_i32,
                ping_slot,
                width * Int32(H // _VEC),
                grid_x,
            )


def _num_threads(hidden_size: int, ref_threads_per_row: int) -> int:
    """The largest CTA (at most 1024 threads, whole warps) giving each thread whole vectors."""
    num_vectors = hidden_size // _VEC
    for warps in range(32, 0, -1):
        threads = warps * 32
        if num_vectors % threads == 0 and threads >= ref_threads_per_row:
            return threads
    return 0


def _fake(dtype, shape, align=_ALIGN):
    order = tuple(range(len(shape) - 1, -1, -1))
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=order, assumed_align=align
    )


@functools.cache
def _compile_rs(
    hidden_size: int,
    local_rank: int,
    world: int,
    enable_pdl: bool,
    oracle_local: bool = False,
    resident: bool = False,
    stamps: bool = False,
    early: bool = False,
    early2: bool = False,
    early3: bool = False,
    debug_delay_ns: int = 0,
):
    if early3:
        if oracle_local or early2:
            raise ValueError("early3 is its own kernel: no oracle / early2 variants")
        kernel = GroupRSAddRMSNormEarly3Kernel(
            hidden_size,
            local_rank,
            world,
            stamps=stamps,
            debug_delay_ns=debug_delay_ns,
            resident=resident,
        )
    else:
        kernel = GroupRSAddRMSNormKernel(
            hidden_size, local_rank, world, oracle_local, resident, stamps, early, early2
        )
    rows = cute.sym_int32()
    width = cute.sym_int32()
    numel = cute.sym_int32(divisibility=_VEC)
    buffers = [_fake(cutlass.BFloat16, (_PING_PONG, world, numel)) for _ in range(world)]
    return cute.compile(
        kernel,
        _fake(cutlass.BFloat16, (rows, hidden_size)),
        _fake(cutlass.BFloat16, (width, hidden_size)),
        _fake(cutlass.BFloat16, (width, hidden_size)),
        _fake(cutlass.BFloat16, (hidden_size,)),
        buffers,
        _fake(cutlass.Int32, (_SIGNAL_STATE_SIZE,), 4),
        Int32(1),
        Int32(1),
        Float32(1e-6),
        Int64(0),
        enable_pdl,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_ag(
    hidden_size: int, local_rank: int, world: int, enable_pdl: bool, pre_pushed: bool = False
):
    kernel = GroupAllGatherRowsKernel(hidden_size, local_rank, world, pre_pushed)
    width = cute.sym_int32()
    rows = cute.sym_int32()
    numel = cute.sym_int32(divisibility=_VEC)
    buffers = [_fake(cutlass.BFloat16, (_PING_PONG, world, numel)) for _ in range(world)]
    return cute.compile(
        kernel,
        _fake(cutlass.BFloat16, (width, hidden_size)),
        _fake(cutlass.BFloat16, (rows, hidden_size)),
        buffers,
        _fake(cutlass.Int32, (_SIGNAL_STATE_SIZE,), 4),
        Int32(1),
        enable_pdl,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


#: (oracle_local, resident, stamps, early, early2, early3): the RS variant the model launches (set by modeling.py).
_X_PRECOMPILE: tuple = ()


@dataclass
class GroupWorkspace:
    """The group's Lamport slots (symmetric memory) and device slot state, and the compiled transitions."""

    hidden: int
    max_width: int
    rank_in_group: int
    world: int
    buffer: torch.Tensor
    peer_buffers: list
    state: torch.Tensor
    enable_pdl: bool

    def reduce_scatter_add_rmsnorm(
        self,
        partial: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        out: Optional[torch.Tensor] = None,
        oracle_local: bool = False,
        resident: bool = False,
        stamps: bool = False,
        early: bool = False,
        early2: bool = False,
        early3: bool = False,
        debug_delay_ns: int = 0,
    ) -> torch.Tensor:
        """``partial`` [R, H]: this rank's o_proj partial of the group's rows. ``residual`` [w, H] (in place): the
        owned rows' residual. Returns the owned rows' RMSNorm output [w, H]. ``oracle_local``: the P3 removal
        oracle's no-exchange variant (``GroupRSAddRMSNormKernel``; timing only)."""
        rows = int(partial.shape[0])
        width = int(residual.shape[0])
        if out is None:
            out = torch.empty_like(residual)
        if width == 0:
            return out
        if resident and partial.data_ptr() != self.x_partial_buffer().data_ptr():
            raise RuntimeError(
                "resident RS: the partial is not the workspace's o_proj output buffer"
            )
        kernel = _compile_rs(
            self.hidden,
            self.rank_in_group,
            self.world,
            self.enable_pdl,
            oracle_local,
            resident,
            stamps,
            early,
            early2,
            early3,
            debug_delay_ns,
        )
        ring = self.__dict__.get("_x_rings", {}).get(width) if stamps else None
        stamp_addr = ring.data_ptr() if ring is not None else 0
        kernel(
            partial,
            residual,
            out,
            weight,
            self.peer_buffers,
            self.state,
            rows,
            width,
            eps,
            stamp_addr,
        )
        return out

    # X: the resident RS's o_proj output buffer [world * max_width, H], all ``_X_UNWRITTEN`` between uses (the RS
    # CTA that reads a row puts the marker back), and the stamp rings (one per slice width, rows 0..7 of word 0 =
    # the CTA arrival counter).
    def x_partial_buffer(self) -> torch.Tensor:
        buf = self.__dict__.get("_x_partial")
        if buf is None:
            buf = torch.empty(
                (self.world * self.max_width, self.hidden),
                dtype=torch.bfloat16,
                device=self.state.device,
            )
            buf.view(torch.int16).fill_(_X_UNWRITTEN)
            self.__dict__["_x_partial"] = buf
        return buf

    def x_stamp_ring(self, width: int) -> torch.Tensor:
        rings = self.__dict__.setdefault("_x_rings", {})
        ring = rings.get(width)
        if ring is None:
            words = 8 + _X_STAMP_RING * width * self.world * _X_STAMP_WORDS
            ring = torch.zeros(words, dtype=torch.int64, device=self.state.device)
            rings[width] = ring
        return ring

    def allgather_rows(
        self, local: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``local`` [w, H]: this rank's rows. Returns ``[world * w, H]`` (rank-major)."""
        width, hidden = int(local.shape[0]), int(local.shape[1])
        if out is None:
            out = torch.empty((width * self.world, hidden), dtype=local.dtype, device=local.device)
        if width == 0:
            return out
        if width * hidden > self.max_width * self.hidden:
            raise ValueError(
                f"{width} x {hidden} rows exceed the workspace region ({self.max_width} x {self.hidden})"
            )
        kernel = _compile_ag(hidden, self.rank_in_group, self.world, self.enable_pdl)
        kernel(local, out, self.peer_buffers, self.state, width)
        return out

    def precompile(self, extra_gather_widths=()) -> None:
        _compile_rs(self.hidden, self.rank_in_group, self.world, self.enable_pdl)
        if _X_PRECOMPILE:
            _compile_rs(
                self.hidden, self.rank_in_group, self.world, self.enable_pdl, *_X_PRECOMPILE
            )
        for hidden in (self.hidden, *extra_gather_widths):
            _compile_ag(hidden, self.rank_in_group, self.world, self.enable_pdl)


def build_group_workspace(
    process_group, rank_in_group: int, world: int, hidden: int, max_width: int, enable_pdl: bool
) -> GroupWorkspace:
    """Collective over ``process_group`` (the attention group's ranks, in group-rank order)."""
    import torch.distributed._symmetric_memory as symm_mem

    dev = torch.device("cuda", torch.cuda.current_device())
    numel = max_width * hidden
    buffer = symm_mem.empty((_PING_PONG, world, numel), dtype=torch.bfloat16, device=dev)
    buffer.view(torch.int16).fill_(_NEG_ZERO)
    handle = symm_mem.rendezvous(buffer, group=process_group.group_name)
    peer_buffers = [handle.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)]
    state = torch.zeros(_SIGNAL_STATE_SIZE, dtype=torch.int32, device=dev)
    torch.cuda.synchronize()
    handle.barrier()
    return GroupWorkspace(
        hidden, max_width, rank_in_group, world, buffer, peer_buffers, state, enable_pdl
    )


__all__ = [
    "GroupAllGatherRowsKernel",
    "GroupRSAddRMSNormKernel",
    "GroupWorkspace",
    "build_group_workspace",
]
