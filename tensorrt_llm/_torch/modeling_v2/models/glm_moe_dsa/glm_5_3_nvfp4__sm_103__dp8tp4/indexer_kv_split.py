# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSA indexer's decode top-k with each request's KV split over the attention group (IDX I3, GLM-5.3 SM103 DP8xTP4).

Under attention-DP groups every rank of a group holds the group's requests and their indexer K cache. Today each rank
scores every request's verify window against its whole K cache (g <= 4: replicated) or a request shard does it per
request (g >= 5). Here rank ``r`` of the ``t = 4`` group ranks scores every request over a quarter of its KV and keeps
a local top-2048; the group exchanges the candidates and every rank merges them exactly:

1. per step (first target indexer layer, ``_kvs_meta_kernel``): request ``b`` with ``L = context_lens[b]`` (the
   verify window included) gets ``lo = 64 floor(r L / 256)``, ``hi = 64 floor((r + 1) L / 256)`` (``hi = L`` on rank
   3): the four quarters tile ``[0, L)`` on page boundaries. Outputs: the logits context ``max(hi - lo, rows)``, the
   block-table rows from page ``lo / 64``, the per-row top-k lengths (``hi - lo`` on ranks 0-2; the causal
   ``L - lo - rows + i + 1`` on rank 3, which holds the window) and ``lo`` per row; the DeepGEMM schedule follows.
2. the one-pass logits over the quarter (same kernel, same K, same arithmetic per position) and the built-in decode
   top-k with ``next_n = 1`` on the per-row lengths: indices local to the quarter, ``-1`` past a short row.
3. ``KVSplitMergeKernel`` (one CTA per row): each rank encodes its 2048 candidates (the order-preserving 32-bit key
   of the logit, the global index ``lo + local``) as two int32 words with bit 31 clear (``key >> 1``, then
   ``(key & 1) << 28 | index``; INT_MIN is the not-ready sentinel and an aligned 32-bit store is single-copy atomic),
   stores them into its region of every rank's slot (symmetric memory, its own included; 2 slots alternating by a
   device epoch), polls its own slot for the four regions of the row, resets every consumed word to the sentinel
   (self-cleaning), and selects the exact top-2048 of the 8192 candidates by key (4 radix passes of 8 bits on the
   32-bit key; ties at the threshold taken in one fixed order, the same on every rank, so all ranks write the same
   rows). Rows with fewer than 2048 valid positions keep all of them, ``-1`` after.

Exactness: the union of the four local top-2048 sets holds a top-2048 of the whole row, and the 2048 largest keys of
the union are the 2048 largest keys of the row (each quarter contributes min(2048, its count above any threshold)).
So the selected set equals the replicated top-k's set up to which elements tied at the threshold key are taken (the
replicated engine picks ties freely too). The order of the indices changes, so the sparse MLA sums in another order:
not bitwise.

Ownership (vprof/IDX3.md section 1): a launch's row-``j`` CTA on rank ``r`` writes ``slot[e % 2][r][j]`` of every
rank's buffer and is the only reader of ``slot[e % 2][p][j]`` (p = 0..3) in its own buffer, which it resets after the
read; the epoch ``e`` advances once per launch (last-arriving CTA), identically on every group rank, so slot ``s`` is
written again only two launches later, after the reader's reset is complete. Every group rank runs the same launches
(the switch, the row count and the capture state are group-uniform).
"""

from __future__ import annotations

import functools
from typing import List

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass._mlir.dialects import llvm as _llvm
from cutlass.cutlass_dsl import T as _T
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

_K = 2048  # top-k of the GLM-5.3 indexer
# int32 words per candidate (bit 31 clear: the key's high 31 bits, then key bit 0 and the 28-bit index)
_WORDS = 2
_SLOTS = 2
_SENTINEL = -2147483648  # int32 INT_MIN: the not-ready marker; payload words are < 2^31
_INVALID = 0x0FFFFFFF  # 28-bit index of an empty candidate (row shorter than k)
_INT_MIN = -2147483648


@triton.jit
def _kvs_meta_kernel(
    lens_ptr,
    bt_ptr,
    bt_s0,
    ctx_ptr,
    rowlen_ptr,
    rowlo_ptr,
    btq_ptr,
    btq_s0,
    maxb,
    rank,
    VR: tl.constexpr,
    LAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per request ``b``: this rank's KV quarter ``[lo, hi)``, its logits context, per-row top-k lengths and
    starts, and its block-table row from page ``lo / 64`` (0 past the table: a valid page, never selected)."""
    b = tl.program_id(0)
    seq = tl.load(lens_ptr + b)
    lo = 64 * ((rank * seq) // 256)
    hi = 64 * (((rank + 1) * seq) // 256)
    if rank == LAST:
        hi = seq
    ctx = tl.maximum(hi - lo, VR)
    tl.store(ctx_ptr + b, ctx)
    i = tl.arange(0, 8)
    full = hi - lo
    causal = (seq - lo) - VR + i + 1
    rl = tl.where(rank == LAST, causal, full)
    rl = tl.maximum(rl, 0)
    tl.store(rowlen_ptr + b * VR + i, rl, mask=i < VR)
    tl.store(rowlo_ptr + b * VR + i, lo + 0 * i, mask=i < VR)
    p0 = lo // 64
    for j0 in range(0, maxb, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        src = p0 + j
        v = tl.load(bt_ptr + b.to(tl.int64) * bt_s0 + src, mask=(j < maxb) & (src < maxb), other=0)
        tl.store(btq_ptr + b.to(tl.int64) * btq_s0 + j, v, mask=j < maxb)


# ------------------------------------------------------------------------------------------------------------------
# The exchange + merge (CuTe DSL): 512 threads per row, each owning candidates [4 t, 4 t + 4) of every rank (16 keys
# in registers); per-thread 16-byte pushes and polls (no CTA barrier on the exchange); the radix passes count into one
# shared 256-bin histogram (red.shared.add) and warp 0 picks the bin with a suffix scan + ballot; one packed CTA scan
# places the selected indices. (A Triton form of the same protocol measured 16.6-18.0 us per launch vs 13.6-15.5.)
_XM_THREADS = 512
_XM_CPT = _K // _XM_THREADS  # candidates per rank per thread
_XM_NK = 4 * _XM_CPT  # keys per thread
# cumulative radix masks of passes 0-3 (bits 31-24, 31-16, 31-8, 31-0) as signed int32
_XM_PMASKS = (-16777216, -65536, -256, -1)


@cute.jit
def _xm_ready4(v):
    ok = cutlass.Boolean(True)
    for i in cutlass.range_constexpr(4):
        ok = ok & (v[i] != cutlass.Int32(_SENTINEL))
    return ok


@cute.jit
def _xm_warp_suffix(val, lane):
    for o in (1, 2, 4, 8, 16):
        other = cute.arch.shuffle_sync_down(val, o, mask_and_clamp=31)
        if lane + cutlass.Int32(o) < cutlass.Int32(32):
            val = val + other
    return val


@cute.jit
def _xm_warp_incl(val, lane):
    for o in (1, 2, 4, 8, 16):
        other = cute.arch.shuffle_sync_up(val, o, mask_and_clamp=0)
        if lane >= cutlass.Int32(o):
            val = val + other
    return val


@cute.jit
def _xm_warp_sum(val):
    for o in (16, 8, 4, 2, 1):
        val = val + cute.arch.shuffle_sync_bfly(val, o)
    return val


class KVSplitMergeKernel:
    """The candidate exchange and exact merge of one row per CTA (module doc). ``early`` (lab positive control only)
    reads the producer-written inputs above the PDL wait; ``debug`` stores per-row state and phase stamps."""

    def __init__(self, early: bool = False, debug: bool = False):
        self.early = early
        self.debug = debug

    @cute.jit
    def __call__(
        self,
        mLocal: cute.Tensor,
        mLogits: cute.Tensor,
        mRowLo: cute.Tensor,
        mOut: cute.Tensor,
        buffers: List[cute.Tensor],
        mine: cute.Tensor,
        state: cute.Tensor,
        mDbg: cute.Tensor,
        rows: cutlass.Int32,
        rmax: cutlass.Int32,
        rank: cutlass.Int32,
        enable_pdl: cutlass.Constexpr[bool],
        stream,
    ):
        self.kernel(
            mLocal, mLogits, mRowLo, mOut, buffers, mine, state, mDbg, rmax, rank, enable_pdl
        ).launch(grid=[rows, 1, 1], block=[_XM_THREADS, 1, 1], stream=stream, use_pdl=enable_pdl)

    @cute.kernel
    def kernel(
        self,
        mLocal: cute.Tensor,
        mLogits: cute.Tensor,
        mRowLo: cute.Tensor,
        mOut: cute.Tensor,
        buffers: List[cute.Tensor],
        mine: cute.Tensor,
        state: cute.Tensor,
        mDbg: cute.Tensor,
        rmax: cutlass.Int32,
        rank: cutlass.Int32,
        enable_pdl: cutlass.Constexpr[bool],
    ):
        Int32, Int64 = cutlass.Int32, cutlass.Int64
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        lane = tidx % Int32(32)
        warp = tidx // Int32(32)
        K: cutlass.Constexpr[int] = _K
        CPT: cutlass.Constexpr[int] = _XM_CPT
        NK: cutlass.Constexpr[int] = _XM_NK
        NW: cutlass.Constexpr[int] = _XM_THREADS // 32
        hist = cutlass.Array(Int32, 256, space=cutlass.AddressSpace.smem, alignment=16)
        wcnt = cutlass.Array(Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
        wscan = cutlass.Array(Int32, 32, space=cutlass.AddressSpace.smem, alignment=16)
        sel = cutlass.Array(Int32, 4, space=cutlass.AddressSpace.smem, alignment=16)
        stamps = cutlass.Array(Int64, 8, space=cutlass.AddressSpace.rmem)
        if cutlass.const_expr(self.debug):
            stamps[0] = _xm_gt_ns()
        buf_views = [cutlass.make_array_view(b) for b in buffers]
        mine_view = cutlass.make_array_view(mine)
        local_view = cutlass.make_array_view(mLocal)
        if tidx < Int32(256):
            hist[tidx] = Int32(0)
        li = cutlass.Array(Int32, CPT, alignment=16)
        lo = Int32(0)
        vb = cutlass.Array(Int32, CPT, space=cutlass.AddressSpace.rmem)
        if cutlass.const_expr(self.early):
            # Lab positive control only: the producer-written inputs read above the PDL wait.
            li = local_view.load(Int64(row) * Int64(K) + Int64(tidx * CPT), CPT, alignment=16)
            lo = mRowLo[row]
            for i in cutlass.range_constexpr(CPT):
                vb[i] = Int32(0)
                if li[i] >= Int32(0):
                    vb[i] = mLogits[row, li[i]]
            if cutlass.const_expr(enable_pdl):
                cute.arch.griddepcontrol_wait()
        else:
            if cutlass.const_expr(enable_pdl):
                # Every input is a predecessor's output: every thread waits before its first load.
                cute.arch.griddepcontrol_wait()
            li = local_view.load(Int64(row) * Int64(K) + Int64(tidx * CPT), CPT, alignment=16)
            lo = mRowLo[row]
            for i in cutlass.range_constexpr(CPT):
                vb[i] = Int32(0)
                if li[i] >= Int32(0):
                    vb[i] = mLogits[row, li[i]]
        epoch = cute.arch.load(
            (state.iterator + Int64(1)).llvm_ptr, Int32, sem="acquire", scope="gpu"
        )
        slot = epoch & Int32(1)
        w0 = cutlass.Array(Int32, CPT, alignment=16)
        w1 = cutlass.Array(Int32, CPT, alignment=16)
        for i in cutlass.range_constexpr(CPT):
            ukey = vb[i] ^ ((vb[i] >> Int32(31)) | Int32(_INT_MIN))
            gidx = li[i] + lo
            if li[i] < Int32(0):
                ukey = Int32(0)
                gidx = Int32(_INVALID)
            w0[i] = (ukey >> Int32(1)) & Int32(0x7FFFFFFF)
            w1[i] = ((ukey & Int32(1)) << Int32(28)) | gidx
        if cutlass.const_expr(self.debug):
            stamps[1] = _xm_gt_ns()
        own = (Int64(slot * Int32(4) + rank) * Int64(rmax) + Int64(row)) * Int64(2 * K) + Int64(
            tidx * CPT
        )
        for p in cutlass.range_constexpr(4):
            buf_views[p].store(
                w0[0:CPT, cutlass.align(16)], own, CPT, alignment=16, is_volatile=True
            )
            buf_views[p].store(
                w1[0:CPT, cutlass.align(16)], own + Int64(K), CPT, alignment=16, is_volatile=True
            )
        if cutlass.const_expr(enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.debug):
            stamps[2] = _xm_gt_ns()
        sent = cutlass.Array(Int32, CPT, alignment=16)
        for i in cutlass.range_constexpr(CPT):
            sent[i] = Int32(_SENTINEL)
        keys = cutlass.Array(Int32, NK, space=cutlass.AddressSpace.rmem)
        gids = cutlass.Array(Int32, NK, space=cutlass.AddressSpace.rmem)
        for sidx in cutlass.range_constexpr(4):
            off = (Int64(slot * Int32(4) + Int32(sidx)) * Int64(rmax) + Int64(row)) * Int64(
                2 * K
            ) + Int64(tidx * CPT)
            a = mine_view.load(off, CPT, alignment=16, is_volatile=True)
            while not _xm_ready4(a):
                a = mine_view.load(off, CPT, alignment=16, is_volatile=True)
            b = mine_view.load(off + Int64(K), CPT, alignment=16, is_volatile=True)
            while not _xm_ready4(b):
                b = mine_view.load(off + Int64(K), CPT, alignment=16, is_volatile=True)
            mine_view.store(
                sent[0:CPT, cutlass.align(16)], off, CPT, alignment=16, is_volatile=True
            )
            mine_view.store(
                sent[0:CPT, cutlass.align(16)], off + Int64(K), CPT, alignment=16, is_volatile=True
            )
            for i in cutlass.range_constexpr(CPT):
                keys[sidx * CPT + i] = (a[i] << Int32(1)) | ((b[i] >> Int32(28)) & Int32(1))
                gids[sidx * CPT + i] = b[i] & Int32(0x0FFFFFFF)
        if cutlass.const_expr(self.debug):
            stamps[3] = _xm_gt_ns()
        cnt = Int32(0)
        for i in cutlass.range_constexpr(NK):
            if gids[i] != Int32(_INVALID):
                cnt = cnt + Int32(1)
        cnt = _xm_warp_sum(cnt)
        if lane == Int32(0):
            wcnt[warp] = cnt
        cute.arch.barrier()
        nvalid = Int32(0)
        for w in cutlass.range_constexpr(NW):
            nvalid = nvalid + wcnt[w]
        thr = Int32(0)
        take = Int32(0)
        n_gt = nvalid
        if nvalid > Int32(K):
            prefix = Int32(0)
            need = Int32(K)
            for p in cutlass.range_constexpr(4):
                shift: cutlass.Constexpr[int] = 24 - 8 * p
                pm_prev: cutlass.Constexpr[int] = 0 if p == 0 else _XM_PMASKS[p - 1]
                for i in cutlass.range_constexpr(NK):
                    k = keys[i]
                    if gids[i] != Int32(_INVALID):
                        if (k & Int32(pm_prev)) == prefix:
                            prims.inline_ptx_hl(
                                "red.shared::cta.add.u32 [{$r0}], {$r1};",
                                read_only_args=[
                                    hist.data_ptr() + ((k >> Int32(shift)) & Int32(255)),
                                    Int32(1),
                                ],
                            )
                cute.arch.barrier()
                if warp == Int32(0):
                    c8 = cutlass.Array(Int32, 8, space=cutlass.AddressSpace.rmem)
                    lsum = Int32(0)
                    for j in cutlass.range_constexpr(8):
                        c8[j] = hist[lane * Int32(8) + Int32(j)]
                        hist[lane * Int32(8) + Int32(j)] = Int32(0)
                        lsum = lsum + c8[j]
                    suf = _xm_warp_suffix(lsum, lane)
                    lsel = Int32(cute.arch.popc(cute.arch.vote_ballot_sync(suf >= need))) - Int32(1)
                    if lane == lsel:
                        run = suf - lsum
                        bsel = lane * Int32(8)
                        above = run
                        found = Int32(0)
                        for jj in cutlass.range_constexpr(8):
                            j = 7 - jj
                            if found == Int32(0):
                                if run + c8[j] >= need:
                                    bsel = lane * Int32(8) + Int32(j)
                                    above = run
                                    found = Int32(1)
                                else:
                                    run = run + c8[j]
                        sel[0] = bsel
                        sel[1] = above
                cute.arch.barrier()
                prefix = prefix | (sel[0] << Int32(shift))
                need = need - sel[1]
                if cutlass.const_expr(self.debug):
                    if tidx == Int32(0):
                        mDbg[row * Int32(32) + Int32(8 + 4 * p)] = sel[0]
                        mDbg[row * Int32(32) + Int32(9 + 4 * p)] = sel[1]
                        mDbg[row * Int32(32) + Int32(10 + 4 * p)] = need
            thr = prefix
            take = need
            n_gt = Int32(K) - need
        if cutlass.const_expr(self.debug):
            stamps[4] = _xm_gt_ns()
        skt = thr ^ Int32(_INT_MIN)
        g = Int32(0)
        e = Int32(0)
        for i in cutlass.range_constexpr(NK):
            if gids[i] != Int32(_INVALID):
                if (keys[i] ^ Int32(_INT_MIN)) > skt:
                    g = g + Int32(1)
                elif keys[i] == thr:
                    e = e + Int32(1)
        packed = g | (e << Int32(16))
        incl = _xm_warp_incl(packed, lane)
        if lane == Int32(31):
            wscan[warp] = incl
        cute.arch.barrier()
        wbase = Int32(0)
        for w in cutlass.range_constexpr(NW):
            if Int32(w) < warp:
                wbase = wbase + wscan[w]
        ex = wbase + incl - packed
        pg = ex & Int32(0xFFFF)
        pe = ex >> Int32(16)
        for i in cutlass.range_constexpr(NK):
            if gids[i] != Int32(_INVALID):
                if (keys[i] ^ Int32(_INT_MIN)) > skt:
                    mOut[row, pg] = gids[i]
                    pg = pg + Int32(1)
                elif keys[i] == thr:
                    if pe < take:
                        mOut[row, n_gt + pe] = gids[i]
                    pe = pe + Int32(1)
        nsel = n_gt + take
        for q in cutlass.range_constexpr(K // _XM_THREADS):
            pos = tidx + Int32(q * _XM_THREADS)
            if pos >= nsel:
                mOut[row, pos] = Int32(-1)
        if cutlass.const_expr(self.debug):
            stamps[5] = _xm_gt_ns()
            if tidx == Int32(0):
                mDbg[row * Int32(32) + Int32(0)] = nvalid
                mDbg[row * Int32(32) + Int32(1)] = thr
                mDbg[row * Int32(32) + Int32(2)] = take
                mDbg[row * Int32(32) + Int32(3)] = n_gt
                mDbg[row * Int32(32) + Int32(5)] = slot
                for q in cutlass.range_constexpr(5):
                    mDbg[row * Int32(32) + Int32(24 + q)] = Int32(stamps[q + 1] - stamps[0])
        # Last-arriving CTA advances the epoch (every thread of every CTA read it above).
        cute.arch.barrier()
        if tidx == Int32(0):
            counter_ptr = (state.iterator + Int64(0)).llvm_ptr
            entered = prims.atomicrmw(
                prims.AtomicOp.ADD,
                counter_ptr,
                Int32(1),
                mem_order=prims.MemOrder.ACQ_REL,
                syncscope=prims.MemScope.GPU,
            )
            if entered == grid_x - Int32(1):
                cute.arch.store(counter_ptr, Int32(0), sem="release", scope="gpu")
                cute.arch.store(
                    (state.iterator + Int64(1)).llvm_ptr,
                    epoch + Int32(1),
                    sem="release",
                    scope="gpu",
                )


@dsl_user_op
def _xm_gt_ns(*, loc=None, ip=None):
    return cutlass.Int64(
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


def _xm_fake(dtype, shape, align=16):
    order = tuple(range(len(shape) - 1, -1, -1))
    return cute.runtime.make_fake_compact_tensor(
        dtype, shape, stride_order=order, assumed_align=align
    )


def _xm_compile_args(enable_pdl: bool):
    numel = cute.sym_int32(divisibility=16)
    buffers = [_xm_fake(cutlass.Int32, (numel,)) for _ in range(4)]
    return (
        _xm_fake(cutlass.Int32, (cute.sym_int32(divisibility=_K),)),
        cute.runtime.make_fake_tensor(
            cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride=(cute.sym_int64(), 1)
        ),
        _xm_fake(cutlass.Int32, (cute.sym_int32(),), 4),
        cute.runtime.make_fake_tensor(
            cutlass.Int32, (cute.sym_int(), cute.sym_int()), stride=(cute.sym_int64(), 1)
        ),
        buffers,
        _xm_fake(cutlass.Int32, (numel,)),
        _xm_fake(cutlass.Int32, (4,), 4),
        _xm_fake(cutlass.Int32, (cute.sym_int32(),), 4),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(0),
        enable_pdl,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )


@functools.cache
def _compile_xm(
    enable_pdl: bool, early: bool = False, debug: bool = False, options: str = "--enable-tvm-ffi"
):
    return cute.compile(
        KVSplitMergeKernel(early, debug), *_xm_compile_args(enable_pdl), options=options
    )


class KVSplitExchange:
    """The group's candidate slots (symmetric memory), the device epoch, and the per-call launches."""

    def __init__(
        self, process_group, rank_in_group: int, world: int, max_rows: int, enable_pdl: bool
    ):
        import torch.distributed._symmetric_memory as symm_mem

        if world != 4:
            raise ValueError(f"the KV split exchange is built for 4 group ranks, got {world}")
        dev = torch.device("cuda", torch.cuda.current_device())
        self.rank = rank_in_group
        self.world = world
        self.max_rows = max_rows
        self.enable_pdl = enable_pdl
        self.row_words = _K * _WORDS
        self.buffer = symm_mem.empty(
            (_SLOTS, world, max_rows, self.row_words), dtype=torch.int32, device=dev
        )
        self.buffer.fill_(_SENTINEL)
        handle = symm_mem.rendezvous(self.buffer, group=process_group.group_name)
        self.peers = [
            handle.get_buffer(p, self.buffer.shape, self.buffer.dtype) for p in range(world)
        ]
        self.flat_peers = [p.view(-1) for p in self.peers]
        self.state = torch.zeros(4, dtype=torch.int32, device=dev)
        torch.cuda.synchronize()
        handle.barrier()
        self.launches = 0

    def merge(
        self,
        local: torch.Tensor,
        logits: torch.Tensor,
        row_lo: torch.Tensor,
        out: torch.Tensor,
        *,
        early: bool = False,
        debug: "torch.Tensor | None" = None,
    ) -> torch.Tensor:
        """``local`` [R, 2048] int32 (this rank's quarter top-k), ``logits`` [R, >= quarter] FP32 (row stride),
        ``row_lo`` [R] int32, ``out`` [R, 2048] int32 (row stride): the merged global top-k rows."""
        rows = int(local.shape[0])
        if rows == 0:
            return out
        if rows > self.max_rows:
            raise ValueError(f"{rows} rows exceed the KV split slots ({self.max_rows})")
        assert local.is_contiguous() and local.shape[1] == _K and out.shape[1] == _K
        assert logits.stride(1) == 1 and out.stride(1) == 1
        pdl = bool(self.enable_pdl)
        dbg = debug if debug is not None else self.state
        _compile_xm(pdl, early, debug is not None)(
            local.view(-1),
            logits.view(torch.int32),
            row_lo,
            out,
            self.flat_peers,
            self.flat_peers[self.rank],
            self.state,
            dbg.view(-1),
            rows,
            self.max_rows,
            self.rank,
        )
        self.launches += 1
        return out


def quarter_meta(lens, block_table, rank: int, world: int, vr: int):
    """This rank's per-step quarter metadata (``_kvs_meta_kernel``; no PDL: one launch per step):
    (logits context [B], per-row top-k lengths [B * vr], per-row quarter starts [B * vr], block table [B, maxb])."""
    batch = int(lens.shape[0])
    maxb = int(block_table.shape[1])
    dev = lens.device
    ctx = torch.empty(batch, dtype=torch.int32, device=dev)
    rowlen = torch.empty(batch * vr, dtype=torch.int32, device=dev)
    rowlo = torch.empty(batch * vr, dtype=torch.int32, device=dev)
    btq = torch.empty((batch, maxb), dtype=torch.int32, device=dev)
    if batch:
        _kvs_meta_kernel[(batch,)](
            lens,
            block_table,
            block_table.stride(0),
            ctx,
            rowlen,
            rowlo,
            btq,
            btq.stride(0),
            maxb,
            rank,
            VR=vr,
            LAST=world - 1,
            BLOCK=1024,
            num_warps=4,
        )
    return ctx, rowlen, rowlo, btq


def quarter_max_len(max_seq_len: int, world: int = 4) -> int:
    """An upper bound on every rank's quarter (and the logits context) for contexts up to ``max_seq_len``."""
    return -(-max_seq_len // world) + 128


def build_kv_split_exchange(
    process_group, rank_in_group: int, world: int, max_rows: int, enable_pdl: bool
):
    """Collective over ``process_group`` (the attention group's ranks, in group-rank order)."""
    return KVSplitExchange(process_group, rank_in_group, world, max_rows, enable_pdl)


__all__ = ["KVSplitExchange", "build_kv_split_exchange", "quarter_meta", "quarter_max_len"]
