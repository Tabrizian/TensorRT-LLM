# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""qchain (ledger Q-P2): the GLM-5.3 DP x TP4 decode query chain in one launch (CuTe DSL, SM100 family).

Today, after the MLA-A norm, the main stream runs q_b (cuBLAS), the w_uk head BMM (cuBLAS) and the MLA RoPE kernel
(q_pe RoPE + the q_nope FP8 pack + the KV row): three launches and two PDL hops before the sparse MLA. Here one kernel
does the query side; the KV row stays in the RoPE kernel's KV half, which runs on the aux stream off this chain.

* role A (``fuse_qb``): ``q[r, :] = bf16(qr[r, :] @ W_qb.T)`` (W_qb [4096, 2048]: 32 M tiles of 128), stream_gemm's
  swap-AB weight-streaming mainloop with ``C`` CTAs per cluster along K and its push reduction (partials summed in
  rank order in FP32, one BF16 rounding; with cuBLAS's split count and ceil partition that is cuBLAS's split-K GEMM
  bit for bit). Each CTA stores its owned rows of ``q`` and adds 1 to the tile's head counter (``red.release.gpu``);
  a head (2 tiles: 192 nope + 64 rope columns) is ready at ``2 C``.
* role B (always): the absorbed-query job (head h, 128-column tile t of w_uk's 512). Its w_uk weight (48 KB, 3 K
  chunks) streams into shared memory at entry; the job waits for head h only (``ld.acquire`` on its counter), loads
  ``q[:, h, :192]``, runs one 3-chunk MMA chain (no K split: cuBLAS's batched-GEMM order, bit for bit) and stores
  e4m3(bf16(.)) into ``quant_q[r, h, 128 t : 128 t + 128]`` (the RoPE kernel's unit-scale ``quantCopy``), and BF16 into
  ``fused_q`` when asked. The head's four jobs also share its q_pe RoPE (rows r % 4 == t) (``rope_fp8x8``: the RoPE
  kernel's
  arithmetic bit for bit) into ``quant_q[r, h, 512:]``.

Without ``fuse_qb`` (Q-P2a) there is no role A: q comes from the PDL predecessor (cuBLAS q_b), role B waits on
``griddepcontrol.wait``, and the grid is the 64 jobs.

With ``fuse_qb`` the grid is the role-A clusters ``(C, 32)``; CTA ``L = g C + c`` also runs role-B job ``L`` (L < 64)
after its own tile. Every consumer is a producer first, so no consumer holds an SM a producer needs; the grid must be
co-resident (``32 C`` CTAs, one per SM: ``C <= 4`` on GB300). Its PDL dependents are released only once every CTA has
issued its weights (so after the grid is resident). Counters reset in-kernel: each job adds 1 to its head's consumer
count once it no longer reads ``q``; the fourth resets both words (the next launch writes them only after its own
``griddepcontrol.wait``, i.e. after this grid completed).

Warps (192 threads): 0-3 epilogue / activation loads / RoPE, 4 MMA, 5 TMA.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.nvgpu import cpasync, tcgen05

from ....glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels import qrope_ptx as _qp
from ....glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.stream_gemm import ptx
from . import qptx

TILE_M = 128
KC = 64
CHUNK_BYTES = TILE_M * KC * 2
EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
NUM_THREADS = 192
L2_EVICT_FIRST = 0x12F0000000000000

HEADS = 16
QB_N = HEADS * 256  # q_b output features per rank (16 heads x (192 nope + 64 rope))
QB_K = 2048  # q_lora_rank
QB_TILES = QB_N // TILE_M  # 32
UK_N = 512  # kv_lora_rank
UK_K = 192  # qk_nope_head_dim
UK_KC = UK_K // KC  # 3
UK_TILES = UK_N // TILE_M  # 4 per head
JOBS = HEADS * UK_TILES  # 64
Q_STRIDE = 576  # quant_q / fused_q per-head stride (512 nope + 64 rope)
ROPE_OFF = 192
ROPE_TABLE_FLOAT2 = 64
EPI_BAR = 1  # named barrier among the 128 epilogue threads


class QChainKernel:
    """One compiled instance per (n_mma, mode, cluster, stages, split partition, BF16 out); see the module docstring."""

    def __init__(
        self,
        n_mma: int,
        fuse_qb: bool,
        cluster_k: int = 1,
        stages: int = 2,
        ceil_split: bool = False,
        bf16_out: bool = False,
        use_pdl: bool = True,
        l2_prefetch: bool = True,
    ):
        assert n_mma % 8 == 0 and 8 <= n_mma <= 64
        self.n_mma = n_mma
        self.fuse_qb = fuse_qb
        self.C = cluster_k if fuse_qb else 1
        # Every role-B job needs a CTA: 32 C >= 64; co-residency: 32 C <= SMs.
        assert not fuse_qb or 2 <= self.C <= 4
        self.ceil_split = ceil_split
        self.bf16_out = bf16_out
        self.use_pdl = use_pdl
        self.l2_prefetch = l2_prefetch
        self.nk = QB_K // KC  # 32
        self.kc_max = (self.nk + self.C - 1) // self.C
        self.a_stages = stages if fuse_qb else 1
        self.b_stages = self.kc_max if fuse_qb else 1
        self.own_max = (n_mma + self.C - 1) // self.C
        self.push = fuse_qb and self.C > 1
        self.mbox_floats = self.C * self.own_max * TILE_M if self.push else 4
        self.tmem_cols = 32
        while self.tmem_cols < 2 * n_mma:
            self.tmem_cols *= 2

    @staticmethod
    def smem_estimate(n_mma: int, fuse_qb: bool, cluster_k: int, stages: int) -> int:
        kc_max = (QB_K // KC + cluster_k - 1) // cluster_k
        a = ((stages if fuse_qb else 1) + UK_KC) * CHUNK_BYTES
        b = ((kc_max if fuse_qb else 1) + UK_KC) * n_mma * KC * 2
        mbox = (
            cluster_k * ((n_mma + cluster_k - 1) // cluster_k) * TILE_M * 4
            if fuse_qb and cluster_k > 1
            else 16
        )
        return a + b + mbox + 5 * 1024

    def _setup(self):
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (TILE_M, self.n_mma),
        )
        self.mma_tiler = (TILE_M, self.n_mma, KC)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (self.tiled_mma.thr_id.shape,)
        )
        self.a_layout = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, self.a_stages
        )
        self.a2_layout = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, BFloat16, UK_KC
        )
        self.b_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.b_stages
        )
        self.b2_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, UK_KC
        )

    @cute.jit
    def run(
        self,
        wqb_ptr: cute.Pointer,
        wuk_ptr: cute.Pointer,
        qr_addr: Int64,
        q_addr: Int64,
        qq_addr: Int64,
        fq_addr: Int64,
        cs_addr: Int64,
        kvl_addr: Int64,
        cnt_addr: Int64,
        rows: Int32,
        ldqr: Int32,
        rps: Int32,
        stream,
    ):
        self._setup()
        mWqb = cute.make_tensor(wqb_ptr, cute.make_ordered_layout((QB_N, QB_K), order=(1, 0)))
        mWuk = cute.make_tensor(
            wuk_ptr, cute.make_ordered_layout((HEADS * UK_N, UK_K), order=(1, 0))
        )
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_layout, (None, None, None, 0))
        a2_smem = cute.slice_(self.a2_layout, (None, None, None, 0))
        tma_atom_w, tma_w = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mWqb, a_smem, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_atom_u, tma_u = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mWuk, a2_smem, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            accf: cute.struct.MemRange[cutlass.Int64, 2]
            bfull: cute.struct.MemRange[cutlass.Int64, 2]
            ufull: cute.struct.MemRange[cutlass.Int64, 1]
            mbox_bar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding: cutlass.Int32
            mbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.mbox_floats], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.a_layout.outer)], 1024
            ]
            sA2: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.a2_layout.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.b_layout.outer)], 1024
            ]
            sB2: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.b2_layout.outer)], 1024
            ]

        self.shared_storage = SharedStorage
        if cutlass.const_expr(self.fuse_qb):
            grid = [self.C, QB_TILES, 1]
            cluster = [self.C, 1, 1]
        else:
            grid = [1, JOBS, 1]
            cluster = [1, 1, 1]
        self.kernel(
            self.tiled_mma,
            tma_atom_w,
            tma_w,
            tma_atom_u,
            tma_u,
            self.a_layout,
            self.a2_layout,
            self.b_layout,
            self.b2_layout,
            wqb_ptr.toint(),
            qr_addr,
            q_addr,
            qq_addr,
            fq_addr,
            cs_addr,
            kvl_addr,
            cnt_addr,
            rows,
            ldqr,
            rps,
        ).launch(
            grid=grid,
            block=[NUM_THREADS, 1, 1],
            cluster=cluster,
            smem=self.shared_storage.size_in_bytes(),
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    # ------------------------------------------------------------------------------------------------------------
    @cute.jit
    def _load_b(
        self, sb: Int32, x_addr: Int64, ldx: Int32, rows: Int32, kc0: Int32, nkc: Int32, tidx: Int32
    ):
        """Activation chunks ``[kc0, kc0 + nkc)`` of ``rows`` rows into the B stages at ``sb`` with ``cp.async.cg``
        (K-major, 128-byte swizzle; rows >= R zero-filled), all in flight, then waited for."""
        n_mma = self.n_mma
        pieces = nkc * Int32(n_mma * 8)
        p = tidx
        while p < pieces:
            j = p // Int32(n_mma * 8)
            rem = p - j * Int32(n_mma * 8)
            r = rem // Int32(8)
            c = rem - r * Int32(8)
            src_bytes = Int32(16)
            rr = r
            if r >= rows:
                src_bytes = Int32(0)
                rr = Int32(0)
            src = x_addr + Int64(rr * ldx + (kc0 + j) * Int32(KC) + c * Int32(8)) * Int64(2)
            r8 = r % Int32(8)
            dst = (
                sb
                + j * Int32(n_mma * KC * 2)
                + (r // Int32(8)) * Int32(1024)
                + r8 * Int32(128)
                + (c ^ r8) * Int32(16)
            )
            ptx.cp_async_cg_16(dst, src, src_bytes)
            p = p + Int32(EPI_WARPS * 32)
        ptx.cp_async_wait_all()

    @cute.jit
    def _rope_head(self, q_addr: Int64, qq_addr: Int64, cs_addr: Int64, kvl_addr: Int64, rows: Int32, rps: Int32,
                   head: Int32, part: Int32, tidx: Int32):  # fmt: skip
        """q_pe RoPE of one head into ``quant_q[r, head, 512:]`` for the rows ``r % UK_TILES == part`` (the head's four
        jobs share its rows; 8 lanes per row)."""
        mine = (rows - part + Int32(UK_TILES - 1)) // Int32(UK_TILES)
        items = mine * Int32(8)
        p = tidx
        while p < items:
            i = p // Int32(8)
            vec = p - i * Int32(8)
            r = part + i * Int32(UK_TILES)
            seq = r // rps
            pos = qptx.ld_global_s32(kvl_addr + Int64(seq) * Int64(4)) - rps + (r - seq * rps)
            csa = cs_addr + (Int64(pos) * Int64(ROPE_TABLE_FLOAT2) + Int64(vec * Int32(4))) * Int64(
                8
            )
            cs = _qp.ld_global_v4_f32(csa) + _qp.ld_global_v4_f32(csa + Int64(16))
            qa = q_addr + (
                Int64(r) * Int64(QB_N) + Int64(head * Int32(256) + Int32(ROPE_OFF) + vec * Int32(8))
            ) * Int64(2)
            w = qptx.ld_global_cg_v4_u32(qa)
            out = _qp.rope_fp8x8(w[0], w[1], w[2], w[3], cs)
            _qp.st_global_v2_u32(
                qq_addr
                + Int64(r) * Int64(HEADS * Q_STRIDE)
                + Int64(head * Int32(Q_STRIDE) + Int32(UK_N) + vec * Int32(8)),
                out[0],
                out[1],
            )
            p = p + Int32(EPI_WARPS * 32)

    def _copy(self, atom, tg, ts, tile, kchunk, stage, bar):
        cute.copy(
            atom,
            tg[(None, tile, kchunk)],
            ts[(None, stage)],
            tma_bar_ptr=bar,
            cache_policy=Int64(L2_EVICT_FIRST),
        )

    # ------------------------------------------------------------------------------------------------------------
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_w: cute.CopyAtom,
        mW: cute.Tensor,
        tma_atom_u: cute.CopyAtom,
        mU: cute.Tensor,
        a_layout: cute.ComposedLayout,
        a2_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        b2_layout: cute.ComposedLayout,
        w_addr: Int64,
        qr_addr: Int64,
        q_addr: Int64,
        qq_addr: Int64,
        fq_addr: Int64,
        cs_addr: Int64,
        kvl_addr: Int64,
        cnt_addr: Int64,
        rows: Int32,
        ldqr: Int32,
        rps: Int32,
    ):
        C = self.C
        S = self.a_stages
        n_mma = self.n_mma
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        crank, gidx, _ = cute.arch.block_idx()
        crank = Int32(crank)
        gidx = Int32(gidx)

        job = gidx
        if cutlass.const_expr(self.fuse_qb):
            job = gidx * Int32(C) + crank
        has_job = job < Int32(JOBS)
        jh = job // Int32(UK_TILES)
        jt = job - jh * Int32(UK_TILES)

        if cutlass.const_expr(self.ceil_split):
            kc0 = cutlass.min(crank * Int32(self.kc_max), Int32(self.nk))
            kc1 = cutlass.min(kc0 + Int32(self.kc_max), Int32(self.nk))
        else:
            kc0 = (crank * Int32(self.nk)) // Int32(C)
            kc1 = ((crank + Int32(1)) * Int32(self.nk)) // Int32(C)
        nkc = kc1 - kc0

        if warp == TMA_WARP:
            if cutlass.const_expr(self.fuse_qb):
                cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_u)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full = storage.full.data_ptr()
        empty = storage.empty.data_ptr()
        accf = storage.accf.data_ptr()
        bfull = storage.bfull.data_ptr()
        ufull = storage.ufull.data_ptr()
        mbox_bar = storage.mbox_bar.data_ptr()

        if warp == MMA_WARP:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + s, 1)
                    cute.arch.mbarrier_init(empty + s, 1)
                cute.arch.mbarrier_init(accf, 1)
                cute.arch.mbarrier_init(accf + 1, 1)
                cute.arch.mbarrier_init(bfull, EPI_WARPS * 32)
                cute.arch.mbarrier_init(bfull + 1, EPI_WARPS * 32)
                cute.arch.mbarrier_init(ufull, 1)
                if cutlass.const_expr(self.push):
                    cute.arch.mbarrier_init(mbox_bar, 1)
                    own = cutlass.max((rows - crank + Int32(C - 1)) // Int32(C), Int32(0))
                    cute.arch.mbarrier_arrive_and_expect_tx(mbox_bar, own * Int32(C * TILE_M * 4))
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.push):
            # Peers push into this CTA's mailbox only after its barrier is initialized.
            ptx.cluster_arrive_relaxed()
        if warp == 0:
            cute.arch.alloc_tmem(self.tmem_cols, storage.tmem_holding)
            cute.arch.relinquish_tmem_alloc_permit()
        cute.arch.sync_threads()

        sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
        sA2 = storage.sA2.get_tensor(a2_layout.outer, swizzle=a2_layout.inner)
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        sB2 = storage.sB2.get_tensor(b2_layout.outer, swizzle=b2_layout.inner)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
        tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tAcc = cute.make_tensor(tmem_ptr, tAcc_fake.layout)

        # ---------------- TMA warp: immutable weights only (no dependency wait) ------------------------------------
        if warp == TMA_WARP:
            thr_mma = tiled_mma.get_slice(0)
            gU = cute.local_tile(mU, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
            tUs, tUg = cpasync.tma_partition(
                tma_atom_u, 0, cute.make_layout(1), cute.group_modes(sA2, 0, 3),
                cute.group_modes(thr_mma.partition_A(gU), 0, 3),
            )  # fmt: skip
            if cutlass.const_expr(self.fuse_qb):
                gW = cute.local_tile(mW, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None))
                tWs, tWg = cpasync.tma_partition(
                    tma_atom_w, 0, cute.make_layout(1), cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr_mma.partition_A(gW), 0, 3),
                )  # fmt: skip
                n_pre = cutlass.min(Int32(S), nkc)
                wi = Int32(0)
                while wi < n_pre:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + wi, CHUNK_BYTES)
                    self._copy(tma_atom_w, tWg, tWs, gidx, kc0 + wi, wi, full + wi)
                    wi = wi + 1
                if has_job:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(ufull, UK_KC * CHUNK_BYTES)
                    for j in cutlass.range_constexpr(UK_KC):
                        self._copy(tma_atom_u, tUg, tUs, job, Int32(j), Int32(j), ufull)
                if cutlass.const_expr(self.l2_prefetch):
                    # The chunks the ring cannot hold yet go to L2 now; their ring loads later hit L2.
                    if n_pre < nkc:
                        nbytes = (nkc - n_pre) * Int32(KC * 2)
                        r = cute.arch.lane_idx()
                        while r < Int32(TILE_M):
                            ptx.prefetch_l2_bulk(
                                w_addr
                                + (
                                    Int64(gidx * Int32(TILE_M) + r) * Int64(QB_K)
                                    + Int64((kc0 + n_pre) * Int32(KC))
                                )
                                * Int64(2),
                                nbytes,
                            )
                            r = r + Int32(32)
                while wi < nkc:
                    ws = wi % Int32(S)
                    cute.arch.mbarrier_wait(empty + ws, ((wi // Int32(S)) - Int32(1)) & Int32(1))
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + ws, CHUNK_BYTES)
                    self._copy(tma_atom_w, tWg, tWs, gidx, kc0 + wi, ws, full + ws)
                    wi = wi + 1
            else:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(ufull, UK_KC * CHUNK_BYTES)
                for j in cutlass.range_constexpr(UK_KC):
                    self._copy(tma_atom_u, tUg, tUs, job, Int32(j), Int32(j), ufull)
            # The sparse MLA waits for this whole grid in its prologue; every CTA of it is resident by now.
            cute.arch.griddepcontrol_launch_dependents()

        # ---------------- MMA warp ---------------------------------------------------------------------------------
        if warp == MMA_WARP:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrA2 = tiled_mma.make_fragment_A(sA2)
            tCrB = tiled_mma.make_fragment_B(sB)
            tCrB2 = tiled_mma.make_fragment_B(sB2)
            num_kphases = cute.size(tCrA2, mode=[2])
            if cutlass.const_expr(self.fuse_qb):
                acc = tAcc[(None, None, None, 0)]
                cute.arch.mbarrier_wait(bfull, 0)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                mi = Int32(0)
                while mi < nkc:
                    ms = mi % Int32(S)
                    cute.arch.mbarrier_wait(full + ms, (mi // Int32(S)) & Int32(1))
                    for kp in cutlass.range_constexpr(num_kphases):
                        cute.gemm(
                            tiled_mma,
                            acc,
                            tCrA[(None, None, kp, ms)],
                            tCrB[(None, None, kp, mi)],
                            acc,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + ms)
                    mi = mi + 1
                with cute.arch.elect_one():
                    tcgen05.commit(accf)
            if has_job:
                acc2 = tAcc[(None, None, None, 1)]
                cute.arch.mbarrier_wait(ufull, 0)
                cute.arch.mbarrier_wait(bfull + 1, 0)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for j in cutlass.range_constexpr(UK_KC):
                    for kp in cutlass.range_constexpr(num_kphases):
                        cute.gemm(
                            tiled_mma,
                            acc2,
                            tCrA2[(None, None, kp, j)],
                            tCrB2[(None, None, kp, j)],
                            acc2,
                        )
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(accf + 1)

        # ---------------- epilogue warps: role A (q_b) ------------------------------------------------------------
        lane_off = (warp * Int32(32)) << 16
        if warp < EPI_WARPS:
            if cutlass.const_expr(self.use_pdl):
                # Activation reads and every global write follow the predecessor's completion.
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.fuse_qb):
                self._load_b(
                    Int32(storage.sB.data_ptr().toint()), qr_addr, ldqr, rows, kc0, nkc, tidx
                )
                ptx.fence_proxy_async_shared()
                cute.arch.mbarrier_arrive(bfull)
                cute.arch.mbarrier_wait(accf, 0)
                ptx.tcgen05_fence_after()
                vals = ptx.tmem_ld_32x32b(
                    Int32(tAcc[(None, None, None, 0)].iterator.toint()) + lane_off, n_mma
                )
                n_out = gidx * Int32(TILE_M) + tidx
                if cutlass.const_expr(not self.push):
                    for r in cutlass.range_constexpr(n_mma):
                        if Int32(r) < rows:
                            ptx.st_global_u16(
                                q_addr + Int64(Int32(r) * Int32(QB_N) + n_out) * Int64(2),
                                ptx.bf16_bits(vals[r]),
                            )
                else:
                    ptx.cluster_wait()
                    mb = Int32(storage.mbox.data_ptr().toint())
                    # Row r goes to CTA r % C, slot [crank][r // C][lane].
                    for r in cutlass.range_constexpr(n_mma):
                        if Int32(r) < rows:
                            slot = (crank * Int32(self.own_max) + Int32(r // C)) * Int32(
                                TILE_M
                            ) + tidx
                            ptx.st_async_cluster_f32(
                                ptx.mapa_u32(mb + slot * Int32(4), Int32(r % C)),
                                vals[r],
                                ptx.mapa_u32(Int32(mbox_bar.toint()), Int32(r % C)),
                            )
                    # Owner: rows r % C == crank, summed over the senders in rank order (from rank 0's partial), one
                    # BF16 rounding.
                    cute.arch.mbarrier_wait(mbox_bar, 0)
                    i = Int32(0)
                    r = crank
                    while r < rows:
                        acc = ptx.lds_f32(mb + (i * Int32(TILE_M) + tidx) * Int32(4))
                        for c in cutlass.range_constexpr(1, C):
                            slot = (Int32(c * self.own_max) + i) * Int32(TILE_M) + tidx
                            acc = ptx.add_rn_f32(acc, ptx.lds_f32(mb + slot * Int32(4)))
                        ptx.st_global_u16(
                            q_addr + Int64(r * Int32(QB_N) + n_out) * Int64(2), ptx.bf16_bits(acc)
                        )
                        i = i + Int32(1)
                        r = r + Int32(C)
                ptx.tcgen05_fence_before()
                # Publish this CTA's rows of the tile's head: every writer fences, then one release add.
                qptx.fence_acq_rel_gpu()
                qptx.named_barrier_sync(EPI_BAR, EPI_WARPS * 32)
                if tidx == 0:
                    qptx.red_release_gpu_add(
                        cnt_addr + Int64(gidx // Int32(2)) * Int64(4), Int32(1)
                    )

        if cutlass.const_expr(self.push):
            if warp >= EPI_WARPS:
                ptx.cluster_wait()

        # ---------------- epilogue warps: role B (w_uk + FP8 pack + q RoPE) ----------------------------------------
        if warp < EPI_WARPS:
            if has_job:
                if cutlass.const_expr(self.fuse_qb):
                    if tidx == 0:
                        seen = qptx.ld_acquire_gpu_u32(cnt_addr + Int64(jh) * Int64(4))
                        while seen < Int32(2 * C):
                            qptx.nanosleep(20)
                            seen = qptx.ld_acquire_gpu_u32(cnt_addr + Int64(jh) * Int64(4))
                    qptx.named_barrier_sync(EPI_BAR, EPI_WARPS * 32)
                self._load_b(
                    Int32(storage.sB2.data_ptr().toint()), q_addr + Int64(jh * Int32(256)) * Int64(2), Int32(QB_N),
                    rows, Int32(0), Int32(UK_KC), tidx,
                )  # fmt: skip
                ptx.fence_proxy_async_shared()
                cute.arch.mbarrier_arrive(bfull + 1)
                self._rope_head(q_addr, qq_addr, cs_addr, kvl_addr, rows, rps, jh, jt, tidx)
                if cutlass.const_expr(self.fuse_qb):
                    # This job no longer reads q: the fourth job of the head resets both of its counters.
                    qptx.named_barrier_sync(EPI_BAR, EPI_WARPS * 32)
                    if tidx == 0:
                        old = qptx.atom_acq_rel_gpu_add(
                            cnt_addr + Int64(HEADS + jh) * Int64(4), Int32(1)
                        )
                        if old == Int32(UK_TILES - 1):
                            qptx.st_relaxed_gpu_u32(cnt_addr + Int64(jh) * Int64(4), Int32(0))
                            qptx.st_relaxed_gpu_u32(
                                cnt_addr + Int64(HEADS + jh) * Int64(4), Int32(0)
                            )
                cute.arch.mbarrier_wait(accf + 1, 0)
                ptx.tcgen05_fence_after()
                vals2 = ptx.tmem_ld_32x32b(
                    Int32(tAcc[(None, None, None, 1)].iterator.toint()) + lane_off, n_mma
                )
                col = jh * Int32(Q_STRIDE) + jt * Int32(TILE_M) + tidx
                for r in cutlass.range_constexpr(n_mma):
                    if Int32(r) < rows:
                        off = Int64(Int32(r) * Int32(HEADS * Q_STRIDE) + col)
                        ptx.st_global_e4m3_of_bf16(qq_addr + off, vals2[r])
                        if cutlass.const_expr(self.bf16_out):
                            ptx.st_global_u16(fq_addr + off * Int64(2), ptx.bf16_bits(vals2[r]))
                ptx.tcgen05_fence_before()

        cute.arch.sync_threads()
        if warp == 0:
            ptx.tcgen05_fence_after()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
