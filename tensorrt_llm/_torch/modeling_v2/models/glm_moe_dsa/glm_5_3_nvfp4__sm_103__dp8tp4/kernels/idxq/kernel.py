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
"""idxq (ledger F3, vprof/IDXPROJ.md): the GLM-5.3 DSA indexer's wq_b GEMM with the indexer query quantization in
its epilogue, in one launch (CuTe DSL, SM100 family).

Today the indexer branch after the MLA-A norm is two launches and a PDL hop: wq_b (cuBLAS, ``iq = qr @ W.T``,
W [4096, 2048] = 16.78 MB) and IndexerQKQuant (RoPE + per-head FP8 quantization of the 32 query heads, the head-weight
scaling, and the key + its K-cache write). Here one kernel does wq_b and the query part; the key part stays a separate
launch (``indexer_qk_quant(..., key_only=True)``) on the stream that runs wk | weights_proj, off this chain.

* GEMM: the swap-AB weight-streaming mainloop of stream_gemm / Q-P2's role A (``kernels/qchain``): one 128-row weight
  tile per indexer head (32 tiles), ``C`` CTAs per cluster along K, the weight ring issued before the PDL wait (the
  weight is immutable), the activation rows after it, one FP32 MMA chain per CTA; with ``C > 1`` the partials are pushed
  over DSMEM to row ``r``'s owner (CTA ``r % C``) and summed there in rank order with one rounding. ``C = 1`` keeps the
  unsplit K chain cuBLAS uses at these rows (bit for bit cuBLAS's ``iq``); ``C > 1`` does not (summation order).
* Epilogue (owner, one thread per column of the head, per owned row): IndexerQKQuant's query arithmetic op for op --
  ``x = bf16(acc)``; on the 64 rotary columns FlashInfer's interleaved RoPE ``y0 = bf16(fma(x0, c, (-x1) s))``,
  ``y1 = bf16(fma(x1, c, x0 s))`` (pair partner by a lane shuffle); ``amax = max(max |y|, 1e-12)`` over the head's 128
  columns (warp butterflies + 4 partials through shared memory; max is exact in any order); ``scale = amax *
  fp32(1/448)``, UE8M0-rounded; ``e4m3_satfinite_rn(y * rcp.approx.ftz(scale))``; ``q_scale = scale``; head weight
  ``(fp32(w) * scale) * factor``. So its outputs equal IndexerQKQuant run on this kernel's own BF16 ``iq`` bit for bit.

Warps (192 threads): 0-3 epilogue / activation loads, 4 MMA, 5 TMA. Grid (C, 32 heads), clusters of C along K; every
CTA of the grid holds one SM (one wave: 32 C <= 152).
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op
from flashinfer.norm.utils import rcp_approx_ftz

from ....glm_5_3_nvfp4__sm_103__dp8tp4_base.indexer_qk_quant import (
    _INV_FP8_E4M3_MAX,
    _MIN_AMAX,
    _bf16_round,
    _fabs,
    _fma_rn,
    _fmax,
    _mul_rn,
    _ue8m0,
)
from ....glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.stream_gemm import ptx
from ..qchain import qptx

TILE_M = 128
KC = 64
CHUNK_BYTES = TILE_M * KC * 2
EPI_WARPS = 4
MMA_WARP = 4
TMA_WARP = 5
NUM_THREADS = 192
L2_EVICT_FIRST = 0x12F0000000000000
HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
N_OUT = HEADS * HEAD_DIM  # 4096
K_IN = 2048  # q_lora_rank
AMAX_BAR = 1  # named barrier among the 128 epilogue threads
PUSH_BAR = 2  # v2 push: the staged partials are complete before the bulk copies read them


def _asm(res, operands, text, constraints, *, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        operands,
        text,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_e4m3(addr: Int64, x: Float32, *, loc=None, ip=None):
    """``e4m3_satfinite_rn(x)`` (one byte) at ``addr``."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(x).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 q;\n\t.reg .f32 z;\n\tmov.f32 z, 0f00000000;\n\tcvt.rn.satfinite.e4m3x2.f32 q, z, $1;\n\t"
        "st.global.u8 [$0], q;\n\t}",
        "l,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_e4m3x4(
    addr: Int64, q0: Float32, q1: Float32, q2: Float32, q3: Float32, *, loc=None, ip=None
):
    """``e4m3_satfinite_rn`` of four values as four consecutive bytes at ``addr`` (4-byte aligned)."""
    _asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(q0).ir_value(loc=loc, ip=ip),
            Float32(q1).ir_value(loc=loc, ip=ip),
            Float32(q2).ir_value(loc=loc, ip=ip),
            Float32(q3).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b16 lo, hi;\n\t.reg .b32 w;\n\tcvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\tmov.b32 w, {lo, hi};\n\tst.global.b32 [$0], w;\n\t}",
        "l,f,f,f,f",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(saddr: Int32, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int32(saddr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        loc=loc,
        ip=ip,
    )
    return [Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _ld_global_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .b16 h;\n\tld.global.b16 h, [$1];\n\tcvt.f32.bf16 $0, h;\n\t}",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.f32 $0, [$1];",
            "=f,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_s64(addr: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        _asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.b64 $0, [$1];",
            "=l,l",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.commit_group;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _cp_async_wait_group(n: int, *, loc=None, ip=None):
    """Wait until at most ``n`` of this thread's newest cp.async groups are pending."""
    _asm(None, [], f"cp.async.wait_group {n};", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _bulk_push(
    dst: Int32, mbar: Int32, src: Int32, rank: Int32, nbytes: Int32, *, loc=None, ip=None
):
    """cp.async.bulk of ``nbytes`` from this CTA's shared memory ``src`` to ``dst`` in cluster CTA ``rank``, completing
    transaction bytes on that CTA's mbarrier ``mbar`` (``dst`` / ``mbar`` are this CTA's offsets, mapped)."""
    _asm(
        None,
        [Int32(x).ir_value(loc=loc, ip=ip) for x in (dst, mbar, src, rank, nbytes)],
        "{\n\t.reg .b32 rd, rb;\n\tmapa.shared::cluster.u32 rd, $0, $3;\n\tmapa.shared::cluster.u32 rb, $1, $3;\n\t"
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [rd], [$2], $4, [rb];\n\t}",
        "r,r,r,r,r,~{memory}",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.commit_group;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _bulk_wait_read(*, loc=None, ip=None):
    """Wait until this thread's committed bulk copies have read their shared-memory sources."""
    _asm(None, [], "cp.async.bulk.wait_group.read 0;", "~{memory}", loc=loc, ip=ip)


@dsl_user_op
def _stamp_clock(addr: Int64, *, loc=None, ip=None):
    """(lab phase stamps) this SM's ``%clock64`` at ``addr``."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b64 t;\n\tmov.u64 t, %clock64;\n\tst.global.b64 [$0], t;\n\t}",
        "l",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _stamp_global(addr: Int64, *, loc=None, ip=None):
    """(lab phase stamps) ``%globaltimer`` (ns) at ``addr``."""
    _asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b64 t;\n\tmov.u64 t, %globaltimer;\n\tst.global.b64 [$0], t;\n\t}",
        "l",
        loc=loc,
        ip=ip,
    )


#: Lab phase stamps (``stamps=True``; off in every served build): int64 slots per CTA (CTA ``head * C + crank``) in the
#: buffer passed as ``qb_addr``; slots 0-14 %clock64 at the points below, 16 / 17 / 18 %globaltimer at entry / after the
#: PDL wait / at the end. 0 entry; 1 TMA warp: weight ring issued; 2 epilogue warp 0: pre-wait loads issued; 3 after the
#: PDL wait; 4 its activation pieces landed; 5 MMA warp: every activation piece landed (bfull); 6 MMA warp: last weight
#: chunk landed; 7 MMA warp: last MMA + commit issued; 8 epilogue warp 0: MMA chain complete (accf); 9 TMEM load done;
#: 10 pushes issued; 11 mailbox complete; 12 reduce + transpose + barrier done; 13 quantization done; 14 end.
STAMP_SLOTS = 24


class IdxQKernel:
    """One compiled instance per (n_mma, cluster, stages, UE8M0, BF16 out, position width, PDL); module docstring."""

    def __init__(
        self,
        n_mma: int,
        cluster_k: int = 4,
        stages: int = 8,
        ue8m0: bool = True,
        bf16_out: bool = False,
        pos64: bool = False,
        use_pdl: bool = True,
        l2_prefetch: bool = True,
        ceil_split: bool = False,
        stamps: bool = False,
        v2: bool = False,
    ):
        assert n_mma % 8 == 0 and 8 <= n_mma <= 64
        assert not (stamps and bf16_out), "lab phase stamps use the BF16-output pointer"
        assert cluster_k in (1, 2, 4)
        self.n_mma = n_mma
        self.C = cluster_k
        self.ue8m0 = ue8m0
        self.bf16_out = bf16_out
        self.pos64 = pos64
        self.use_pdl = use_pdl
        self.l2_prefetch = l2_prefetch
        self.ceil_split = ceil_split
        self.stamps = stamps
        self.nk = K_IN // KC  # 32
        self.kc_max = (self.nk + self.C - 1) // self.C
        self.a_stages = stages
        self.b_stages = self.kc_max
        self.own_max = (n_mma + self.C - 1) // self.C
        self.push = self.C > 1
        self.mbox_floats = self.C * self.own_max * TILE_M if self.push else 4
        self.tmem_cols = 32
        while self.tmem_cols < n_mma:
            self.tmem_cols *= 2
        # v2 (vprof/IDXPROJ.md, n_mma check): the same arithmetic, less serial code after the PDL wait.
        #  - loader: a fixed per-thread row / column map (no division, compile-time offsets), padding rows skipped
        #    (their accumulator columns are never read), one cp.async group + mbarrier per group of chunks, so the MMA
        #    starts on the first group;
        #  - push: partials staged by owner in the A ring (every MMA has read it by accf), one bulk DSMEM copy per
        #    owner;
        #  - quantization: a warp's rows interleaved (independent butterflies).
        self.v2 = v2
        self.n_bgroups = min(self.kc_max, 8) if v2 else 1
        self.cpg = self.kc_max // self.n_bgroups
        assert self.kc_max % self.n_bgroups == 0
        if v2 and self.push:
            assert stages * CHUNK_BYTES >= self.C * self.own_max * TILE_M * 4, (
                "v2 push stages in the A ring"
            )

    @staticmethod
    def smem_estimate(n_mma: int, cluster_k: int, stages: int) -> int:
        kc_max = (K_IN // KC + cluster_k - 1) // cluster_k
        own_max = (n_mma + cluster_k - 1) // cluster_k
        a = stages * CHUNK_BYTES
        b = kc_max * n_mma * KC * 2
        mbox = cluster_k * own_max * TILE_M * 4 if cluster_k > 1 else 16
        return a + b + mbox + own_max * TILE_M * 4 + 5 * 1024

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
        self.b_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, BFloat16, self.b_stages
        )

    @cute.jit
    def run(
        self,
        w_ptr: cute.Pointer,
        qr_addr: Int64,
        wts_addr: Int64,
        pos_addr: Int64,
        cs_addr: Int64,
        qf_addr: Int64,
        qs_addr: Int64,
        wo_addr: Int64,
        qb_addr: Int64,
        weight_factor: Float32,
        rows: Int32,
        ldqr: Int32,
        ldw: Int32,
        stream,
    ):
        self._setup()
        mW = cute.make_tensor(w_ptr, cute.make_ordered_layout((N_OUT, K_IN), order=(1, 0)))
        a_op = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), self.tiled_mma.thr_id)
        a_smem = cute.slice_(self.a_layout, (None, None, None, 0))
        tma_atom_w, tma_w = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mW, a_smem, self.mma_tiler, self.tiled_mma, self.cluster_layout_vmnk.shape
        )

        @cute.struct
        class SharedStorage:
            full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            accf: cute.struct.MemRange[cutlass.Int64, 1]
            bfull: cute.struct.MemRange[cutlass.Int64, self.n_bgroups]
            mbox_bar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holding: cutlass.Int32
            tp: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.own_max * TILE_M], 16]
            mbox: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.mbox_floats], 16]
            sA: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.a_layout.outer)], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[BFloat16, cute.cosize(self.b_layout.outer)], 1024
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            self.tiled_mma,
            tma_atom_w,
            tma_w,
            self.a_layout,
            self.b_layout,
            w_ptr.toint(),
            qr_addr,
            wts_addr,
            pos_addr,
            cs_addr,
            qf_addr,
            qs_addr,
            wo_addr,
            qb_addr,
            weight_factor,
            rows,
            ldqr,
            ldw,
        ).launch(
            grid=[self.C, HEADS, 1],
            block=[NUM_THREADS, 1, 1],
            cluster=[self.C, 1, 1],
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
        (K-major, 128-byte swizzle; rows >= R zero-filled), all in flight, then waited for (Q-P2's loader)."""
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
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        w_addr: Int64,
        qr_addr: Int64,
        wts_addr: Int64,
        pos_addr: Int64,
        cs_addr: Int64,
        qf_addr: Int64,
        qs_addr: Int64,
        wo_addr: Int64,
        qb_addr: Int64,
        weight_factor: Float32,
        rows: Int32,
        ldqr: Int32,
        ldw: Int32,
    ):
        C = self.C
        S = self.a_stages
        n_mma = self.n_mma
        own_max = self.own_max
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        crank, head, _ = cute.arch.block_idx()
        crank = Int32(crank)
        head = Int32(head)
        sbase = qb_addr
        if cutlass.const_expr(self.stamps):
            sbase = qb_addr + Int64((head * Int32(C) + crank) * Int32(STAMP_SLOTS)) * Int64(8)
            if tidx == Int32(0):
                _stamp_clock(sbase)
                _stamp_global(sbase + Int64(16 * 8))

        if cutlass.const_expr(self.ceil_split):
            kc0 = cutlass.min(crank * Int32(self.kc_max), Int32(self.nk))
            kc1 = cutlass.min(kc0 + Int32(self.kc_max), Int32(self.nk))
        else:
            kc0 = (crank * Int32(self.nk)) // Int32(C)
            kc1 = ((crank + Int32(1)) * Int32(self.nk)) // Int32(C)
        nkc = kc1 - kc0

        if warp == TMA_WARP:
            cpasync.prefetch_descriptor(tma_atom_w)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        full = storage.full.data_ptr()
        empty = storage.empty.data_ptr()
        accf = storage.accf.data_ptr()
        bfull = storage.bfull.data_ptr()
        mbox_bar = storage.mbox_bar.data_ptr()

        if warp == MMA_WARP:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + s, 1)
                    cute.arch.mbarrier_init(empty + s, 1)
                cute.arch.mbarrier_init(accf, 1)
                for g in cutlass.range_constexpr(self.n_bgroups):
                    cute.arch.mbarrier_init(bfull + g, EPI_WARPS * 32)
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
        sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 1))
        tmem_ptr = cute.arch.retrieve_tmem_ptr(
            Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding
        )
        tAcc = cute.make_tensor(tmem_ptr, tAcc_fake.layout)

        # ---------------- TMA warp: the immutable weight slice, before any dependency wait --------------------------
        if warp == TMA_WARP:
            thr_mma = tiled_mma.get_slice(0)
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
                self._copy(tma_atom_w, tWg, tWs, head, kc0 + wi, wi, full + wi)
                wi = wi + 1
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(TMA_WARP * 32):
                    _stamp_clock(sbase + Int64(1 * 8))
            if cutlass.const_expr(self.l2_prefetch):
                # The chunks the ring cannot hold yet go to L2 now; their ring loads later hit L2.
                if n_pre < nkc:
                    nbytes = (nkc - n_pre) * Int32(KC * 2)
                    r = cute.arch.lane_idx()
                    while r < Int32(TILE_M):
                        ptx.prefetch_l2_bulk(
                            w_addr
                            + (
                                Int64(head * Int32(TILE_M) + r) * Int64(K_IN)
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
                self._copy(tma_atom_w, tWg, tWs, head, kc0 + wi, ws, full + ws)
                wi = wi + 1
            # Every weight load of this CTA is issued; the dependent grid waits for this grid's completion anyway.
            cute.arch.griddepcontrol_launch_dependents()

        # ---------------- MMA warp ---------------------------------------------------------------------------------
        if warp == MMA_WARP:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            num_kphases = cute.size(tCrA, mode=[2])
            acc = tAcc[(None, None, None, 0)]
            if cutlass.const_expr(not self.v2):
                cute.arch.mbarrier_wait(bfull, 0)
                if cutlass.const_expr(self.stamps):
                    if tidx == Int32(MMA_WARP * 32):
                        _stamp_clock(sbase + Int64(5 * 8))
            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
            mi = Int32(0)
            while mi < nkc:
                ms = mi % Int32(S)
                if cutlass.const_expr(self.v2):
                    # v2: this group's activation rows (every epilogue thread's pieces of it) landed.
                    if mi % Int32(self.cpg) == Int32(0):
                        cute.arch.mbarrier_wait(bfull + mi // Int32(self.cpg), 0)
                        if cutlass.const_expr(self.stamps):
                            if tidx == Int32(MMA_WARP * 32):
                                if mi == Int32(0):
                                    _stamp_clock(sbase + Int64(5 * 8))
                cute.arch.mbarrier_wait(full + ms, (mi // Int32(S)) & Int32(1))
                if cutlass.const_expr(self.stamps):
                    if tidx == Int32(MMA_WARP * 32):
                        if mi == nkc - Int32(1):
                            _stamp_clock(sbase + Int64(6 * 8))
                for kp in cutlass.range_constexpr(num_kphases):
                    cute.gemm(
                        tiled_mma, acc, tCrA[(None, None, kp, ms)], tCrB[(None, None, kp, mi)], acc
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                with cute.arch.elect_one():
                    tcgen05.commit(empty + ms)
                mi = mi + 1
            with cute.arch.elect_one():
                tcgen05.commit(accf)
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(MMA_WARP * 32):
                    _stamp_clock(sbase + Int64(7 * 8))

        # ---------------- epilogue warps: activations, reduce, query quantization ---------------------------------
        lane_off = (warp * Int32(32)) << 16
        if warp < EPI_WARPS:
            # The query quantization runs IndexerQKQuant's map: one warp per row (this CTA's rows i = warp + 4 k),
            # lane l on columns 4l .. 4l + 3 (rotary pairs 2l, 2l + 1 on lanes 0-15). Per such row (clamped to a
            # real one): the position, the lane's cos / sin (host-written step input / a constant table) and the head
            # weight (wk | weights_proj, complete before this launch: the caller joins it), before the PDL wait.
            lane = tidx % Int32(32)
            col0 = lane * Int32(4)
            lr = lane % Int32(16)
            nw = (own_max + EPI_WARPS - 1) // EPI_WARPS
            poss = [Int64(0)] * nw
            for k in cutlass.range_constexpr(nw):
                ic = cutlass.min(warp + Int32(k * EPI_WARPS), Int32(own_max - 1))
                rr = cutlass.min(crank + ic * Int32(C), rows - Int32(1))
                if cutlass.const_expr(self.pos64):
                    poss[k] = _ld_global_s64(pos_addr + Int64(rr) * Int64(8))
                else:
                    poss[k] = Int64(qptx.ld_global_s32(pos_addr + Int64(rr) * Int64(4)))
            c0s = [Float32(0.0)] * nw
            c1s = [Float32(0.0)] * nw
            s0s = [Float32(0.0)] * nw
            s1s = [Float32(0.0)] * nw
            hws = [Float32(0.0)] * nw
            for k in cutlass.range_constexpr(nw):
                ic = cutlass.min(warp + Int32(k * EPI_WARPS), Int32(own_max - 1))
                rr = cutlass.min(crank + ic * Int32(C), rows - Int32(1))
                cs_row = cs_addr + poss[k] * Int64(ROPE_DIM * 4)
                c0s[k] = _ld_global_f32(cs_row + Int64(lr * Int32(2)) * Int64(4))
                c1s[k] = _ld_global_f32(cs_row + Int64(lr * Int32(2) + Int32(1)) * Int64(4))
                s0s[k] = _ld_global_f32(
                    cs_row + Int64(Int32(ROPE_DIM // 2) + lr * Int32(2)) * Int64(4)
                )
                s1s[k] = _ld_global_f32(
                    cs_row + Int64(Int32(ROPE_DIM // 2 + 1) + lr * Int32(2)) * Int64(4)
                )
                hws[k] = _ld_global_bf16_f32(wts_addr + Int64(rr * ldw + head) * Int64(2))
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(0):
                    _stamp_clock(sbase + Int64(2 * 8))
            if cutlass.const_expr(self.use_pdl):
                # Activation reads and every global write follow the predecessor's completion.
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(0):
                    _stamp_clock(sbase + Int64(3 * 8))
                    _stamp_global(sbase + Int64(17 * 8))
            if cutlass.const_expr(self.v2):
                # Thread t: 16-byte column c = t % 8 of rows t // 8 + 16 m of every chunk (the 128-byte swizzle puts
                # row r at (r // 8) * 1024 + (r % 8) * 128 + ((c ^ r % 8) * 16), and r % 8 = (t // 8) % 8 for every m).
                # Rows >= R are not loaded: their accumulator columns are never read.
                cc = tidx % Int32(8)
                rb = tidx // Int32(8)
                r8 = rb % Int32(8)
                sb0 = (
                    Int32(storage.sB.data_ptr().toint())
                    + (rb // Int32(8)) * Int32(1024)
                    + r8 * Int32(128)
                    + ((cc ^ r8) * Int32(16))
                )
                src0 = qr_addr + Int64(rb * ldqr + kc0 * Int32(KC) + cc * Int32(8)) * Int64(2)
                row16 = Int64(ldqr) * Int64(32)  # 16 rows, bytes
                for g in cutlass.range_constexpr(self.n_bgroups):
                    for jj in cutlass.range_constexpr(self.cpg):
                        j = g * self.cpg + jj
                        for m in cutlass.range_constexpr((n_mma + 15) // 16):
                            if rb + Int32(16 * m) < rows:
                                ptx.cp_async_cg_16(
                                    sb0 + Int32(j * n_mma * KC * 2 + m * 2048),
                                    src0 + Int64(m) * row16 + Int64(j * KC * 2),
                                    Int32(16),
                                )
                    _cp_async_commit()
                for g in cutlass.range_constexpr(self.n_bgroups):
                    _cp_async_wait_group(self.n_bgroups - 1 - g)
                    ptx.fence_proxy_async_shared()
                    cute.arch.mbarrier_arrive(bfull + g)
                if cutlass.const_expr(self.stamps):
                    if tidx == Int32(0):
                        _stamp_clock(sbase + Int64(4 * 8))
            else:
                self._load_b(
                    Int32(storage.sB.data_ptr().toint()), qr_addr, ldqr, rows, kc0, nkc, tidx
                )
                if cutlass.const_expr(self.stamps):
                    if tidx == Int32(0):
                        _stamp_clock(sbase + Int64(4 * 8))
                ptx.fence_proxy_async_shared()
                cute.arch.mbarrier_arrive(bfull)
            cute.arch.mbarrier_wait(accf, 0)
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(0):
                    _stamp_clock(sbase + Int64(8 * 8))
            ptx.tcgen05_fence_after()
            vals = ptx.tmem_ld_32x32b(
                Int32(tAcc[(None, None, None, 0)].iterator.toint()) + lane_off, n_mma
            )
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(0):
                    _stamp_clock(sbase + Int64(9 * 8))
            # This CTA's rows (r = crank + i C) as FP32 sums in rank order, one value per thread (column tidx).
            accs = [Float32(0.0)] * own_max
            if cutlass.const_expr(not self.push):
                for i in cutlass.range_constexpr(own_max):
                    accs[i] = vals[i]
            else:
                ptx.cluster_wait()
                mb = Int32(storage.mbox.data_ptr().toint())
                if cutlass.const_expr(self.v2):
                    # Stage the partials grouped by owner (owner r % C, its slot r // C) in the A ring, then one bulk
                    # DSMEM copy per owner into its mailbox slots for this rank.
                    stg = Int32(storage.sA.data_ptr().toint())
                    for r in cutlass.range_constexpr(n_mma):
                        if Int32(r) < rows:
                            ptx.sts_f32(
                                stg
                                + Int32(((r % C) * own_max + r // C) * TILE_M * 4)
                                + tidx * Int32(4),
                                vals[r],
                            )
                    ptx.fence_proxy_async_shared()
                    qptx.named_barrier_sync(PUSH_BAR, EPI_WARPS * 32)
                    if tidx < Int32(C):
                        cnt = cutlass.max((rows - tidx + Int32(C - 1)) // Int32(C), Int32(0))
                        if cnt > Int32(0):
                            _bulk_push(
                                mb + crank * Int32(own_max * TILE_M * 4),
                                Int32(mbox_bar.toint()),
                                stg + tidx * Int32(own_max * TILE_M * 4),
                                tidx,
                                cnt * Int32(TILE_M * 4),
                            )
                            _bulk_commit()
                else:
                    for r in cutlass.range_constexpr(n_mma):
                        if Int32(r) < rows:
                            slot = (crank * Int32(own_max) + Int32(r // C)) * Int32(TILE_M) + tidx
                            ptx.st_async_cluster_f32(
                                ptx.mapa_u32(mb + slot * Int32(4), Int32(r % C)),
                                vals[r],
                                ptx.mapa_u32(Int32(mbox_bar.toint()), Int32(r % C)),
                            )
                if cutlass.const_expr(self.stamps):
                    if tidx == Int32(0):
                        _stamp_clock(sbase + Int64(10 * 8))
                cute.arch.mbarrier_wait(mbox_bar, 0)
                if cutlass.const_expr(self.stamps):
                    if tidx == Int32(0):
                        _stamp_clock(sbase + Int64(11 * 8))
                for i in cutlass.range_constexpr(own_max):
                    a = ptx.lds_f32(mb + (Int32(i) * Int32(TILE_M) + tidx) * Int32(4))
                    for c in cutlass.range_constexpr(1, C):
                        slot = (Int32(c * own_max) + Int32(i)) * Int32(TILE_M) + tidx
                        a = ptx.add_rn_f32(a, ptx.lds_f32(mb + slot * Int32(4)))
                    accs[i] = a
            ptx.tcgen05_fence_before()

            # Transpose: this CTA's rows (FP32 sums) to shared memory, [row i][column].
            tp = Int32(storage.tp.data_ptr().toint())
            col = head * Int32(HEAD_DIM) + tidx
            for i in cutlass.range_constexpr(own_max):
                ptx.sts_f32(tp + (Int32(i * TILE_M) + tidx) * Int32(4), accs[i])
                if cutlass.const_expr(self.bf16_out):
                    if crank + Int32(i * C) < rows:
                        ptx.st_global_u16(
                            qb_addr + Int64((crank + Int32(i * C)) * Int32(N_OUT) + col) * Int64(2),
                            ptx.bf16_bits(accs[i]),
                        )
            qptx.named_barrier_sync(AMAX_BAR, EPI_WARPS * 32)
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(0):
                    _stamp_clock(sbase + Int64(12 * 8))
            if cutlass.const_expr(self.v2):
                # Rows interleaved: every phase for all of this warp's rows before the next phase, so the rows'
                # butterflies are independent. Same arithmetic per row as below.
                x0s = [Float32(0.0)] * nw
                x1s = [Float32(0.0)] * nw
                x2s = [Float32(0.0)] * nw
                x3s = [Float32(0.0)] * nw
                for k in cutlass.range_constexpr(nw):
                    ic = cutlass.min(warp + Int32(k * EPI_WARPS), Int32(own_max - 1))
                    v = _ld_shared_v4_f32(tp + (ic * Int32(TILE_M) + col0) * Int32(4))
                    x0 = _bf16_round(v[0])
                    x1 = _bf16_round(v[1])
                    x2 = _bf16_round(v[2])
                    x3 = _bf16_round(v[3])
                    y0 = _bf16_round(_fma_rn(x0, c0s[k], _mul_rn(-x1, s0s[k])))
                    y1 = _bf16_round(_fma_rn(x1, c0s[k], _mul_rn(x0, s0s[k])))
                    y2 = _bf16_round(_fma_rn(x2, c1s[k], _mul_rn(-x3, s1s[k])))
                    y3 = _bf16_round(_fma_rn(x3, c1s[k], _mul_rn(x2, s1s[k])))
                    if lane < Int32(16):
                        x0 = y0
                        x1 = y1
                        x2 = y2
                        x3 = y3
                    x0s[k] = x0
                    x1s[k] = x1
                    x2s[k] = x2
                    x3s[k] = x3
                ms = [Float32(0.0)] * nw
                for k in cutlass.range_constexpr(nw):
                    ms[k] = _fmax(
                        _fmax(_fabs(x0s[k]), _fabs(x1s[k])), _fmax(_fabs(x2s[k]), _fabs(x3s[k]))
                    )
                for b in cutlass.range_constexpr(5):
                    for k in cutlass.range_constexpr(nw):
                        ms[k] = _fmax(ms[k], cute.arch.shuffle_sync_bfly(ms[k], offset=16 >> b))
                for k in cutlass.range_constexpr(nw):
                    i = warp + Int32(k * EPI_WARPS)
                    r = crank + i * Int32(C)
                    amax = _fmax(ms[k], Float32(_MIN_AMAX))
                    scale = _mul_rn(amax, Float32(_INV_FP8_E4M3_MAX))
                    if cutlass.const_expr(self.ue8m0):
                        scale = _ue8m0(scale)
                    inv = rcp_approx_ftz(scale)
                    q0 = _mul_rn(x0s[k], inv)
                    q1 = _mul_rn(x1s[k], inv)
                    q2 = _mul_rn(x2s[k], inv)
                    q3 = _mul_rn(x3s[k], inv)
                    if i < Int32(own_max):
                        if r < rows:
                            _st_global_e4m3x4(
                                qf_addr + Int64(r * Int32(N_OUT) + head * Int32(HEAD_DIM) + col0),
                                q0,
                                q1,
                                q2,
                                q3,
                            )
                            if lane == Int32(0):
                                ptx.st_global_f32(
                                    qs_addr + Int64(r * Int32(HEADS) + head) * Int64(4), scale
                                )
                                ptx.st_global_f32(
                                    wo_addr + Int64(r * Int32(HEADS) + head) * Int64(4),
                                    _mul_rn(_mul_rn(hws[k], scale), weight_factor),
                                )
            else:
                for k in cutlass.range_constexpr(nw):
                    # Values are computed for rows past ``rows`` too (a clamped row, never stored), so no dynamic branch
                    # holds a value used after it; the warp's butterflies run on every lane.
                    i = warp + Int32(k * EPI_WARPS)
                    ic = cutlass.min(i, Int32(own_max - 1))
                    r = crank + i * Int32(C)
                    v = _ld_shared_v4_f32(tp + (ic * Int32(TILE_M) + col0) * Int32(4))
                    x0 = _bf16_round(v[0])
                    x1 = _bf16_round(v[1])
                    x2 = _bf16_round(v[2])
                    x3 = _bf16_round(v[3])
                    # FlashInfer's interleaved RoPE (IndexerQKQuant's arithmetic) on columns 0-63 (lanes 0-15).
                    y0 = _bf16_round(_fma_rn(x0, c0s[k], _mul_rn(-x1, s0s[k])))
                    y1 = _bf16_round(_fma_rn(x1, c0s[k], _mul_rn(x0, s0s[k])))
                    y2 = _bf16_round(_fma_rn(x2, c1s[k], _mul_rn(-x3, s1s[k])))
                    y3 = _bf16_round(_fma_rn(x3, c1s[k], _mul_rn(x2, s1s[k])))
                    if lane < Int32(16):
                        x0 = y0
                        x1 = y1
                        x2 = y2
                        x3 = y3
                    m = _fmax(_fmax(_fabs(x0), _fabs(x1)), _fmax(_fabs(x2), _fabs(x3)))
                    for b in cutlass.range_constexpr(5):
                        m = _fmax(m, cute.arch.shuffle_sync_bfly(m, offset=16 >> b))
                    amax = _fmax(m, Float32(_MIN_AMAX))
                    scale = _mul_rn(amax, Float32(_INV_FP8_E4M3_MAX))
                    if cutlass.const_expr(self.ue8m0):
                        scale = _ue8m0(scale)
                    inv = rcp_approx_ftz(scale)
                    q0 = _mul_rn(x0, inv)
                    q1 = _mul_rn(x1, inv)
                    q2 = _mul_rn(x2, inv)
                    q3 = _mul_rn(x3, inv)
                    if i < Int32(own_max):
                        if r < rows:
                            _st_global_e4m3x4(
                                qf_addr + Int64(r * Int32(N_OUT) + head * Int32(HEAD_DIM) + col0),
                                q0,
                                q1,
                                q2,
                                q3,
                            )
                            if lane == Int32(0):
                                ptx.st_global_f32(
                                    qs_addr + Int64(r * Int32(HEADS) + head) * Int64(4), scale
                                )
                                ptx.st_global_f32(
                                    wo_addr + Int64(r * Int32(HEADS) + head) * Int64(4),
                                    _mul_rn(_mul_rn(hws[k], scale), weight_factor),
                                )
            if cutlass.const_expr(self.stamps):
                if tidx == Int32(0):
                    _stamp_clock(sbase + Int64(13 * 8))

        if cutlass.const_expr(self.push):
            if warp >= EPI_WARPS:
                ptx.cluster_wait()

        if cutlass.const_expr(self.v2 and self.push):
            if tidx < Int32(C):
                _bulk_wait_read()  # the staged partials (A ring) are read before this CTA can exit
        cute.arch.sync_threads()
        if cutlass.const_expr(self.stamps):
            if tidx == Int32(0):
                _stamp_clock(sbase + Int64(14 * 8))
                _stamp_global(sbase + Int64(18 * 8))
        if warp == 0:
            ptx.tcgen05_fence_after()
            cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols)
