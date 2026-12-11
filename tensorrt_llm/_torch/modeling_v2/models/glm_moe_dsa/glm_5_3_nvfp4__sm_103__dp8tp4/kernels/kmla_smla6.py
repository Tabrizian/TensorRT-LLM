# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Vendored unchanged (below this header) from vLLM `vllm/models/deepseek_v32/nvidia/ops/glm53_kmla/kmla_smla6.py`,
# patch glm53/v3.17.7-rc3 (NVIDIA/InferenceMAX PR #1944 commit c5e1d00a, configs/glm53-vllm-patch/glm53-vllm.patch).
# Served by sparse_mla_h16 while its `_KMLA_DECODE` switch is on (the default).
"""kmla v6 (kmla3): v3 with ROLLED tile loops (+ optional b8 numerics). GLM-5.3 decode sparse MLA (DSA top-2048, FP8 KV
rows of 576 B, FP8 query, BF16 out), Blackwell
sm_100a / sm_103a, CuTe DSL + inline PTX (JIT).

Changes vs v2 (kmla2, roadmap items 1 + 2 of reports/kmla.md, plus the MMA order):
  - producer: the CTA's top-k slice is bulk-copied to SMEM once; nope = one key per cp.async warp-instruction
    (lane l = 16-B chunk l of the key's 512 B), rope = 8 keys per warp-instruction; no index shuffles; L2 prefetch
    two tiles ahead by LSU prefetch.global.L2 (v2's cp.async.bulk.prefetch cost ~50 cycles per lane-op on the TMA
    unit: ~2.4 kcycles per tile per warp).
  - MMA order in pairs: QK(2i), QK(2i+1), PV(2i), PV(2i+1) (v2's QK(j), PV(j-1) put the load latency on the chain
    every tile).
  - softmax: post-hoc lazy max: P = exp2(s * c - m) with the current m (from SMEM), exceed check max(P) > 2^TAU by
    one group barrier-reduction; the max update (transposed reduction) only runs when a value exceeds (always on the
    first tile that has a valid key: m starts at -1e30).
Grid (S, rows), cluster (S, 1, 1): one CTA per (query row, KV split of 2048 / S keys).

v6 (kmla3) vs v3: v3 unrolled every tile of every role: a 293 KB cubin. In situ each call fetches that code from a cold
L2 / TLB (the MoE and projection traffic between attention calls evicts it), which costs ~+10 us per call [E3577]. v6
keeps the tile loops of the producer, the MMA issuer and the softmax as runtime loops (stage / phase / first-tile
predicates computed from j), so one copy of each body is fetched and then hit in the instruction cache.
Flag b8 (KMLA_V): P = 2^(x - m + 8) in E4M3 (P_max 256 after an update; event when P > 448, i.e. x > m + 0.807): the
numerics of trtllm-gen; v3's unbiased P <= 1 keeps only ~9 binades and is wrong on real logits [E3572].
"""

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass.experimental.cuda.tensor_map import (
    TensorMap,
    TensorMapSwizzle,
    create_tensor_map_tiled_from_view,
)

D_NOPE = 512
D_ROPE = 64
D_QK = 576
TILE = 128
SLAB = TILE * 128
ROPE_SLAB = TILE * 64
KV_STAGE = 4 * SLAB + ROPE_SLAB  # 73728
NUM_STAGES = 2
TAU = 8.0
M_INIT = -1.0e30
LOG2_448 = math.log2(448.0)

MB_Q = 0
MB_KV_FULL = 1
MB_KV_EMPTY = 3
MB_S_FULL = 5
MB_S_EMPTY = 7
MB_P_FULL = 9
MB_P_EMPTY = 11
MB_O_FULL = 13
MB_RECV = 14
MB_IDX = 15
MB_SEED = 16  # (seed flag) split 0's tile-0 max published to the cluster peers
NUM_MB = 17
SEED_D = 3.0  # seed = global tile-0 max - SEED_D (log2): keeps stock-level precision (emulated), cuts events
NEEDS_WS = True


def _align(x, a):
    return (x + a - 1) // a * a


class Layout:
    def __init__(self, heads, splits):
        assert heads in (16, 32, 64), heads
        assert 16 % splits == 0, splits
        self.N = n = heads
        self.S = splits
        self.T = 16 // splits
        assert self.T % 2 == 0, "pairs of tiles"
        self.SMW = 2 if n == 64 else 1  # softmax column groups
        self.HPT = n // self.SMW  # heads per softmax thread
        self.NSM = 4 * self.SMW  # softmax warps
        self.NPROD = 3
        self.W_PROD = self.NSM
        self.W_MMA = self.NSM + self.NPROD
        self.NW = self.NSM + self.NPROD + 1
        assert self.NW % 4 == 0, self.NW
        self.THREADS = 32 * self.NW
        self.SM_THREADS = 32 * self.NSM
        self.DPC = 512 // splits
        self.q_slab = n * 128
        self.off_q = 0
        self.q_bytes = n * D_QK
        self.off_kv = _align(self.q_bytes, 1024)
        self.off_p = _align(self.off_kv + NUM_STAGES * KV_STAGE, 1024)
        self.p_bytes = TILE * n
        self.off_idx = _align(self.off_p + 2 * self.p_bytes, 1024)
        self.idx_bytes = self.T * TILE * 4
        self.off_red = _align(self.off_idx + self.idx_bytes, 1024)  # [2 groups][4 warps][64] f32
        self.off_m = self.off_red + 8 * 64 * 4
        self.off_nm = self.off_m + 64 * 4
        self.off_alpha = self.off_nm + 64 * 4
        self.off_flag = self.off_alpha + 64 * 4
        self.off_fac = self.off_flag + 16  # [S][64] f32
        self.off_stats = _align(self.off_fac + max(splits, 1) * 64 * 4, 16)  # [S][64] x (m, l)
        self.off_seed = _align(
            self.off_stats + max(splits, 1) * 64 * 8, 16
        )  # [64] f32 seed m from split 0
        self.off_mb = _align(self.off_seed + 64 * 4, 64)
        self.off_tslot = self.off_mb + NUM_MB * 8
        self.smem_bytes = _align(self.off_tslot + 16, 128) + 1024
        self.slot_bytes = self.DPC * n * 4  # [N][DPC] f32 (one peer partial in the L2 workspace)
        self.off_ostage = self.off_kv
        self.tm_s = 0
        self.tm_o = 2 * n
        cols = 6 * n
        self.tmem_cols = 32
        while self.tmem_cols < cols:
            self.tmem_cols *= 2
        self.p_swz = {64: 4, 32: 6, 16: 0}[n]
        assert self.smem_bytes <= 232448, self.smem_bytes
        base = min(255, (65536 // self.THREADS) // 8 * 8)
        self.REG_LOW = 96
        freed = (self.NPROD + 1) * 32 * (base - self.REG_LOW)
        self.REG_HIGH = min(248, (base + freed // self.SM_THREADS) // 8 * 8)
        # producer group assignment: groups of 8 keys, interleaved over the producer warps
        self.NG = TILE // 8
        self.GPW = (self.NG + self.NPROD - 1) // self.NPROD


# ------------------------------------------------------------------------------------------------------------------
# PTX helpers (32-bit shared addresses)
# ------------------------------------------------------------------------------------------------------------------


def ptx(code, ro=None, wo=None, rw=None):
    return cute.arch.inline_ptx(
        code, read_only_args=ro or [], write_only_types=wo or [], read_write_args=rw or []
    )


def mbar_init(addr, count):
    ptx("mbarrier.init.shared::cta.b64 [{$r0}], {$r1};", [addr, Int32(count)])


def mbar_arrive(addr):
    ptx("mbarrier.arrive.shared::cta.b64 _, [{$r0}];", [addr])


def mbar_arrive_tx(addr, nbytes):
    ptx("mbarrier.arrive.expect_tx.shared::cta.b64 _, [{$r0}], {$r1};", [addr, Int32(nbytes)])


def mbar_wait(addr, phase):
    cute.arch.mbarrier_wait(
        cute.make_ptr(Int64, addr, cute.AddressSpace.smem, assumed_align=8), Int32(phase)
    )


def fence_mbar_init():
    ptx("fence.mbarrier_init.release.cluster;")


def fence_async_smem():
    ptx("fence.proxy.async.shared::cta;")


def tc_fence_before():
    ptx("tcgen05.fence::before_thread_sync;")


def tc_fence_after():
    ptx("tcgen05.fence::after_thread_sync;")


def named_bar(bar_id, nthreads):
    ptx("bar.sync {$r0}, {$r1};", [Int32(bar_id), Int32(nthreads)])


def bar_red_or(bar_id, nthreads, pred):
    """Barrier over nthreads with an OR reduction of pred (Int32 0/1) -> Int32 0/1 (same for every thread)."""
    return ptx(
        "{ .reg .pred p, q; setp.ne.b32 p, {$r2}, 0; bar.red.or.pred q, {$r0}, {$r1}, p; "
        "selp.b32 {$w0}, 1, 0, q; }",
        [Int32(bar_id), Int32(nthreads), Int32(pred)],
        [Int32],
    )


def cluster_arrive():
    ptx("barrier.cluster.arrive.release.aligned;")


def cluster_wait():
    ptx("barrier.cluster.wait.acquire.aligned;")


def ld_shared_f32(addr):
    return ptx("ld.shared.f32 {$w0}, [{$r0}];", [addr], [Float32])


def ld_shared_v4f32(addr):
    return ptx("ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", [addr], [Float32] * 4)


def ld_shared_v4s32(addr):
    return ptx("ld.shared.v4.s32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", [addr], [Int32] * 4)


def ld_shared_u32(addr):
    return ptx("ld.shared.b32 {$w0}, [{$r0}];", [addr], [Int32])


def st_shared_f32(addr, v):
    ptx("st.shared.f32 [{$r0}], {$r1};", [addr, Float32(v)])


def st_shared_u32(addr, v):
    ptx("st.shared.b32 [{$r0}], {$r1};", [addr, Int32(v)])


def st_shared_v4u32(addr, a, b, c, d):
    ptx("st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};", [addr, a, b, c, d])


def mapa(addr, rank):
    return ptx("mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};", [addr, Int32(rank)], [Int32])


def mbar_arrive_remote_if(raddr, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r1}, 0; @p mbarrier.arrive.release.cluster.shared::cluster.b64 _, [{$r0}]; }",
        [raddr, Int32(pred)],
    )


_WAIT_LABEL = [0]


def mbar_wait_cluster(addr, phase):
    """try_wait.parity with acquire.cluster (pairs with remote release.cluster arrivals)."""
    _WAIT_LABEL[0] += 1
    lab = "KMLA_SEED_WAIT_%d" % _WAIT_LABEL[0]
    ptx(
        "{ .reg .pred p; %s: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [{$r0}], {$r1}; "
        "@!p bra %s; }" % (lab, lab),
        [addr, Int32(phase)],
    )


def st_cluster_f32_if(raddr, v, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared::cluster.f32 [{$r0}], {$r1}; }",
        [raddr, Float32(v), Int32(pred)],
    )


def st_cluster_f32(raddr, v):
    ptx("st.shared::cluster.f32 [{$r0}], {$r1};", [raddr, Float32(v)])


def fmax(a, b):
    return ptx("max.f32 {$w0}, {$r0}, {$r1};", [Float32(a), Float32(b)], [Float32])


def ex2(x):
    return ptx("ex2.approx.ftz.f32 {$w0}, {$r0};", [Float32(x)], [Float32])


def rcp(x):
    return ptx("rcp.approx.ftz.f32 {$w0}, {$r0};", [Float32(x)], [Float32])


def p_of(s, c, nm, vf):
    """vf ? exp2(s * c + nm) : 0 (one FFMA, one MUFU, one SEL)."""
    return ptx(
        "{ .reg .f32 t; .reg .pred v; fma.rn.ftz.f32 t, {$r0}, {$r1}, {$r2}; ex2.approx.ftz.f32 t, t; "
        "setp.ne.b32 v, {$r3}, 0; selp.f32 {$w0}, t, 0f00000000, v; }",
        [Float32(s), Float32(c), Float32(nm), Int32(vf)],
        [Float32],
    )


def cvt_e4m3x4(a, b, c, d):
    """Four f32 -> four E4M3 bytes packed little-endian (a lowest byte)."""
    return ptx(
        "{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, {$r1}, {$r0}; "
        "cvt.rn.satfinite.e4m3x2.f32 hi, {$r3}, {$r2}; mov.b32 {$w0}, {lo, hi}; }",
        [Float32(a), Float32(b), Float32(c), Float32(d)],
        [Int32],
    )


def cvt_bf16x2(a, b):
    """Two f32 -> packed bf16x2 (a in the low half)."""
    return ptx("cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};", [Float32(a), Float32(b)], [Int32])


def shfl_bfly(v, off):
    return ptx(
        "shfl.sync.bfly.b32 {$w0}, {$r0}, %d, 0x1f, 0xffffffff;" % off, [Float32(v)], [Float32]
    )


def ballot(pred):
    return ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r0}, 0; vote.sync.ballot.b32 {$w0}, p, 0xffffffff; }",
        [Int32(pred)],
        [Int32],
    )


def st_shared_f32_if(addr, v, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared.f32 [{$r0}], {$r1}; }",
        [addr, Float32(v), Int32(pred)],
    )


def st_shared_u32_if(addr, v, pred):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared.b32 [{$r0}], {$r1}; }",
        [addr, Int32(v), Int32(pred)],
    )


# tcgen05 -----------------------------------------------------------------------------------------------------------


def tmem_alloc(slot_addr, ncols):
    ptx("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [{$r0}], %d;" % ncols, [slot_addr])
    ptx("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;")


def tmem_dealloc(taddr, ncols):
    ptx("tcgen05.dealloc.cta_group::1.sync.aligned.b32 {$r0}, %d;" % ncols, [taddr])


def umma_f8(d_tmem, a_desc, b_desc, idesc, acc):
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r4}, 0; "
        "tcgen05.mma.cta_group::1.kind::f8f6f4 [{$r0}], {$r1}, {$r2}, {$r3}, p; }",
        [d_tmem, a_desc, b_desc, Int32(idesc), Int32(acc)],
    )


def umma_commit(mbar_addr):
    ptx(
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [{$r0}];",
        [mbar_addr],
    )


def tmem_ld(taddr, n):
    regs = ", ".join("{$w%d}" % i for i in range(n))
    out = ptx(
        "tcgen05.ld.sync.aligned.32x32b.x%d.b32 {%s}, [{$r0}];" % (n, regs), [taddr], [Float32] * n
    )
    return list(out) if n > 1 else [out]


def tmem_ld_wait():
    ptx("tcgen05.wait::ld.sync.aligned;")


def tmem_st(taddr, vals):
    n = len(vals)
    regs = ", ".join("{$r%d}" % (i + 1) for i in range(n))
    ptx(
        "tcgen05.st.sync.aligned.32x32b.x%d.b32 [{$r0}], {%s};" % (n, regs),
        [taddr] + [Float32(v) for v in vals],
    )


def tmem_st_wait():
    ptx("tcgen05.wait::st.sync.aligned;")


def smem_desc(addr, lbo, sbo, swz):
    """tcgen05 SMEM matrix descriptor: start >> 4 [0:14), LBO >> 4 [16:30), SBO >> 4 [32:46), version 1 [46:48),
    base offset 0, swizzle [61:64) (0 none, 2 = 128B, 4 = 64B, 6 = 32B)."""
    lo = ((addr & Int32(0x3FFFF)) >> 4) | Int32((lbo >> 4) << 16)
    hi = (sbo >> 4) | (1 << 14) | (swz << 29)
    return (Int64(hi) << 32) | (Int64(lo) & Int64(0xFFFFFFFF))


def idesc_f8(m, n, a_mn, b_mn):
    """kind::f8f6f4 instruction descriptor: F32 accumulate, E4M3 x E4M3."""
    d = 1 << 4  # c_format F32
    d |= (a_mn & 1) << 15
    d |= (b_mn & 1) << 16
    d |= ((n >> 3) & 0x3F) << 17
    d |= ((m >> 4) & 0x1F) << 24
    return d


# TMA / async copies ------------------------------------------------------------------------------------------------


def tma_load_2d(dst, tmap_addr, c0, c1, mbar):
    ptx(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[{$r0}], [{$r1}, {{$r2}, {$r3}}], [{$r4}];",
        [dst, tmap_addr, Int32(c0), Int32(c1), mbar],
    )


def bulk_g2s(dst, src, nbytes, mbar):
    ptx(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        [dst, src, Int32(nbytes), mbar],
    )


def prefetch_tmap(tmap_addr):
    ptx("prefetch.tensormap [{$r0}];", [tmap_addr])


def cp_async16(dst, src, nbytes):
    ptx("cp.async.cg.shared.global [{$r0}], [{$r1}], 16, {$r2};", [dst, src, Int32(nbytes)])


def cp_async_arrive_noinc(mbar):
    ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [{$r0}];", [mbar])


def ld_global_cg_v4f32(gaddr):
    return ptx("ld.global.cg.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];", [gaddr], [Float32] * 4)


def ld_global_cg_f32(gaddr):
    return ptx("ld.global.cg.f32 {$w0}, [{$r0}];", [gaddr], [Float32])


def st_global_f32(gaddr, v):
    ptx("st.global.f32 [{$r0}], {$r1};", [gaddr, Float32(v)])


def st_global_bf16x2_split(ga, gb, packed):
    ptx(
        "{ .reg .b16 a, b; mov.b32 {a, b}, {$r2}; st.global.b16 [{$r0}], a; st.global.b16 [{$r1}], b; }",
        [ga, gb, packed],
    )


def st_global_v4f32(gaddr, a, b, c, d):
    ptx(
        "st.global.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        [gaddr, Float32(a), Float32(b), Float32(c), Float32(d)],
    )


def prefetch_line_l2(gaddr):
    ptx("prefetch.global.L2 [{$r0}];", [gaddr])


def bulk_s2dsmem(dst_cluster, src_cta, nbytes, mbar_cluster):
    ptx(
        "cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];",
        [dst_cluster, src_cta, Int32(nbytes), mbar_cluster],
    )


def tma_store_2d(tmap_addr, c0, c1, src):
    ptx(
        "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [{$r0}, {{$r1}, {$r2}}], [{$r3}];",
        [tmap_addr, Int32(c0), Int32(c1), src],
    )
    ptx("cp.async.bulk.commit_group;")


def tma_store_wait():
    ptx("cp.async.bulk.wait_group.read 0;")


def st_shared_bf16x2_split(addr_lo, addr_hi, packed):
    ptx(
        "{ .reg .b16 a, b; mov.b32 {a, b}, {$r2}; st.shared.b16 [{$r0}], a; st.shared.b16 [{$r1}], b; }",
        [addr_lo, addr_hi, packed],
    )


def stamp(gaddr, pred):
    """Debug: clock64 to a global int64 slot when pred != 0."""
    t = cute.arch.clock64()
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r1}, 0; @p st.global.b64 [{$r0}], {$r2}; }",
        [gaddr, Int32(pred), t],
    )


def stamp_gt(gaddr, pred):
    """Debug: (globaltimer ns, clock64) pair to two int64 slots."""
    t = cute.arch.globaltimer()
    c = cute.arch.clock64()
    ptx(
        "{ .reg .pred p; setp.ne.b32 p, {$r1}, 0; @p st.global.v2.u64 [{$r0}], {{$r2}, {$r3}}; }",
        [gaddr, Int32(pred), t, c],
    )


# ------------------------------------------------------------------------------------------------------------------


def warp_transpose_reduce(vals, lane, op):
    v = list(vals)
    c = len(v)
    off = 16
    while c > 1 and off >= 1:
        half = c // 2
        upper = (lane & off) != 0
        nv = []
        for i in range(half):
            send = cutlass.select_(upper, v[i], v[i + half])
            keep = cutlass.select_(upper, v[i + half], v[i])
            nv.append(op(keep, shfl_bfly(send, off)))
        v = nv
        c = half
        off //= 2
    while off >= 1:
        v = [op(v[0], shfl_bfly(v[0], off))]
        off //= 2
    return v


def store_reduced(red_base, qd, lane, v, n):
    """Lane-owned reduced values -> red[qd][h] (64 f32 per warp row)."""
    if n >= 32:
        for i in range(n // 32):
            st_shared_f32(red_base + (qd * 64 + lane * (n // 32) + i) * 4, v[i])
    else:
        pred = (lane % (32 // n)) == 0
        addr = red_base + (qd * 64 + lane // (32 // n)) * 4
        ptx(
            "{ .reg .pred p; setp.ne.b32 p, {$r2}, 0; @p st.shared.f32 [{$r0}], {$r1}; }",
            [addr, Float32(v[0]), Int32(pred)],
        )


def load_f32_list(addr0, n):
    out = []
    for c4 in range(n // 4):
        out += list(ld_shared_v4f32(addr0 + c4 * 16))
    return out


def tree_max(vals):
    v = list(vals)
    while len(v) > 1:
        nv = [fmax(v[2 * i], v[2 * i + 1]) for i in range(len(v) // 2)]
        if len(v) % 2:
            nv.append(v[-1])
        v = nv
    return v[0]


def combine_store(
    o, s_fac_own, s_fac_peers, recv_dim_addr, slot_bytes, dpc, h0, hpt, ostage_dim, stage_row
):
    """out[h] = o[h] * f_own[h] + sum_peers recv[slot][h][dim] * f_slot[h] -> BF16 staging, chunks of 4 heads."""
    for c4 in range(hpt // 4):
        f4 = ld_shared_v4f32(s_fac_own + c4 * 16)
        acc = [o[4 * c4 + i] * f4[i] for i in range(4)]
        for sl in range(len(s_fac_peers)):
            g4 = ld_shared_v4f32(s_fac_peers[sl] + c4 * 16)
            for i in range(4):
                r = ld_shared_f32(recv_dim_addr + sl * slot_bytes + (h0 + 4 * c4 + i) * dpc * 4)
                acc[i] = acc[i] + r * g4[i]
        for i2 in range(2):
            pk = cvt_bf16x2(acc[2 * i2], acc[2 * i2 + 1])
            hh = h0 + 4 * c4 + 2 * i2
            st_shared_bf16x2_split(
                ostage_dim + hh * stage_row, ostage_dim + (hh + 1) * stage_row, pk
            )


class KmlaDecode:
    def __init__(self, heads, splits, topk=2048, stamps=False, use_pdl=True, flags=None):
        import os

        assert topk == 2048
        self.L = Layout(heads, splits)
        self.K = topk
        self.stamps = stamps
        self.use_pdl = use_pdl
        # flags: the served form passes {"b8", "cheap", "ilv", "seed"}; KMLA_V (debug) adds more
        self.V = set(flags or ()) | set(x for x in os.environ.get("KMLA_V", "").split(",") if x)
        if "rl" in os.environ.get("KMLA_REG", ""):
            lo, hi = [int(x) for x in os.environ["KMLA_REG"][2:].split("/")]
            self.L.REG_LOW, self.L.REG_HIGH = lo, hi

    @cute.jit
    def __call__(
        self,
        kv: cute.Tensor,
        q: cute.Tensor,
        idx: cute.Tensor,
        out: cute.Tensor,
        ws: cute.Tensor,
        scale_log2: Float32,
        out_scale: Float32,
        stamps: cute.Tensor,
        stream: cuda.CUstream,
    ):
        L = self.L
        nrows = kv.shape[0]
        qrows = q.shape[0]
        R = idx.shape[0]
        kv_nope = cute.make_tensor(kv.iterator, cute.make_layout((D_NOPE, nrows), stride=(1, D_QK)))
        q_nope = cute.make_tensor(q.iterator, cute.make_layout((D_NOPE, qrows), stride=(1, D_QK)))
        q_rope = cute.make_tensor(
            q.iterator + D_NOPE, cute.make_layout((D_ROPE, qrows), stride=(1, D_QK))
        )
        o2d = cute.make_tensor(out.iterator, cute.make_layout((512, qrows), stride=(1, 512)))
        t_q = create_tensor_map_tiled_from_view(
            q_nope, box_dims=(128, L.N), swizzle=TensorMapSwizzle.s128b
        )
        t_qr = create_tensor_map_tiled_from_view(
            q_rope, box_dims=(64, L.N), swizzle=TensorMapSwizzle.s64b
        )
        t_o = create_tensor_map_tiled_from_view(
            o2d, box_dims=(min(L.DPC, 256), L.N), swizzle=TensorMapSwizzle.none
        )
        self.kernel(kv_nope, t_q, t_qr, t_o, out, idx, ws, scale_log2, out_scale, stamps).launch(
            grid=[L.S, R, 1],
            block=[L.THREADS, 1, 1],
            cluster=[1 if "nocluster" in self.V else L.S, 1, 1],
            smem=L.smem_bytes,
            stream=stream,
            use_pdl=self.use_pdl and "nopdl" not in self.V,
        )

    @cute.kernel
    def kernel(
        self,
        kv: cute.Tensor,
        t_q: cutlass.GridConstant[TensorMap],
        t_qr: cutlass.GridConstant[TensorMap],
        t_o: cutlass.GridConstant[TensorMap],
        t_o_out: cute.Tensor,
        idx: cute.Tensor,
        ws: cute.Tensor,
        scale_log2: Float32,
        out_scale: Float32,
        stamps: cute.Tensor,
    ):
        L = self.L
        N = L.N
        S = L.S
        T = L.T
        HPT = L.HPT
        DPC = L.DPC
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        split = cute.arch.block_idx()[0]
        row = cute.arch.block_idx()[1]

        base_ptr = cute.arch.get_dyn_smem(cutlass.Uint8, alignment=1024)
        sbase = (base_ptr.toint() + Int32(1023)) & Int32(-1024)
        s_q = sbase + L.off_q
        s_kv = sbase + L.off_kv
        s_p = sbase + L.off_p
        s_idx = sbase + L.off_idx
        s_red = sbase + L.off_red
        s_m = sbase + L.off_m
        s_nm = sbase + L.off_nm
        s_alpha = sbase + L.off_alpha
        s_fac = sbase + L.off_fac
        s_stats = sbase + L.off_stats
        s_mb = sbase + L.off_mb
        s_tslot = sbase + L.off_tslot

        kv_base = kv.iterator.toint()
        idx_base = idx.iterator.toint()
        a_q = t_q.get_ptr().toint()
        a_qr = t_qr.get_ptr().toint()
        a_o = t_o.get_ptr().toint()
        SREC = self.stamps
        st_on = Int32(0)
        st_base = Int64(0)
        sp_base = Int64(0)
        if cutlass.const_expr(SREC):
            st_on = Int32(row < 2)
            st_base = stamps.iterator.toint() + Int64(row * S + split) * Int64(256 * 8)
            sp_base = stamps.iterator.toint() + Int64(2 * S + row * S + split) * Int64(256 * 8)
            stamp_gt(st_base + 240 * 8, st_on * Int32((warp == 0) & (lane == 0)))
            stamp_gt(sp_base, Int32((warp == 0) & (lane == 0)))

        # ---------------- setup (before the PDL wait) ----------------
        if cutlass.const_expr("empty" in self.V):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            return
        if warp == L.W_MMA:
            if lane == 0:
                mbar_init(s_mb + MB_Q * 8, 1)
                mbar_init(s_mb + MB_IDX * 8, 1)
                for st in cutlass.range_constexpr(NUM_STAGES):
                    mbar_init(s_mb + (MB_KV_FULL + st) * 8, 32 * L.NPROD)
                    mbar_init(s_mb + (MB_KV_EMPTY + st) * 8, 1)
                    mbar_init(s_mb + (MB_S_FULL + st) * 8, 1)
                    mbar_init(s_mb + (MB_S_EMPTY + st) * 8, L.SM_THREADS)
                    mbar_init(s_mb + (MB_P_FULL + st) * 8, L.SM_THREADS)
                    mbar_init(s_mb + (MB_P_EMPTY + st) * 8, 1)
                mbar_init(s_mb + MB_O_FULL * 8, 1)
                mbar_init(s_mb + MB_RECV * 8, 1)
                mbar_init(s_mb + MB_SEED * 8, N)
                fence_mbar_init()
                prefetch_tmap(a_q)
                prefetch_tmap(a_qr)
                prefetch_tmap(a_o)
            tmem_alloc(s_tslot, L.tmem_cols)
        if warp < L.NSM:
            # running max state per head: m = M_INIT (finite: the first valid P overflows to inf -> exceed path)
            if warp < 2:
                st_shared_f32(s_m + (warp * 32 + lane) * 4, Float32(M_INIT))
                st_shared_f32(
                    s_nm + (warp * 32 + lane) * 4,
                    Float32((8.0 if "b8" in self.V else 0.0) - M_INIT),
                )
        if cutlass.const_expr(L.S > 1):
            cluster_arrive()  # phase 0
        tc_fence_before()
        named_bar(15, L.THREADS)
        tc_fence_after()
        tbase = ld_shared_u32(s_tslot)
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(SREC):
            stamp_gt(sp_base + 32, Int32((warp == 0) & (lane == 0)))
        kbase = split * Int32(T * TILE)
        row_idx = idx_base + Int64(row) * Int64(idx.layout.stride[0]) * 4

        if warp >= L.W_PROD and warp < L.W_MMA:
            # ---------------- producers: LSU gather, one key per nope warp-instruction ----------------
            cute.arch.setmaxregister_decrease(L.REG_LOW)
            pw = warp - L.W_PROD
            if cutlass.const_expr(SREC):
                stamp(st_base + 0 * 8, st_on * Int32((lane == 0) & (pw == 0)))
            if pw == 0:
                if lane == 0:
                    mbar_arrive_tx(s_mb + MB_IDX * 8, L.idx_bytes)
                    if cutlass.const_expr("ilv" in self.V):
                        # interleaved splits: tile t of this CTA = global tile t * S + split (every CTA starts with
                        # one of the S highest-ranked tiles of the score-ordered top-k list: fewer lazy-max events)
                        for t in cutlass.range_constexpr(T):
                            bulk_g2s(
                                s_idx + t * (TILE * 4),
                                row_idx + Int64((t * S + split) * TILE) * 4,
                                TILE * 4,
                                s_mb + MB_IDX * 8,
                            )
                    else:
                        bulk_g2s(s_idx, row_idx + Int64(kbase) * 4, L.idx_bytes, s_mb + MB_IDX * 8)
                    mbar_arrive_tx(s_mb + MB_Q * 8, N * D_QK)
                    for sl in cutlass.range_constexpr(4):
                        tma_load_2d(s_q + sl * L.q_slab, a_q, sl * 128, row * N, s_mb + MB_Q * 8)
                    tma_load_2d(s_q + 4 * L.q_slab, a_qr, 0, row * N, s_mb + MB_Q * 8)
            # per-lane constants
            kvl = kv_base + Int64(lane * 16)
            kvr = kv_base + Int64(D_NOPE + (lane & 3) * 16)
            ED = []
            for r in cutlass.range_constexpr(8):
                ED.append(Int32(r * 128) + (lane >> 3) * SLAB + (((lane & 7) ^ r) << 4))
            kr = lane >> 2
            DR = Int32(4 * SLAB) + kr * 64 + (((lane & 3) ^ ((kr >> 1) & 3)) << 4)
            # prefetch lanes: key (lane & 7) of a group, lines (lane >> 3) [and 4 for lanes 0..7]
            pf_off = Int64((lane >> 3) * 128)
            mbar_wait(s_mb + MB_IDX * 8, 0)
            if cutlass.const_expr(SREC):
                stamp(st_base + 34 * 8, st_on * Int32((lane == 0) & (pw == 0)))
            for j in cutlass.range(0, T, 1, unroll=1):
                st = j & 1
                if j >= NUM_STAGES:
                    mbar_wait(s_mb + (MB_KV_EMPTY + st) * 8, ((j >> 1) - 1) & 1)
                if cutlass.const_expr(SREC):
                    stamp(st_base + Int64((1 + 2 * j) * 8), st_on * Int32((lane == 0) & (pw == 0)))
                stage = s_kv + st * KV_STAGE
                for gi in cutlass.range_constexpr(L.GPW):
                    g = pw + Int32(gi * L.NPROD)
                    if g < L.NG:
                        ia = ld_shared_v4s32(s_idx + (j * TILE + g * 8) * 4)
                        ib = ld_shared_v4s32(s_idx + (j * TILE + g * 8 + 4) * 4)
                        ir = ld_shared_u32(s_idx + (j * TILE + g * 8 + kr) * 4)
                        gb = stage + g * 1024
                        for r in cutlass.range_constexpr(8):
                            ix = ia[r] if r < 4 else ib[r - 4]
                            ok = ix >= 0
                            src = kvl + Int64(cutlass.select_(ok, ix, Int32(0))) * Int64(D_QK)
                            cp_async16(gb + ED[r], src, cutlass.select_(ok, Int32(16), Int32(0)))
                        okr = ir >= 0
                        srcr = kvr + Int64(cutlass.select_(okr, ir, Int32(0))) * Int64(D_QK)
                        cp_async16(
                            stage + g * 512 + DR, srcr, cutlass.select_(okr, Int32(16), Int32(0))
                        )
                cp_async_arrive_noinc(s_mb + (MB_KV_FULL + st) * 8)
                if cutlass.const_expr(SREC):
                    stamp(st_base + Int64((2 + 2 * j) * 8), st_on * Int32((lane == 0) & (pw == 0)))
                # idle window (waiting for PV(j-1)): prefetch the next pair into L2
                if cutlass.const_expr("nopf" not in self.V):
                    if (j & 1) == 1:
                        for dj in cutlass.range_constexpr(2):
                            jn = j + 1 + dj
                            if jn < T:
                                for gi in cutlass.range_constexpr(L.GPW):
                                    g = pw + Int32(gi * L.NPROD)
                                    if g < L.NG:
                                        ip = ld_shared_u32(
                                            s_idx + (jn * TILE + g * 8 + (lane & 7)) * 4
                                        )
                                        if ip >= 0:
                                            pa = kv_base + Int64(ip) * Int64(D_QK)
                                            prefetch_line_l2(pa + pf_off)
                                            if lane < 8:
                                                prefetch_line_l2(pa + Int64(512))
            if cutlass.const_expr(S > 1):
                cluster_wait()
                cluster_arrive()
                cluster_wait()
        elif warp == L.W_MMA:
            # ---------------- MMA issuer: QK(2i), QK(2i+1), PV(2i), PV(2i+1) ----------------
            cute.arch.setmaxregister_decrease(L.REG_LOW)
            id_qk = idesc_f8(128, N, 0, 0)
            id_pv = idesc_f8(128, N, 1, 1)
            dq = smem_desc(s_q, 16, 1024, 2)
            dqr = smem_desc(s_q + 4 * L.q_slab, 16, 512, 4)
            mbar_wait(s_mb + MB_Q * 8, 0)
            if cutlass.const_expr(SREC):
                stamp(st_base + 64 * 8, st_on * Int32(lane == 0))
            for i in cutlass.range(0, T // 2, 1, unroll=1):
                for u in cutlass.range_constexpr(2):
                    j = 2 * i + u
                    st = u
                    mbar_wait(s_mb + (MB_KV_FULL + st) * 8, i & 1)
                    if i >= 1:
                        mbar_wait(s_mb + (MB_S_EMPTY + st) * 8, (i - 1) & 1)
                    if cutlass.const_expr(SREC):
                        stamp(st_base + Int64((65 + 4 * j) * 8), st_on * Int32(lane == 0))
                    fence_async_smem()
                    tc_fence_after()
                    if lane == 0:
                        dk = smem_desc(s_kv + st * KV_STAGE, 16, 1024, 2)
                        dkr = smem_desc(s_kv + st * KV_STAGE + 4 * SLAB, 16, 512, 4)
                        d_s = tbase + Int32(L.tm_s + st * N)
                        for sl in cutlass.range_constexpr(4):
                            for k in cutlass.range_constexpr(4):
                                umma_f8(
                                    d_s,
                                    dk + Int64((sl * SLAB + k * 32) >> 4),
                                    dq + Int64((sl * L.q_slab + k * 32) >> 4),
                                    id_qk,
                                    1 if (sl + k) > 0 else 0,
                                )
                        for k in cutlass.range_constexpr(2):
                            umma_f8(
                                d_s,
                                dkr + Int64((k * 32) >> 4),
                                dqr + Int64((k * 32) >> 4),
                                id_qk,
                                1,
                            )
                        umma_commit(s_mb + (MB_S_FULL + st) * 8)
                for u in cutlass.range_constexpr(2):
                    jp = 2 * i + u
                    stp = u
                    mbar_wait(s_mb + (MB_P_FULL + stp) * 8, i & 1)
                    if cutlass.const_expr(SREC):
                        stamp(st_base + Int64((66 + 4 * jp) * 8), st_on * Int32(lane == 0))
                    tc_fence_after()
                    if lane == 0:
                        dv = smem_desc(s_kv + stp * KV_STAGE, SLAB, 1024, 2)
                        if cutlass.const_expr(N == 16):
                            dp = smem_desc(s_p + stp * L.p_bytes, 128, 128, 0)
                        else:
                            dp = smem_desc(s_p + stp * L.p_bytes, 8192, 8 * N, L.p_swz)
                        for blk in cutlass.range_constexpr(4):
                            d_o = tbase + Int32(L.tm_o + blk * N)
                            for k in cutlass.range_constexpr(4):
                                pstep = (k * 512) if N == 16 else (k * 32 * N)
                                acc = Int32(1) if (u + k) > 0 else Int32(i > 0)
                                umma_f8(
                                    d_o,
                                    dv + Int64((blk * SLAB + k * 4096) >> 4),
                                    dp + Int64(pstep >> 4),
                                    id_pv,
                                    acc,
                                )
                        umma_commit(s_mb + (MB_KV_EMPTY + stp) * 8)
                        umma_commit(s_mb + (MB_P_EMPTY + stp) * 8)
                        if cutlass.const_expr(u == 1):
                            if i == T // 2 - 1:
                                umma_commit(s_mb + MB_O_FULL * 8)
            cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(S > 1):
                cluster_wait()
                cluster_arrive()
                cluster_wait()
        else:
            # ---------------- softmax / merge ----------------
            cute.arch.setmaxregister_increase(L.REG_HIGH)
            qd = warp % 4
            cg = warp // 4  # column group
            h0 = cg * HPT
            gt = qd * 32 + lane  # group-local thread = key within tile
            key = gt
            bar_g = 1 + cg
            red = s_red + cg * (4 * 64 * 4)
            lane_off = Int32(qd * 32) << 16
            mbar_wait(s_mb + MB_IDX * 8, 0)
            lsum = [Float32(0.0)] * HPT
            CHEAP = (
                "cheap" in self.V
            )  # moved-head mask: P * alpha, O rescale of moved 8-head chunks only
            SEED = (
                "seed" in self.V and L.S > 1
            )  # peers start from split 0's tile-0 max - SEED_D (needs ilv + cheap)
            assert not SEED or (CHEAP and "ilv" in self.V)
            s_seed = sbase + L.off_seed
            s_flg = sbase + L.off_flag + cg * 8  # [moved-head mask, huge-jump mask] of this group
            BIAS = 8.0 if cutlass.const_expr("b8" in self.V) else 0.0
            TAU_X = (
                (LOG2_448 - BIAS) if cutlass.const_expr("b8" in self.V) else TAU
            )  # m update threshold (log2)
            P_THR = (
                448.0 if cutlass.const_expr("b8" in self.V) else 2.0**TAU
            )  # event when P exceeds it
            for j in cutlass.range(0, T, 1, unroll=1):
                st = j & 1
                mbar_wait(s_mb + (MB_S_FULL + st) * 8, (j >> 1) & 1)
                if cutlass.const_expr(SREC):
                    stamp(
                        st_base + Int64((128 + 6 * j) * 8), st_on * Int32(gt == 0) * Int32(cg == 0)
                    )
                tc_fence_after()
                s_raw = tmem_ld(tbase + lane_off + Int32(L.tm_s) + st * N + h0, HPT)
                tmem_ld_wait()
                tc_fence_before()
                mbar_arrive(s_mb + (MB_S_EMPTY + st) * 8)
                if cutlass.const_expr(SREC):
                    stamp(
                        st_base + Int64((129 + 6 * j) * 8), st_on * Int32(gt == 0) * Int32(cg == 0)
                    )
                vf = Int32(ld_shared_u32(s_idx + (j * TILE + key) * 4) >= 0)
                nm = load_f32_list(s_nm + h0 * 4, HPT)
                p = [p_of(s_raw[i], scale_log2, nm[i], vf) for i in range(HPT)]
                pm = tree_max(p)
                exc = bar_red_or(bar_g, 128, Int32(pm > Float32(P_THR)) | Int32(j == 0))
                if cutlass.const_expr(SREC):
                    stamp(
                        st_base + Int64((130 + 6 * j) * 8), st_on * Int32(gt == 0) * Int32(cg == 0)
                    )
                if cutlass.const_expr("noslow" in self.V):
                    exc = Int32(0) | Int32(j == 0)
                if cutlass.const_expr("allslow" in self.V):
                    exc = Int32(1)
                if exc != 0:
                    # max update: true tile max per head (masked), m' = tmax where it exceeds m + TAU_X
                    xm = [
                        cutlass.select_(vf != 0, x * scale_log2, Float32(-math.inf)) for x in s_raw
                    ]
                    v = warp_transpose_reduce(xm, lane, fmax)
                    store_reduced(red, qd, lane, v, HPT)
                    named_bar(bar_g, 128)
                    if cutlass.const_expr(SEED):
                        if (j == 0) & (split == 0):
                            cluster_wait()  # phase 0 (moved here from the epilogue): peers' mbarriers are initialized
                    if cutlass.const_expr(CHEAP):
                        if qd == 0:
                            act = Int32(lane < HPT)
                            hl = cutlass.select_(lane < HPT, lane, Int32(0))
                            h = h0 + hl
                            tmax = fmax(
                                fmax(
                                    ld_shared_f32(red + hl * 4), ld_shared_f32(red + (64 + hl) * 4)
                                ),
                                fmax(
                                    ld_shared_f32(red + (128 + hl) * 4),
                                    ld_shared_f32(red + (192 + hl) * 4),
                                ),
                            )
                            mo = ld_shared_f32(s_m + h * 4)
                            if cutlass.const_expr(SEED):
                                if j == 0:
                                    if split == 0:
                                        # publish (tile-0 max - D) of the global top tile to every peer split
                                        for c2 in cutlass.range_constexpr(1, S):
                                            st_cluster_f32_if(
                                                mapa(s_seed + h * 4, c2),
                                                tmax - Float32(SEED_D),
                                                act,
                                            )
                                            mbar_arrive_remote_if(mapa(s_mb + MB_SEED * 8, c2), act)
                                    else:
                                        if lane < HPT:
                                            mbar_wait_cluster(s_mb + MB_SEED * 8, 0)
                                            mo = fmax(mo, ld_shared_f32(s_seed + h * 4))
                            upd = act * Int32(tmax > mo + Float32(TAU_X))
                            # P_old = 2^(x - mo + BIAS) overflows FP32 when mo is still -1e30 or the jump is huge
                            big = upd * Int32((tmax - mo) > Float32(100.0))
                            mn = cutlass.select_(upd != 0, tmax, mo)
                            st_shared_f32_if(s_m + h * 4, mn, act)
                            st_shared_f32_if(s_nm + h * 4, Float32(BIAS) - mn, act)
                            st_shared_f32_if(
                                s_alpha + h * 4,
                                cutlass.select_(upd != 0, ex2(mo - mn), Float32(1.0)),
                                act,
                            )
                            mkm = ballot(upd)
                            bgm = ballot(big)
                            st_shared_u32_if(s_flg, mkm, Int32(lane == 0))
                            st_shared_u32_if(s_flg + 4, bgm, Int32(lane == 0))
                    else:
                        if gt < HPT:
                            h = h0 + gt
                            tmax = fmax(
                                fmax(
                                    ld_shared_f32(red + gt * 4), ld_shared_f32(red + (64 + gt) * 4)
                                ),
                                fmax(
                                    ld_shared_f32(red + (128 + gt) * 4),
                                    ld_shared_f32(red + (192 + gt) * 4),
                                ),
                            )
                            mo = ld_shared_f32(s_m + h * 4)
                            upd = tmax > mo + Float32(TAU_X)
                            mn = cutlass.select_(upd, tmax, mo)
                            st_shared_f32(s_m + h * 4, mn)
                            st_shared_f32(s_nm + h * 4, Float32(BIAS) - mn)
                            st_shared_f32(
                                s_alpha + h * 4, cutlass.select_(upd, ex2(mo - mn), Float32(1.0))
                            )
                    named_bar(bar_g, 128)
                    mask = Int32(-1)
                    if cutlass.const_expr(CHEAP):
                        mask = ld_shared_u32(s_flg)
                        if (ld_shared_u32(s_flg + 4) == 0) & (j > 0):
                            # P' = P * alpha (alpha = 1 for the heads that did not move)
                            pn = []
                            for c4 in cutlass.range_constexpr(HPT // 4):
                                a4 = ld_shared_v4f32(s_alpha + h0 * 4 + c4 * 16)
                                for i in cutlass.range_constexpr(4):
                                    pn.append(p[4 * c4 + i] * a4[i])
                            p = pn
                        else:
                            pn = []
                            for c4 in cutlass.range_constexpr(HPT // 4):
                                n4 = ld_shared_v4f32(s_nm + h0 * 4 + c4 * 16)
                                for i in cutlass.range_constexpr(4):
                                    pn.append(p_of(s_raw[4 * c4 + i], scale_log2, n4[i], vf))
                            p = pn
                    else:
                        pn = []
                        for c4 in cutlass.range_constexpr(HPT // 4):
                            n4 = ld_shared_v4f32(s_nm + h0 * 4 + c4 * 16)
                            for i in cutlass.range_constexpr(4):
                                pn.append(p_of(s_raw[4 * c4 + i], scale_log2, n4[i], vf))
                        p = pn
                    ln = []
                    for c4 in cutlass.range_constexpr(HPT // 4):
                        a4 = ld_shared_v4f32(s_alpha + h0 * 4 + c4 * 16)
                        for i in cutlass.range_constexpr(4):
                            ln.append(lsum[4 * c4 + i] * a4[i])
                    lsum = ln
                    if cutlass.const_expr("noresc" not in self.V and not CHEAP):
                        if j > 0:
                            mbar_wait(s_mb + (MB_P_EMPTY + ((j - 1) & 1)) * 8, ((j - 1) >> 1) & 1)
                            tc_fence_after()
                            for blk in cutlass.range_constexpr(4):
                                for hh in cutlass.range_constexpr(HPT // 16):
                                    ta = tbase + lane_off + Int32(L.tm_o + blk * N) + h0 + hh * 16
                                    o = tmem_ld(ta, 16)
                                    al = load_f32_list(s_alpha + (h0 + hh * 16) * 4, 16)
                                    tmem_ld_wait()
                                    tmem_st(ta, [o[i] * al[i] for i in range(16)])
                            tmem_st_wait()
                    if cutlass.const_expr("noresc" not in self.V and CHEAP):
                        # O rescale of the 8-head column chunks holding a moved head only (4 blocks per round trip)
                        if (j > 0) & (mask != 0):
                            mbar_wait(s_mb + (MB_P_EMPTY + ((j - 1) & 1)) * 8, ((j - 1) >> 1) & 1)
                            tc_fence_after()
                            for sc in cutlass.range_constexpr(HPT // 8):
                                if (mask >> Int32(8 * sc)) & Int32(0xFF) != 0:
                                    o = []
                                    for blk in cutlass.range_constexpr(4):
                                        o += tmem_ld(
                                            tbase
                                            + lane_off
                                            + Int32(L.tm_o + blk * N)
                                            + h0
                                            + 8 * sc,
                                            8,
                                        )
                                    tmem_ld_wait()
                                    a8 = load_f32_list(s_alpha + (h0 + 8 * sc) * 4, 8)
                                    for blk in cutlass.range_constexpr(4):
                                        tmem_st(
                                            tbase
                                            + lane_off
                                            + Int32(L.tm_o + blk * N)
                                            + h0
                                            + 8 * sc,
                                            [o[8 * blk + i] * a8[i] for i in range(8)],
                                        )
                            tmem_st_wait()
                if cutlass.const_expr(SREC):
                    stamp(
                        st_base + Int64((131 + 6 * j) * 8), st_on * Int32(gt == 0) * Int32(cg == 0)
                    )
                lsum = [lsum[i] + p[i] for i in range(HPT)]
                words = [
                    cvt_e4m3x4(p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3])
                    for c in range(HPT // 4)
                ]
                if cutlass.const_expr(SREC):
                    stamp(
                        st_base + Int64((132 + 6 * j) * 8), st_on * Int32(gt == 0) * Int32(cg == 0)
                    )
                if j >= 2:
                    mbar_wait(s_mb + (MB_P_EMPTY + st) * 8, ((j >> 1) - 1) & 1)
                pb = s_p + st * L.p_bytes
                if cutlass.const_expr(N == 16):
                    st_shared_v4u32(
                        pb + (key // 8) * 128 + (key % 8) * 16,
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
                else:
                    rr = key % 8
                    for c4 in cutlass.range_constexpr(HPT // 16):
                        cc = cg * (HPT // 16) + c4
                        if cutlass.const_expr(N == 64):
                            chunk = Int32(cc) ^ ((rr >> 1) & 3)
                        else:
                            chunk = Int32(cc) ^ ((rr >> 2) & 1)
                        st_shared_v4u32(
                            pb + (key // 8) * (8 * N) + rr * N + chunk * 16,
                            words[4 * c4],
                            words[4 * c4 + 1],
                            words[4 * c4 + 2],
                            words[4 * c4 + 3],
                        )
                fence_async_smem()
                tc_fence_before()
                mbar_arrive(s_mb + (MB_P_FULL + st) * 8)
                if cutlass.const_expr(SREC):
                    stamp(
                        st_base + Int64((133 + 6 * j) * 8), st_on * Int32(gt == 0) * Int32(cg == 0)
                    )
            # ---- epilogue: row sums, stats via DSMEM, peer partials via an L2 workspace, final output ----
            v = warp_transpose_reduce(lsum, lane, lambda a, b: a + b)
            store_reduced(red, qd, lane, v, HPT)
            named_bar(bar_g, 128)
            if cutlass.const_expr(S > 1):
                if cutlass.const_expr(SEED):
                    if split != 0:
                        cluster_wait()  # phase 0 (split 0 did it at tile 0)
                else:
                    cluster_wait()  # phase 0: every peer started (its stats region is ours to write)
            if gt < HPT:
                h = h0 + gt
                lh = (ld_shared_f32(red + gt * 4) + ld_shared_f32(red + (64 + gt) * 4)) + (
                    ld_shared_f32(red + (128 + gt) * 4) + ld_shared_f32(red + (192 + gt) * 4)
                )
                mh = ld_shared_f32(s_m + h * 4)
                if cutlass.const_expr(S > 1):
                    for c2 in cutlass.range_constexpr(S):
                        ra = mapa(s_stats + (split * 64 + h) * 8, c2)
                        st_cluster_f32(ra, mh)
                        st_cluster_f32(ra + 4, lh)
                else:
                    st_shared_f32(s_stats + h * 8, mh)
                    st_shared_f32(s_stats + h * 8 + 4, lh)
            mbar_wait(s_mb + MB_O_FULL * 8, 0)
            tc_fence_after()
            if cutlass.const_expr(SREC):
                stamp(st_base + 224 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
            ws_base = ws.iterator.toint()
            if cutlass.const_expr(S > 1):
                for blk in cutlass.range_constexpr(4):
                    dim = Int32(blk * 128) + key
                    owner = dim // DPC
                    if owner != split:
                        o = tmem_ld(tbase + lane_off + Int32(L.tm_o + blk * N) + h0, HPT)
                        tmem_ld_wait()
                        slot = cutlass.select_(split < owner, split, split - 1)
                        wa = (
                            ws_base
                            + (
                                Int64(((row * S + owner) * (S - 1) + slot) * N + h0) * Int64(DPC)
                                + Int64(dim - owner * DPC) * 4
                            )
                            * 4
                        )
                        for c in cutlass.range_constexpr(HPT // 4):
                            st_global_v4f32(
                                wa + c * (DPC * 16),
                                o[4 * c],
                                o[4 * c + 1],
                                o[4 * c + 2],
                                o[4 * c + 3],
                            )
                if cutlass.const_expr(SREC):
                    stamp(st_base + 228 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
                cluster_arrive()
                cluster_wait()  # phase 1: peers' stats (DSMEM) and partials (global) visible
            else:
                named_bar(bar_g, 128)
            if cutlass.const_expr(SREC):
                stamp(st_base + 225 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
            if gt < HPT:
                h = h0 + gt
                mm = Float32(-math.inf)
                for c2 in cutlass.range_constexpr(S):
                    mm = fmax(mm, ld_shared_f32(s_stats + (c2 * 64 + h) * 8))
                tot = Float32(0.0)
                for c2 in cutlass.range_constexpr(S):
                    w = ex2(ld_shared_f32(s_stats + (c2 * 64 + h) * 8) - mm)
                    tot = tot + w * ld_shared_f32(s_stats + (c2 * 64 + h) * 8 + 4)
                inv = cutlass.select_(tot > Float32(0.0), rcp(tot) * out_scale, Float32(0.0))
                for c2 in cutlass.range_constexpr(S):
                    w = ex2(ld_shared_f32(s_stats + (c2 * 64 + h) * 8) - mm)
                    st_shared_f32(s_fac + (c2 * 64 + h) * 4, w * inv)
            named_bar(bar_g, 128)
            if cutlass.const_expr(SREC):
                stamp(st_base + 226 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
            out_base = t_o_out.iterator.toint()
            fo = load_f32_list(s_fac + (split * 64 + h0) * 4, HPT)  # codespell:ignore fo
            for blk in cutlass.range_constexpr(4):
                dim = Int32(blk * 128) + key
                owner = dim // DPC
                if owner == split:
                    dl = dim - split * DPC
                    pv = []
                    for sl in cutlass.range_constexpr(S - 1):
                        wa = (
                            ws_base
                            + (
                                Int64(((row * S + split) * (S - 1) + sl) * N + h0) * Int64(DPC)
                                + Int64(dl) * 4
                            )
                            * 4
                        )
                        for c in cutlass.range_constexpr(HPT // 4):
                            pv += list(ld_global_cg_v4f32(wa + c * (DPC * 16)))
                    o = tmem_ld(tbase + lane_off + Int32(L.tm_o + blk * N) + h0, HPT)
                    tmem_ld_wait()
                    acc = [o[i] * fo[i] for i in range(HPT)]  # codespell:ignore fo
                    for sl in cutlass.range_constexpr(S - 1):
                        c2 = Int32(sl) + Int32(Int32(sl) >= split)
                        fp = load_f32_list(s_fac + (c2 * 64 + h0) * 4, HPT)
                        acc = [acc[i] + pv[sl * HPT + i] * fp[i] for i in range(HPT)]
                    ob = out_base + (Int64(row * N + h0) * Int64(512) + Int64(dim)) * 2
                    for i2 in cutlass.range_constexpr(HPT // 2):
                        pk = cvt_bf16x2(acc[2 * i2], acc[2 * i2 + 1])
                        st_global_bf16x2_split(ob + (2 * i2) * 1024, ob + (2 * i2 + 1) * 1024, pk)
            if cutlass.const_expr(SREC):
                stamp(st_base + 227 * 8, st_on * Int32(gt == 0) * Int32(cg == 0))
                stamp_gt(st_base + 242 * 8, st_on * Int32((warp == 0) & (lane == 0)))
                stamp_gt(sp_base + 16, Int32((warp == 0) & (lane == 0)))
        tc_fence_before()
        named_bar(15, L.THREADS)
        if warp == L.W_MMA:
            tc_fence_after()
            tmem_dealloc(tbase, L.tmem_cols)
