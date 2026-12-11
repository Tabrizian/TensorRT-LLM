// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// frecv: the fused receive of the NVFP4 MoE dispatch on FlashInfer's one-sided Lamport transport.
//
// One dispatch kernel that
//   * lands every received token row RAW (canonicalized NVFP4, as FlashInfer's receive rows hold them) directly in
//     the tensors the routed MoE's FC1 gathers from: compact rows `src * T + t` of [ep * T, H / 2] payload bytes and
//     [ep * T, H / 16] e4m3 scale bytes (no wire XOR, no copy-out, no re-arm in the dispatch);
//   * writes the trtllm-gen routing metadata slot of the call in the same pass (counts, tile offsets, CTA maps,
//     both permutation maps, the routing weights), so the routed op runs its expert body without its routing kernel.
// Its round close (frecv_close) re-arms the landed rows, the round's ids rows, and advances the epoch.
//
// Built at run time with FlashInfer's JIT toolchain (fast math, as FlashInfer's own modules).
//
// ------------------------------------------------------------------------------------------- protocol
// Ids rows, weights rows, the round state, recv_source_mask and topk_target_ranks are FlashInfer's
// (flashinfer/comm/moe_alltoall_lamport.cuh) and follow its protocol unchanged:
//   - the ids row (src, t) goes to EVERY peer (all invalid_expert_id where the peer is no target), into the ids set
//     `epoch & 1`, landing row t * ep + src, sentinel 0x88888888; the close re-arms the round's set;
//   - the weights row (src, t) goes to targets only, landing row t * ep + src, sentinel 0xFFFFFFFF; the dispatch
//     re-arms it as it reads it;
//   - recv_source_mask[t] (bit s: source s sent slot t here) and topk_target_ranks[t][k] (the rank of top-k slot k
//     at its first occurrence, else -1) are written exactly as FlashInfer's dispatch writes them (moex a1f reads them).
// Data rows are frecv's own (a separate MNNVL allocation, every rank's slice mapped here):
//   - buffer b of rank r: payload rows [ep * T_cap, H / 2] at pay_offset(b), scale rows [ep * T_cap, H / 16] at
//     scale_offset(b); a round of T tokens per rank uses the compact rows src * T + t;
//   - a source stores the canonical row (-0 nibbles -> +0, scale words 0xFFFFFFFF -> 0x7FFFFFFF: what FlashInfer's
//     receive rows hold, bit for bit) with 16-byte st.volatile; its own row with plain stores;
//   - Lamport arrival per 16-byte vector: payload words are armed with 0x88888888 (eight -0 nibbles: no canonical
//     word takes it), scale words with 0xFFFFFFFF; a vector has landed when none of its words is the sentinel;
//   - the close re-arms exactly the rows the round landed (rearm_mask[t], own row included);
//   - the buffer is static per layer (CUDA graphs bake FC1's input pointer); a layer's buffer is reused only two
//     or more rounds later, and no rank starts round n + 2 before every peer finished round n (the ids rows), so
//     rows of different T never race a reader or an unfinished re-arm.
// Routing slot (optional, has_slot): chunk-0 CTAs count their slot's local entries with warp-aggregated global
// atomics (rank within the expert = the atomic's return); the last chunk-0 CTA computes the tile offsets, CTA maps,
// totals and padding rows, publishes the offsets (release) and every chunk-0 CTA writes its entries' permuted rows.
// The row order within an expert is free (every GEMM row is independent; the finalize sums by its own map).
// mstep (slot_flags bit 0): the slot's permuted map holds EXPANDED indices (token * K + k), i.e. the layout of
// FlashInfer's CuTe DSL moe_sort (permuted_idx_to_expanded_idx), so the CuTe swap-AB MoE can skip its moe_sort.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace frecv
{

constexpr int kThreads = 128;
constexpr int kMaxRanks = 64;
constexpr int kMaxLocal = 64;
constexpr uint32_t kIdsSentinel = 0x88888888u;
constexpr uint32_t kDataSentinel = 0xFFFFFFFFu;
constexpr uint32_t kFp4Sentinel = 0x88888888u;
// FlashInfer RoundStateWord
constexpr int kEpoch = 0;
constexpr int kFinishedCombineBlocks = 1;
constexpr int kTimeoutReported = 2;
// scratch words
constexpr int kCount = 0;  // [kMaxLocal] entries per local expert (zero between rounds)
constexpr int kDone = 64;  // chunk-0 CTAs that finished counting (zero between rounds)
constexpr int kReady = 65; // tag of the round whose offsets are published
constexpr int kOff = 96;   // [kMaxLocal] first permuted row of each local expert
constexpr int kScratchWords = 160;

struct DispatchParams
{
    uint8_t* fi_ws0; // FlashInfer workspace: rank r's slice at fi_ws0 + r * fi_stride
    int64_t fi_stride;
    int64_t ids_offset, ids_set_bytes, weights_offset;
    int32_t* round_state;       // this rank's
    uint64_t* recv_source_mask; // this rank's [T]
    int32_t* topk_target_ranks; // this rank's [T, K]
    uint8_t* fr_ws0;            // frecv buffers: rank r's slice at fr_ws0 + r * fr_stride
    int64_t fr_stride;
    int64_t pay_offset, scale_offset;
    uint8_t const* hs;       // [n, payload_row_bytes]
    uint8_t const* hs_scale; // [n, scale_row_bytes]
    int32_t const* ids_in;   // [n, K]
    uint32_t const* w_in;    // [n, K] 4-byte weights
    int32_t* recv_ids;       // [ep * T, K]
    uint32_t* recv_w;        // [ep * T, K]
    uint64_t* rearm_mask;    // [T]
    int32_t* scratch;        // [kScratchWords]
    int32_t* s_total;
    int32_t* s_e2p;
    int32_t* s_p2t;
    uint32_t* s_w;
    int32_t* s_ntpe;
    int32_t* s_cta_batch;
    int32_t* s_cta_mn;
    int32_t* s_nne;
    int64_t s_p2t_cap, s_cta_cap;
    int has_slot, tile_log2;
    int p2_expanded; // mstep: 1 = the slot's permuted map holds expanded indices (CuTe moe_sort's p2e), 0 = tokens
    int lean_route;  // mstep: the routing CTA keeps a compact list of the local entries (route_cta_lean)
    int32_t* s_list; // mstep: [2 * ep * T * K] global scratch of the lean route's (entry, code) list (no dynamic smem)
    int ep_size, ep_rank, T, n_local_tokens;
    int num_experts, experts_per_rank, local_offset, num_local;
    int32_t invalid_id;
    int payload_vectors, scale_vectors, payload_row_bytes, scale_row_bytes, blocks_per_token;
    int64_t timeout_cycles;
};

struct CloseParams
{
    uint8_t* fi_ws0;
    int64_t fi_stride;
    int64_t ids_offset, ids_set_bytes;
    int32_t* round_state;
    uint8_t* fr_ws0;
    int64_t fr_stride;
    int64_t pay_offset, scale_offset;
    uint64_t const* rearm_mask;
    int ep_size, ep_rank, T;
    int payload_vectors, scale_vectors, payload_row_bytes, scale_row_bytes;
};

// ------------------------------------------------------------------------------------------- PTX helpers
__device__ __forceinline__ uint4 ld_volatile_v4(void const* ptr)
{
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ int ld_volatile_int(int const* ptr)
{
    int v;
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ int ld_acquire_gpu(int const* ptr)
{
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_gpu(int* ptr, int v)
{
    asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_volatile_v4(void* ptr, uint4 v)
{
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void griddep_wait()
{
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void griddep_launch()
{
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ uint4 splat(uint32_t w)
{
    return make_uint4(w, w, w, w);
}

__device__ __forceinline__ bool arrived(uint4 v, uint32_t s)
{
    return v.x != s && v.y != s && v.z != s && v.w != s;
}

__device__ __forceinline__ int pop_lowest(uint64_t& m)
{
    int const r = __ffsll(static_cast<long long>(m)) - 1;
    m &= m - 1;
    return r;
}

// FlashInfer's canonicalize_fp4x8: every -0 nibble (1000b) becomes +0.
__device__ __forceinline__ uint32_t canon_fp4x8(uint32_t w)
{
    uint32_t const mag = w & 0x77777777u;
    uint32_t const nonzero = (mag | (mag >> 1) | (mag >> 2)) & 0x11111111u;
    return w & (0x77777777u | (nonzero << 3));
}

// FlashInfer's canonicalize_word (scale and weight words).
__device__ __forceinline__ uint32_t canon_word(uint32_t w)
{
    return w == kDataSentinel ? 0x7FFFFFFFu : w;
}

[[noreturn]] static __device__ __noinline__ void report_and_trap(int32_t* round_state, int ep_rank, char const* what)
{
    if (atomicExch(round_state + kTimeoutReported, 1) == 0)
        printf("frecv Lamport transport: rank %d %s\n", ep_rank, what);
    __threadfence_system();
    __trap();
}

// Warp 0: the ranks of `mask` in ascending order into list[0, n); lane 0 stores n.
__device__ __forceinline__ void list_ranks(uint64_t mask, int* list, int* n)
{
    int const lane = threadIdx.x;
    uint32_t const low = static_cast<uint32_t>(mask), high = static_cast<uint32_t>(mask >> 32);
    uint32_t const below = (1u << lane) - 1u;
    if ((low >> lane) & 1u)
        list[__popc(low & below)] = lane;
    if ((high >> lane) & 1u)
        list[__popc(low) + __popc(high & below)] = 32 + lane;
    if (lane == 0)
        *n = __popc(low) + __popc(high);
}

// The routing CTA (the grid's last CTA when the call carries a routing slot): polls every ids row (src, t) of the
// round itself, counts the local entries per expert in shared memory (rank within the expert = the atomic's return),
// computes the tile offsets, CTA maps, totals, counts and padding rows, then rewrites every entry's permuted row.
// No grid-wide synchronization: the data CTAs never wait for it, and it never waits for the data.
template <int TOPK>
__device__ __forceinline__ void route_cta(DispatchParams const& p)
{
    constexpr int IDV = (TOPK + 3) / 4;
    constexpr int ROWB = 16 * IDV;
    constexpr int VPT = 8; // ids vectors per thread in flight
    __shared__ int s_cnt[kMaxLocal];
    __shared__ int s_coff[kMaxLocal + 1];
    __shared__ int s_set;
    extern __shared__ int s_codes[]; // [ep * T * TOPK]: (expert << 24 | rank) of a local entry, else -1
    int const tid = threadIdx.x, lane = tid & 31;
    int const ep = p.ep_size, me = p.ep_rank, T = p.T;
    griddep_wait();
    if (tid < kMaxLocal)
        s_cnt[tid] = 0;
    if (tid == 0)
        s_set = ld_volatile_int(p.round_state + kEpoch) & 1;
    __syncthreads();
    griddep_launch();
    uint8_t const* const ids_rows
        = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.ids_offset + s_set * p.ids_set_bytes;
    uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
    int const items = ep * T * IDV; // item i = (src, t, v), so that consecutive items fill consecutive entries
    long long const wait_start = clock64();
    bool timed_out = false;
    for (int base = 0; base < items && !timed_out; base += kThreads * VPT)
    {
        uint4 vals[VPT];
        uint32_t pending = 0;
#pragma unroll
        for (int j = 0; j < VPT; ++j)
        {
            int const i = base + j * kThreads + tid;
            vals[j] = splat(inv);
            if (i >= items)
                continue;
            int const src = i / (T * IDV), t = (i / IDV) % T, v = i % IDV;
            if (src == me)
            { // own row: this rank's token t (its local entries make this rank a target)
                if (t < p.n_local_tokens)
                {
                    uint32_t w[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        int const k = 4 * v + q;
                        w[q] = k < TOPK ? static_cast<uint32_t>(p.ids_in[static_cast<int64_t>(t) * TOPK + k]) : inv;
                    }
                    vals[j] = make_uint4(w[0], w[1], w[2], w[3]);
                }
            }
            else
            {
                pending |= 1u << j;
            }
        }
        for (int spins = 1; pending; ++spins)
        {
            uint4 got[VPT];
#pragma unroll
            for (int j = 0; j < VPT; ++j)
            {
                if (!((pending >> j) & 1u))
                    continue;
                int const i = base + j * kThreads + tid;
                int const src = i / (T * IDV), t = (i / IDV) % T, v = i % IDV;
                got[j] = ld_volatile_v4(ids_rows + (static_cast<int64_t>(t) * ep + src) * ROWB + v * 16);
            }
#pragma unroll
            for (int j = 0; j < VPT; ++j)
            {
                if (((pending >> j) & 1u) && arrived(got[j], kIdsSentinel))
                {
                    vals[j] = got[j];
                    pending &= ~(1u << j);
                }
            }
            if (pending && (spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles)
            {
                timed_out = true;
                break;
            }
        }
#pragma unroll
        for (int j = 0; j < VPT; ++j)
        {
            int const i = base + j * kThreads + tid;
            if (i >= items)
                continue;
            int const src = i / (T * IDV), t = (i / IDV) % T, v = i % IDV;
            uint32_t const w[4] = {vals[j].x, vals[j].y, vals[j].z, vals[j].w};
            int64_t const ent0 = (static_cast<int64_t>(src) * T + t) * TOPK;
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                int const k = 4 * v + q;
                if (k >= TOPK)
                    continue;
                int const le = static_cast<int>(w[q]) - p.local_offset;
                int code = -1;
                if (w[q] != kIdsSentinel && le >= 0 && le < p.num_local)
                    code = (le << 24) | atomicAdd(&s_cnt[le], 1);
                s_codes[ent0 + k] = code;
            }
        }
    }
    if (timed_out)
        report_and_trap(p.round_state, me, "timed out waiting for a peer's ids (frecv routing)");
    __syncthreads();
    int const tile_log2 = p.tile_log2;
    if (tid < 32)
    { // lane: local experts lane and lane + 32
        int const c0 = lane < p.num_local ? s_cnt[lane] : 0;
        int const c1 = lane + 32 < p.num_local ? s_cnt[lane + 32] : 0;
        int const k0 = (c0 + (1 << tile_log2) - 1) >> tile_log2;
        int const k1 = (c1 + (1 << tile_log2) - 1) >> tile_log2;
        int i0 = k0, i1 = k1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1)
        {
            int const v0 = __shfl_up_sync(0xffffffffu, i0, d);
            int const v1 = __shfl_up_sync(0xffffffffu, i1, d);
            if (lane >= d)
            {
                i0 += v0;
                i1 += v1;
            }
        }
        int const tot0 = __shfl_sync(0xffffffffu, i0, 31);
        s_coff[lane] = i0 - k0;
        s_coff[lane + 32] = tot0 + i1 - k1;
        if (lane == 31)
        {
            int const total = tot0 + i1;
            s_coff[kMaxLocal] = total;
            *p.s_nne = total;
            *p.s_total = total << tile_log2;
        }
    }
    __syncthreads();
    int const total = s_coff[kMaxLocal];
    for (int c = tid; c < total; c += kThreads)
    {
        int e = 0;
        while (e + 1 < p.num_local && s_coff[e + 1] <= c)
            ++e;
        int const lim1 = (c + 1) << tile_log2;
        int const lim = min(lim1, (s_coff[e] << tile_log2) + s_cnt[e]);
        if (c < p.s_cta_cap)
        {
            p.s_cta_batch[c] = e;
            p.s_cta_mn[c] = lim;
        }
        for (int r = lim; r < lim1; ++r)
            if (r < p.s_p2t_cap)
                p.s_p2t[r] = -1;
    }
    for (int e = tid; e < p.num_experts; e += kThreads)
    {
        int const le = e - p.local_offset;
        p.s_ntpe[e] = (le >= 0 && le < p.num_local) ? s_cnt[le] : 0;
    }
    int const n_ent = ep * T * TOPK;
    for (int i = tid; i < n_ent; i += kThreads)
    { // shared-memory reads, global stores only
        int const code = s_codes[i];
        if (code < 0)
        {
            p.s_e2p[i] = -1;
            continue;
        }
        int const perm = (s_coff[code >> 24] << tile_log2) + (code & 0xFFFFFF);
        p.s_e2p[i] = perm;
        if (perm < p.s_p2t_cap)
            p.s_p2t[perm] = p.p2_expanded ? i : i / TOPK;
    }
}

// mstep (slot_flags bit 1): the routing CTA with a compact list of the LOCAL entries. While polling, it stores -1
// into e2p for every entry of the arrived ids vector (one 16-byte store) and appends each local entry (entry, code)
// to a list (global scratch: dynamic shared memory would be reserved by every data CTA and keep the PDL-launched
// FC1 from co-residing); after the offsets it rewrites only the listed entries (about T * K per rank instead of
// ep * T * K / threads per thread). Same outputs as route_cta (the row order within an expert is free).
template <int TOPK>
__device__ __forceinline__ void route_cta_lean(DispatchParams const& p)
{
    constexpr int IDV = (TOPK + 3) / 4;
    constexpr int ROWB = 16 * IDV;
    constexpr int VPT = 8; // ids vectors per thread in flight
    __shared__ int s_cnt[kMaxLocal];
    __shared__ int s_coff[kMaxLocal + 1];
    __shared__ int s_set, s_nloc;
    int32_t* const s_list = p.s_list; // global [2 * ep * T * TOPK]: (entry, code) of each local entry
    int const tid = threadIdx.x, lane = tid & 31;
    int const ep = p.ep_size, me = p.ep_rank, T = p.T;
    griddep_wait();
    if (tid < kMaxLocal)
        s_cnt[tid] = 0;
    if (tid == 0)
    {
        s_set = ld_volatile_int(p.round_state + kEpoch) & 1;
        s_nloc = 0;
    }
    __syncthreads();
    griddep_launch();
    uint8_t const* const ids_rows
        = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.ids_offset + s_set * p.ids_set_bytes;
    uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
    int const items = ep * T * IDV;
    long long const wait_start = clock64();
    bool timed_out = false;
    for (int base = 0; base < items && !timed_out; base += kThreads * VPT)
    {
        uint4 vals[VPT];
        uint32_t pending = 0;
#pragma unroll
        for (int j = 0; j < VPT; ++j)
        {
            int const i = base + j * kThreads + tid;
            vals[j] = splat(inv);
            if (i >= items)
                continue;
            int const src = i / (T * IDV), t = (i / IDV) % T, v = i % IDV;
            if (src == me)
            {
                if (t < p.n_local_tokens)
                {
                    uint32_t w[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        int const k = 4 * v + q;
                        w[q] = k < TOPK ? static_cast<uint32_t>(p.ids_in[static_cast<int64_t>(t) * TOPK + k]) : inv;
                    }
                    vals[j] = make_uint4(w[0], w[1], w[2], w[3]);
                }
            }
            else
            {
                pending |= 1u << j;
            }
        }
        for (int spins = 1; pending; ++spins)
        {
            uint4 got[VPT];
#pragma unroll
            for (int j = 0; j < VPT; ++j)
            {
                if (!((pending >> j) & 1u))
                    continue;
                int const i = base + j * kThreads + tid;
                int const src = i / (T * IDV), t = (i / IDV) % T, v = i % IDV;
                got[j] = ld_volatile_v4(ids_rows + (static_cast<int64_t>(t) * ep + src) * ROWB + v * 16);
            }
#pragma unroll
            for (int j = 0; j < VPT; ++j)
            {
                if (((pending >> j) & 1u) && arrived(got[j], kIdsSentinel))
                {
                    vals[j] = got[j];
                    pending &= ~(1u << j);
                }
            }
            if (pending && (spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles)
            {
                timed_out = true;
                break;
            }
        }
#pragma unroll
        for (int j = 0; j < VPT; ++j)
        {
            int const i = base + j * kThreads + tid;
            if (i >= items)
                continue;
            int const src = i / (T * IDV), t = (i / IDV) % T, v = i % IDV;
            uint32_t const w[4] = {vals[j].x, vals[j].y, vals[j].z, vals[j].w};
            int64_t const ent0 = (static_cast<int64_t>(src) * T + t) * TOPK + 4 * v;
            if constexpr (TOPK % 4 == 0)
            {
                *reinterpret_cast<int4*>(p.s_e2p + ent0) = make_int4(-1, -1, -1, -1);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                int const k = 4 * v + q;
                if (k >= TOPK)
                    continue;
                if constexpr (TOPK % 4 != 0)
                    p.s_e2p[ent0 + q] = -1;
                int const le = static_cast<int>(w[q]) - p.local_offset;
                if (w[q] != kIdsSentinel && le >= 0 && le < p.num_local)
                {
                    int const code = (le << 24) | atomicAdd(&s_cnt[le], 1);
                    int const at = atomicAdd(&s_nloc, 1);
                    s_list[2 * at] = static_cast<int>(ent0 + q);
                    s_list[2 * at + 1] = code;
                }
            }
        }
    }
    if (timed_out)
        report_and_trap(p.round_state, me, "timed out waiting for a peer's ids (frecv routing)");
    __syncthreads();
    int const tile_log2 = p.tile_log2;
    if (tid < 32)
    {
        int const c0 = lane < p.num_local ? s_cnt[lane] : 0;
        int const c1 = lane + 32 < p.num_local ? s_cnt[lane + 32] : 0;
        int const k0 = (c0 + (1 << tile_log2) - 1) >> tile_log2;
        int const k1 = (c1 + (1 << tile_log2) - 1) >> tile_log2;
        int i0 = k0, i1 = k1;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1)
        {
            int const v0 = __shfl_up_sync(0xffffffffu, i0, d);
            int const v1 = __shfl_up_sync(0xffffffffu, i1, d);
            if (lane >= d)
            {
                i0 += v0;
                i1 += v1;
            }
        }
        int const tot0 = __shfl_sync(0xffffffffu, i0, 31);
        s_coff[lane] = i0 - k0;
        s_coff[lane + 32] = tot0 + i1 - k1;
        if (lane == 31)
        {
            int const total = tot0 + i1;
            s_coff[kMaxLocal] = total;
            *p.s_nne = total;
            *p.s_total = total << tile_log2;
        }
    }
    __syncthreads();
    int const total = s_coff[kMaxLocal];
    for (int c = tid; c < total; c += kThreads)
    {
        int e = 0;
        while (e + 1 < p.num_local && s_coff[e + 1] <= c)
            ++e;
        int const lim1 = (c + 1) << tile_log2;
        int const lim = min(lim1, (s_coff[e] << tile_log2) + s_cnt[e]);
        if (c < p.s_cta_cap)
        {
            p.s_cta_batch[c] = e;
            p.s_cta_mn[c] = lim;
        }
        for (int r = lim; r < lim1; ++r)
            if (r < p.s_p2t_cap)
                p.s_p2t[r] = -1;
    }
    for (int e = tid; e < p.num_experts; e += kThreads)
    {
        int const le = e - p.local_offset;
        p.s_ntpe[e] = (le >= 0 && le < p.num_local) ? s_cnt[le] : 0;
    }
    int const nloc = s_nloc;
    for (int i = tid; i < nloc; i += kThreads)
    {
        int const ent = s_list[2 * i];
        int const code = s_list[2 * i + 1];
        int const perm = (s_coff[code >> 24] << tile_log2) + (code & 0xFFFFFF);
        p.s_e2p[ent] = perm;
        if (perm < p.s_p2t_cap)
            p.s_p2t[perm] = p.p2_expanded ? ent : ent / TOPK;
    }
}

// ============================================================================================ dispatch
// Grid T * blocks_per_token CTAs of kThreads threads; CTA (t, chunk) sends this rank's token t's vectors
// chunk * kThreads + tid and receives slot t's vectors of the same index from every source; chunk 0 also carries
// the ids, weights, masks and the routing slot entries of slot t.
template <int TOPK>
__global__ void __launch_bounds__(kThreads) frecvDispatchKernel(DispatchParams const p)
{
    constexpr int IDV = (TOPK + 3) / 4; // 16-byte vectors of an ids / weights landing row
    constexpr int ROWB = 16 * IDV;
    int const tid = threadIdx.x, lane = tid & 31;
    int const t = blockIdx.x / p.blocks_per_token;
    int const chunk = blockIdx.x % p.blocks_per_token;
    int const vec = chunk * kThreads + tid;
    int const row_vectors = p.payload_vectors + p.scale_vectors;
    int const ep = p.ep_size, me = p.ep_rank, T = p.T;

    __shared__ unsigned long long s_target_mask, s_mask;
    __shared__ int s_set, s_nsrc;
    __shared__ __align__(16) uint32_t s_ids_row[4 * IDV];
    __shared__ __align__(16) uint32_t s_w_row[4 * IDV];
    __shared__ int s_src[kMaxRanks];

    if (p.has_slot && blockIdx.x == static_cast<unsigned>(T * p.blocks_per_token))
    {
        if (p.lean_route)
            route_cta_lean<TOPK>(p);
        else
            route_cta<TOPK>(p);
        return;
    }
    griddep_wait();
    bool const tok = t < p.n_local_tokens;
    // D1, warp 0: lane k = top-k slot k (FlashInfer's route_token).
    if (tid < 32)
    {
        int epoch = 0;
        if (lane == 0)
            epoch = ld_volatile_int(p.round_state + kEpoch);
        uint32_t weight = 0;
        if (chunk == 0 && tok && lane < TOPK)
            weight = p.w_in[static_cast<int64_t>(t) * TOPK + lane];
        int expert = -1, rank = -1;
        if (tok && lane < TOPK)
        {
            expert = p.ids_in[static_cast<int64_t>(t) * TOPK + lane];
            rank = (expert >= 0 && expert < p.num_experts) ? expert / p.experts_per_rank : -1;
        }
        uint32_t const same = __match_any_sync(0xffffffffu, rank);
        int const target_rank = (rank >= 0 && __ffs(same) - 1 == lane) ? rank : -1;
        uint32_t const lo = __reduce_or_sync(0xffffffffu, rank >= 0 && rank < 32 ? 1u << rank : 0u);
        uint32_t const hi = __reduce_or_sync(0xffffffffu, rank >= 32 ? 1u << (rank - 32) : 0u);
        uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
        if (lane < 4 * IDV)
        {
            uint32_t const id = static_cast<uint32_t>(expert);
            s_ids_row[lane] = lane < TOPK ? (id == kIdsSentinel ? inv : id) : inv;
            s_w_row[lane] = lane < TOPK ? canon_word(weight) : 0u;
        }
        if (chunk == 0 && tok && lane < TOPK)
            p.topk_target_ranks[static_cast<int64_t>(t) * TOPK + lane] = target_rank;
        if (lane == 0)
        {
            s_set = epoch & 1;
            s_target_mask = static_cast<unsigned long long>(lo) | (static_cast<unsigned long long>(hi) << 32);
            s_mask = 0ull;
        }
    }
    __syncthreads();
    uint64_t const tm = s_target_mask;
    int const set = s_set;
    int64_t const my_row = static_cast<int64_t>(me) * T + t; // this rank's row in every target's buffer

    // D3 (first, v3), chunk 0: the ids row to every peer, the weights row to the targets; own rows straight to the
    // receive rows. Sent before the data so that the receivers' routing CTAs build the slot while the rows are in
    // flight.
    if (chunk == 0)
    {
        uint4 const no_target = splat(static_cast<uint32_t>(p.invalid_id));
        int64_t const land = (static_cast<int64_t>(t) * ep + me) * ROWB;
        for (int item = tid; item < ep * IDV; item += kThreads)
        {
            int const peer = item / IDV, v = item % IDV;
            bool const is_target = (tm >> peer) & 1ull;
            uint4 const ids = is_target ? reinterpret_cast<uint4 const*>(s_ids_row)[v] : no_target;
            if (peer == me)
            {
                uint32_t const words[4] = {ids.x, ids.y, ids.z, ids.w};
                uint4 const wv = reinterpret_cast<uint4 const*>(s_w_row)[v];
                uint32_t const wwords[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (int q = 0; q < 4; ++q)
                {
                    int const k = 4 * v + q;
                    if (k >= TOPK)
                        continue;
                    p.recv_ids[my_row * TOPK + k] = static_cast<int32_t>(words[q]);
                    if (is_target)
                    {
                        p.recv_w[my_row * TOPK + k] = wwords[q];
                        if (p.has_slot)
                            p.s_w[my_row * TOPK + k] = wwords[q];
                    }
                }
                continue;
            }
            uint8_t* const pw = p.fi_ws0 + static_cast<int64_t>(peer) * p.fi_stride + land + v * 16;
            st_volatile_v4(pw + p.ids_offset + set * p.ids_set_bytes, ids);
            if (is_target)
                st_volatile_v4(pw + p.weights_offset, reinterpret_cast<uint4 const*>(s_w_row)[v]);
        }
    }
    // D2: this thread's vector of token t, canonical, into row (me, t) of every target's buffer.
    if (tm && vec < row_vectors)
    {
        bool const pay = vec < p.payload_vectors;
        uint4 v;
        int64_t off;
        if (pay)
        {
            v = *reinterpret_cast<uint4 const*>(p.hs + static_cast<int64_t>(t) * p.payload_row_bytes + vec * 16);
            v = make_uint4(canon_fp4x8(v.x), canon_fp4x8(v.y), canon_fp4x8(v.z), canon_fp4x8(v.w));
            off = p.pay_offset + my_row * p.payload_row_bytes + vec * 16;
        }
        else
        {
            int const sv = vec - p.payload_vectors;
            v = *reinterpret_cast<uint4 const*>(p.hs_scale + static_cast<int64_t>(t) * p.scale_row_bytes + sv * 16);
            v = make_uint4(canon_word(v.x), canon_word(v.y), canon_word(v.z), canon_word(v.w));
            off = p.scale_offset + my_row * p.scale_row_bytes + sv * 16;
        }
        for (uint64_t m = tm; m;)
        {
            int const r = pop_lowest(m);
            uint8_t* const dst = p.fr_ws0 + static_cast<int64_t>(r) * p.fr_stride + off;
            if (r == me)
            {
                *reinterpret_cast<uint4*>(dst) = v;
            }
            else
            {
                st_volatile_v4(dst, v);
            }
        }
    }
    griddep_launch();

    // D4: the ids rows (src, t) of every peer -> which sources sent slot t, and their ids.
    if (tid == 0 && ((tm >> me) & 1ull))
        atomicOr(&s_mask, 1ull << me);
    bool timed_out = false;
    long long const wait_start = clock64();
    if (tid < ep * IDV)
    {
        int const src = tid / IDV, v = tid % IDV;
        if (src != me)
        {
            uint8_t const* const addr = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.ids_offset
                + set * p.ids_set_bytes + (static_cast<int64_t>(t) * ep + src) * ROWB + v * 16;
            uint4 ids;
            for (int spins = 1;; ++spins)
            {
                ids = ld_volatile_v4(addr);
                if (arrived(ids, kIdsSentinel))
                    break;
                if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles)
                {
                    timed_out = true;
                    break;
                }
            }
            if (!timed_out)
            {
                uint32_t const inv = static_cast<uint32_t>(p.invalid_id);
                if (ids.x != inv || ids.y != inv || ids.z != inv || ids.w != inv)
                    atomicOr(&s_mask, 1ull << src);
                uint32_t const words[4] = {ids.x, ids.y, ids.z, ids.w};
                int64_t const row = static_cast<int64_t>(src) * T + t;
#pragma unroll
                for (int q = 0; q < 4; ++q)
                {
                    int const k = 4 * v + q;
                    if (k >= TOPK)
                        continue;
                    if (chunk == 0)
                        p.recv_ids[row * TOPK + k] = static_cast<int32_t>(words[q]);
                }
            }
        }
    }
    if (timed_out)
        report_and_trap(p.round_state, me, "timed out waiting for a peer's ids (frecv dispatch)");
    __syncthreads();
    uint64_t const mask = s_mask;
    if (chunk == 0 && tid == 0)
    {
        p.recv_source_mask[t] = mask;
        p.rearm_mask[t] = mask;
    }
    if (tid < 32)
        list_ranks(mask & ~(1ull << me), s_src, &s_nsrc);
    __syncthreads();
    int const nsrc = s_nsrc;

    // D6, chunk 0: the weights rows of the remote sources (poll, copy, re-arm).
    if (chunk == 0 && tid < nsrc * IDV)
    {
        int const src = s_src[tid / IDV], v = tid % IDV;
        uint8_t* const addr = p.fi_ws0 + static_cast<int64_t>(me) * p.fi_stride + p.weights_offset
            + (static_cast<int64_t>(t) * ep + src) * ROWB + v * 16;
        uint4 w;
        for (int spins = 1;; ++spins)
        {
            w = ld_volatile_v4(addr);
            if (arrived(w, kDataSentinel))
                break;
            if ((spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles)
            {
                timed_out = true;
                break;
            }
        }
        if (!timed_out)
        {
            uint32_t const words[4] = {w.x, w.y, w.z, w.w};
            int64_t const row = static_cast<int64_t>(src) * T + t;
#pragma unroll
            for (int q = 0; q < 4; ++q)
            {
                int const k = 4 * v + q;
                if (k >= TOPK)
                    continue;
                p.recv_w[row * TOPK + k] = words[q];
                if (p.has_slot)
                    p.s_w[row * TOPK + k] = words[q];
            }
            st_volatile_v4(addr, splat(kDataSentinel));
        }
    }
    if (timed_out)
        report_and_trap(p.round_state, me, "timed out waiting for a peer's weights (frecv dispatch)");

    // D5: poll this thread's vector of every remote source's row (src, t) until it has landed (no copy-out).
    if (vec < row_vectors && nsrc > 0)
    {
        bool const pay = vec < p.payload_vectors;
        int64_t const rb = pay ? p.payload_row_bytes : p.scale_row_bytes;
        uint8_t const* const col = p.fr_ws0 + static_cast<int64_t>(me) * p.fr_stride
            + (pay ? p.pay_offset + static_cast<int64_t>(vec) * 16
                   : p.scale_offset + static_cast<int64_t>(vec - p.payload_vectors) * 16);
        uint32_t const sentinel = pay ? kFp4Sentinel : kDataSentinel;
        for (int first = 0; first < nsrc && !timed_out; first += 8)
        {
            int const n = min(8, nsrc - first);
            uint8_t const* addr[8];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                addr[j] = j < n ? col + (static_cast<int64_t>(s_src[first + j]) * T + t) * rb : col;
            uint32_t pending = (1u << n) - 1u;
            for (int spins = 1; pending; ++spins)
            {
                uint4 v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if ((pending >> j) & 1u)
                        v[j] = ld_volatile_v4(addr[j]);
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    if (((pending >> j) & 1u) && arrived(v[j], sentinel))
                        pending &= ~(1u << j);
                if (pending && (spins & 63) == 0 && clock64() - wait_start > p.timeout_cycles)
                {
                    timed_out = true;
                    break;
                }
            }
        }
    }
    if (timed_out)
        report_and_trap(p.round_state, me, "timed out waiting for a peer's rows (frecv dispatch)");
}

// ============================================================================================= close
// Grid T CTAs: CTA t re-arms the ids rows of slot t in the round's set and the data rows (src, t) the round
// landed; the last CTA advances the epoch (every CTA read it first).
template <int TOPK>
__global__ void __launch_bounds__(kThreads) frecvCloseKernel(CloseParams const p)
{
    constexpr int IDV = (TOPK + 3) / 4;
    constexpr int ROWB = 16 * IDV;
    int const t = blockIdx.x, tid = threadIdx.x;
    __shared__ int s_set;
    griddep_wait();
    if (tid == 0)
        s_set = ld_volatile_int(p.round_state + kEpoch) & 1;
    __syncthreads();
    uint8_t* const ids_rows
        = p.fi_ws0 + static_cast<int64_t>(p.ep_rank) * p.fi_stride + p.ids_offset + s_set * p.ids_set_bytes;
    for (int item = tid; item < p.ep_size * IDV; item += kThreads)
    {
        int const src = item / IDV, v = item % IDV;
        if (src == p.ep_rank)
            continue; // never written: own rows go to the receive rows
        st_volatile_v4(ids_rows + (static_cast<int64_t>(t) * p.ep_size + src) * ROWB + v * 16, splat(kIdsSentinel));
    }
    uint8_t* const fr = p.fr_ws0 + static_cast<int64_t>(p.ep_rank) * p.fr_stride;
    int const rv = p.payload_vectors + p.scale_vectors;
    for (uint64_t m = p.rearm_mask[t]; m;)
    {
        int64_t const row = static_cast<int64_t>(pop_lowest(m)) * p.T + t;
        for (int v = tid; v < rv; v += kThreads)
        {
            if (v < p.payload_vectors)
            {
                st_volatile_v4(fr + p.pay_offset + row * p.payload_row_bytes + v * 16, splat(kFp4Sentinel));
            }
            else
            {
                st_volatile_v4(
                    fr + p.scale_offset + row * p.scale_row_bytes + (v - p.payload_vectors) * 16, splat(kDataSentinel));
            }
        }
    }
    griddep_launch();
    __syncthreads();
    if (tid == 0)
    {
        __threadfence();
        int const prev = atomicAdd(p.round_state + kFinishedCombineBlocks, 1);
        if (prev == static_cast<int>(gridDim.x) - 1)
        {
            atomicExch(p.round_state + kFinishedCombineBlocks, 0);
            atomicAdd(p.round_state + kEpoch, 1);
        }
    }
}

template <typename Kernel, typename Params>
void launch(Kernel kernel, Params const& p, int grid, bool pdl, cudaStream_t stream, char const* name, int smem = 0)
{
    if (smem > 48 * 1024)
    {
        cudaError_t const e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        TVM_FFI_ICHECK(e == cudaSuccess) << name << ": dynamic shared memory " << smem << ": " << cudaGetErrorString(e);
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t const err = cudaLaunchKernelEx(&cfg, kernel, p);
    TVM_FFI_ICHECK(err == cudaSuccess) << name << " launch failed: " << cudaGetErrorString(err);
}

} // namespace frecv

namespace
{
int64_t numel_of(TensorView t)
{
    int64_t n = 1;
    for (int i = 0; i < t.ndim(); ++i)
        n *= t.size(i);
    return n;
}
} // namespace

// hs [n, H/2] u8, hs_scale [n, H/16] (1-byte), ids_in [n, K] i32, w_in [n, K] 4-byte; fi_ws / fr_ws
// [ep, slice] u8 (every rank's slice mapped here); recv_ids [>= ep*T, K] i32, recv_w [>= ep*T, K] 4-byte,
// rearm_mask [>= T] i64, scratch [>= 96] i32 (zero at first use); slot: the nine routing-metadata tensors in
// FlashInfer's FFI order without the histogram (total, e2p, p2t, weights, ntpe, cta_batch, cta_mn, nne).
void frecv_dispatch(TensorView hs, TensorView hs_scale, TensorView ids_in, TensorView w_in, TensorView fi_ws,
    int64_t ids_offset, int64_t ids_set_bytes, int64_t weights_offset, int64_t state_offset, int64_t mask_offset,
    int64_t ttr_offset, TensorView fr_ws, int64_t pay_offset, int64_t scale_offset, TensorView recv_ids,
    TensorView recv_w, TensorView rearm_mask, TensorView scratch, Optional<TensorView> s_total,
    Optional<TensorView> s_e2p, Optional<TensorView> s_p2t, Optional<TensorView> s_w, Optional<TensorView> s_ntpe,
    Optional<TensorView> s_cta_batch, Optional<TensorView> s_cta_mn, Optional<TensorView> s_nne, int64_t tile_n,
    int64_t ep_rank, int64_t tokens_per_rank, int64_t num_experts, int64_t local_offset, int64_t num_local,
    int64_t invalid_id, int64_t timeout_cycles, bool pdl, int64_t slot_flags, Optional<TensorView> s_list)
{
    using namespace frecv;
    TVM_FFI_ICHECK(fi_ws.ndim() == 2 && fr_ws.ndim() == 2 && fi_ws.size(0) == fr_ws.size(0));
    int64_t const ep = fi_ws.size(0);
    int64_t const n = ids_in.size(0);
    int64_t const topk = ids_in.size(1);
    int64_t const T = tokens_per_rank;
    TVM_FFI_ICHECK(ep > 0 && ep <= kMaxRanks && ep_rank >= 0 && ep_rank < ep);
    TVM_FFI_ICHECK(topk == 8 || topk == 6 || topk == 4) << "frecv: unsupported top_k " << topk;
    TVM_FFI_ICHECK(ep * ((topk + 3) / 4) <= kThreads) << "frecv: ep * ids vectors exceeds the CTA";
    TVM_FFI_ICHECK(n <= T && T > 0);
    TVM_FFI_ICHECK(ids_in.dtype() == dl_int32 && recv_ids.dtype() == dl_int32 && scratch.dtype() == dl_int32);
    TVM_FFI_ICHECK(w_in.size(0) == n && w_in.size(1) == topk);
    TVM_FFI_ICHECK(numel_of(recv_ids) >= ep * T * topk && numel_of(recv_w) >= ep * T * topk);
    TVM_FFI_ICHECK(numel_of(rearm_mask) >= T && numel_of(scratch) >= kScratchWords);
    TVM_FFI_ICHECK(num_local > 0 && num_experts % ep == 0);
    TVM_FFI_ICHECK(!s_total.has_value() || num_local <= kMaxLocal) << "frecv: slot needs <= 64 local experts";
    int64_t const payload_row_bytes = hs.size(1);
    int64_t const scale_row_bytes = hs_scale.size(1);
    TVM_FFI_ICHECK(
        payload_row_bytes % 16 == 0 && scale_row_bytes % 16 == 0 && hs_scale.size(0) == n && hs.size(0) == n);
    TVM_FFI_ICHECK(n == 0 || (hs.stride(0) == payload_row_bytes && hs_scale.stride(0) == scale_row_bytes))
        << "frecv: hidden states and scales must be row-contiguous";

    DispatchParams p{};
    p.fi_ws0 = static_cast<uint8_t*>(fi_ws.data_ptr());
    p.fi_stride = fi_ws.stride(0);
    p.ids_offset = ids_offset;
    p.ids_set_bytes = ids_set_bytes;
    p.weights_offset = weights_offset;
    uint8_t* const mine = p.fi_ws0 + ep_rank * p.fi_stride;
    p.round_state = reinterpret_cast<int32_t*>(mine + state_offset);
    p.recv_source_mask = reinterpret_cast<uint64_t*>(mine + mask_offset);
    p.topk_target_ranks = reinterpret_cast<int32_t*>(mine + ttr_offset);
    p.fr_ws0 = static_cast<uint8_t*>(fr_ws.data_ptr());
    p.fr_stride = fr_ws.stride(0);
    p.pay_offset = pay_offset;
    p.scale_offset = scale_offset;
    p.hs = static_cast<uint8_t const*>(hs.data_ptr());
    p.hs_scale = static_cast<uint8_t const*>(hs_scale.data_ptr());
    p.ids_in = static_cast<int32_t const*>(ids_in.data_ptr());
    p.w_in = static_cast<uint32_t const*>(w_in.data_ptr());
    p.recv_ids = static_cast<int32_t*>(recv_ids.data_ptr());
    p.recv_w = static_cast<uint32_t*>(recv_w.data_ptr());
    p.rearm_mask = static_cast<uint64_t*>(rearm_mask.data_ptr());
    p.scratch = static_cast<int32_t*>(scratch.data_ptr());
    bool const has_slot = s_total.has_value();
    p.has_slot = has_slot ? 1 : 0;
    if (has_slot)
    {
        TVM_FFI_ICHECK(s_e2p.has_value() && s_p2t.has_value() && s_w.has_value() && s_ntpe.has_value()
            && s_cta_batch.has_value() && s_cta_mn.has_value() && s_nne.has_value());
        TVM_FFI_ICHECK(tile_n > 0 && (tile_n & (tile_n - 1)) == 0) << "frecv: tile must be a power of two";
        TVM_FFI_ICHECK(numel_of(s_e2p.value()) >= ep * T * topk && numel_of(s_w.value()) >= ep * T * topk);
        TVM_FFI_ICHECK(s_w.value().dtype() == dl_float32) << "frecv: slot weights must be fp32";
        TVM_FFI_ICHECK(numel_of(s_ntpe.value()) >= num_experts);
        p.s_total = static_cast<int32_t*>(s_total.value().data_ptr());
        p.s_e2p = static_cast<int32_t*>(s_e2p.value().data_ptr());
        p.s_p2t = static_cast<int32_t*>(s_p2t.value().data_ptr());
        p.s_w = static_cast<uint32_t*>(s_w.value().data_ptr());
        p.s_ntpe = static_cast<int32_t*>(s_ntpe.value().data_ptr());
        p.s_cta_batch = static_cast<int32_t*>(s_cta_batch.value().data_ptr());
        p.s_cta_mn = static_cast<int32_t*>(s_cta_mn.value().data_ptr());
        p.s_nne = static_cast<int32_t*>(s_nne.value().data_ptr());
        p.s_p2t_cap = numel_of(s_p2t.value());
        p.s_cta_cap = std::min(numel_of(s_cta_batch.value()), numel_of(s_cta_mn.value()));
        int tile_log2 = 0;
        while ((int64_t(1) << tile_log2) < tile_n)
            ++tile_log2;
        p.tile_log2 = tile_log2;
        p.p2_expanded = (slot_flags & 1) ? 1 : 0;
        p.lean_route = (slot_flags & 2) ? 1 : 0;
        if (p.lean_route)
        {
            TVM_FFI_ICHECK(s_list.has_value() && numel_of(s_list.value()) >= 2 * ep * T * topk)
                << "frecv: the lean route needs its [2 * ep * T * K] list scratch";
            p.s_list = static_cast<int32_t*>(s_list.value().data_ptr());
        }
        TVM_FFI_ICHECK(!p.lean_route || reinterpret_cast<uintptr_t>(p.s_e2p) % 16 == 0)
            << "frecv: lean route needs a 16-byte aligned e2p";
    }
    p.ep_size = static_cast<int>(ep);
    p.ep_rank = static_cast<int>(ep_rank);
    p.T = static_cast<int>(T);
    p.n_local_tokens = static_cast<int>(n);
    p.num_experts = static_cast<int>(num_experts);
    p.experts_per_rank = static_cast<int>(num_experts / ep);
    p.local_offset = static_cast<int>(local_offset);
    p.num_local = static_cast<int>(num_local);
    p.invalid_id = static_cast<int32_t>(invalid_id);
    p.payload_row_bytes = static_cast<int>(payload_row_bytes);
    p.scale_row_bytes = static_cast<int>(scale_row_bytes);
    p.payload_vectors = static_cast<int>(payload_row_bytes / 16);
    p.scale_vectors = static_cast<int>(scale_row_bytes / 16);
    p.blocks_per_token = (p.payload_vectors + p.scale_vectors + kThreads - 1) / kThreads;
    p.timeout_cycles = timeout_cycles;
    cudaStream_t const stream = get_current_stream();
    int const grid = static_cast<int>(T) * p.blocks_per_token + (has_slot ? 1 : 0);
    int const smem = (has_slot && !p.lean_route) ? static_cast<int>(ep * T * topk * sizeof(int)) : 0; // route_cta codes
    TVM_FFI_ICHECK(smem <= 200 * 1024) << "frecv: routing slot too large for shared memory";
    switch (topk)
    {
    case 8: launch(frecvDispatchKernel<8>, p, grid, pdl, stream, "frecv_dispatch", smem); break;
    case 6: launch(frecvDispatchKernel<6>, p, grid, pdl, stream, "frecv_dispatch", smem); break;
    default: launch(frecvDispatchKernel<4>, p, grid, pdl, stream, "frecv_dispatch", smem); break;
    }
}

void frecv_close(TensorView fi_ws, int64_t ids_offset, int64_t ids_set_bytes, int64_t state_offset, TensorView fr_ws,
    int64_t pay_offset, int64_t scale_offset, TensorView rearm_mask, int64_t ep_rank, int64_t tokens_per_rank,
    int64_t top_k, int64_t payload_row_bytes, int64_t scale_row_bytes, bool pdl)
{
    using namespace frecv;
    TVM_FFI_ICHECK(fi_ws.ndim() == 2 && fr_ws.ndim() == 2 && fi_ws.size(0) == fr_ws.size(0));
    TVM_FFI_ICHECK(top_k == 8 || top_k == 6 || top_k == 4);
    TVM_FFI_ICHECK(numel_of(rearm_mask) >= tokens_per_rank && tokens_per_rank > 0);
    CloseParams p{};
    p.fi_ws0 = static_cast<uint8_t*>(fi_ws.data_ptr());
    p.fi_stride = fi_ws.stride(0);
    p.ids_offset = ids_offset;
    p.ids_set_bytes = ids_set_bytes;
    p.round_state = reinterpret_cast<int32_t*>(p.fi_ws0 + ep_rank * p.fi_stride + state_offset);
    p.fr_ws0 = static_cast<uint8_t*>(fr_ws.data_ptr());
    p.fr_stride = fr_ws.stride(0);
    p.pay_offset = pay_offset;
    p.scale_offset = scale_offset;
    p.rearm_mask = static_cast<uint64_t const*>(rearm_mask.data_ptr());
    p.ep_size = static_cast<int>(fi_ws.size(0));
    p.ep_rank = static_cast<int>(ep_rank);
    p.T = static_cast<int>(tokens_per_rank);
    p.payload_row_bytes = static_cast<int>(payload_row_bytes);
    p.scale_row_bytes = static_cast<int>(scale_row_bytes);
    p.payload_vectors = static_cast<int>(payload_row_bytes / 16);
    p.scale_vectors = static_cast<int>(scale_row_bytes / 16);
    cudaStream_t const stream = get_current_stream();
    int const grid = static_cast<int>(tokens_per_rank);
    switch (top_k)
    {
    case 8: launch(frecvCloseKernel<8>, p, grid, pdl, stream, "frecv_close"); break;
    case 6: launch(frecvCloseKernel<6>, p, grid, pdl, stream, "frecv_close"); break;
    default: launch(frecvCloseKernel<4>, p, grid, pdl, stream, "frecv_close"); break;
    }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(frecv_dispatch, frecv_dispatch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(frecv_close, frecv_close);
