// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// moex (a1): the MoE finalize over the REAL receive rows of a Lamport round, fused with the send
// phase (C2) of FlashInfer's Lamport combine (flashinfer/comm/moe_alltoall_lamport.cuh).
//
// Built at run time with FlashInfer's JIT toolchain (fast math, as FlashInfer's own modules).
// Launched as the post-GEMM2 hook of the TRT-LLM NVFP4 experts on the target MoE layers, between
// GEMM2 and FlashInfer's Lamport combine kernel, which then only receives, reduces and re-arms.
//
// ----------------------------------------------------------------------------- landing protocol
// The receive side is FlashInfer's Lamport combine, unchanged; any sender (this kernel, or a later
// sender in the GEMM2 epilogue) feeds it by these rules:
//  1. Inputs of a round (written by the round's Lamport dispatch on this rank and by the routing
//     kernel of the experts): recv_source_mask[t] (uint64 at LAMPORT_STATE_OFFSET + 128 of this
//     rank's workspace slice; bit s = source rank s sent its token slot t here), and for every
//     receive row r = s * T + t (T = the round's tokens per rank) the permute map
//     idx[r][k] (-1 = expert k of the row is not on this rank) and the routing weights w[r][k].
//  2. The partial of row (s, t) is sum_k w[r][k] * GEMM2[idx[r][k]], accumulated in fp32 with one
//     FMA per valid k in ascending k (the stock finalizeKernelVecLoad order; for the stock
//     small-batch split, group g sums k = g, g + KSPLIT, ... and the groups are added in order),
//     rounded to bf16 once. Bit-identical to FlashInfer's finalize and to mtail's M1.
//  3. A partial for a REMOTE source s goes to s's combine landing row (ep_rank, t):
//       workspace_slice(s) + LAMPORT_COMBINE_LANDING_OFFSET + (ep_rank * T + t) * H * 2,
//     as 16-byte st.volatile vectors, every bf16 lane 0xFFFF rewritten to 0x7FFF (landing rows are
//     armed with 0xFFFFFFFF words; a vector has landed when none of its four words is the
//     sentinel, 32-bit stores being single-copy atomic). Each landing row is written exactly once
//     per round, and only after this rank's dispatch of the round completed (s re-armed the row in
//     its previous combine before it sent the round's ids rows). The receiver re-arms as it reads.
//  4. The partial of this rank's OWN row (ep_rank, t) goes, raw, to the combine input buffer row
//     ep_rank * T + t (the combine reads it there directly).
//  5. When every sender of slot t is done, recv_source_mask[t] is cleared: the combine kernel that
//     follows (griddepcontrol.wait on this grid) then sends nothing in its C2 and only polls its
//     token's target ranks (topk_target_ranks, untouched), reduces in the fence order and re-arms.
// A sender that splits a row's vectors over several kernels or CTAs keeps rules 3-5 per vector;
// only the mask clear (5) must follow the last store of the slot.
//
// kh1b (H1b, skip_single): the CuTe FC2 epilogue that precedes this kernel already pushed, by rules
// 2-4, every receive row of a source in the mask whose idx[r][0..TOPK) holds exactly ONE valid
// entry (glm53_swapab Sm100BlockScaledMoeEpilogue._h1b_metadata, the same predicate on the same
// idx tensor), and wrote no dense GEMM2 row for it. This kernel then skips exactly those rows
// (no load, no store) and keeps everything else: the multi-expert rows (and a mask bit without a
// valid k, which pushes a zero row), rule 5 and the FULL receive. FC2 completes before this
// kernel's griddepcontrol.wait returns, so every epilogue push precedes the mask clear. Only with
// KSPLIT 1: under the small-batch split the other group's +0 add turns a -0 one-k partial into +0,
// which the epilogue does not reproduce (moex_tail.h1b_target never engages there).
//
// Grid: T * blocks_per_token * SOURCE_LANES CTAs of 128 threads (blocks_per_token = H / 1024; one
// 16-byte vector per thread); the CTA of source lane l takes the slot's sources l, l + L, ...

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "flashinfer/comm/moe_alltoall_lamport.cuh"
#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;
using tvm::ffi::TensorView;

namespace moex
{

constexpr int kVecThreads = 128; // 16-byte vectors per CTA (1024 bf16)
constexpr int kSourceLanes = 4;
constexpr int kMaxRanks = 64;
constexpr int kMaxTopK = 8;
constexpr int kSrcPerRound = 2; // sources per source lane per round (loads in flight)

struct Params
{
    uint8_t const* rows;        // GEMM2 output [P, row_stride] bf16
    int64_t row_stride_bytes;
    void const* weights;        // [ep * T, topk] fp32 or bf16
    int weights_fp32;
    int32_t const* idx;         // [ep * T, topk]
    uint8_t* own_out;           // combine input buffer [ep * T, H] bf16
    uint8_t* ws0;               // rank 0's workspace slice (every rank's slice is mapped here)
    int64_t ws_stride;          // bytes between rank slices
    int64_t combine_offset;     // Lamport combine landing region
    uint64_t* recv_source_mask; // this rank's [T]
    int32_t* counters;          // [>= T], zero between kernels
    uint8_t* dry_out;           // DRY: every row goes here instead
    int ep_size, ep_rank, T, H, topk, blocks_per_token;
    int skip_single;            // kh1b: one-k rows were pushed by the FC2 epilogue; skip them here
    // FULL: this kernel also receives and reduces this rank's tokens (FlashInfer's combine C3, its
    // own device code): output [local_num_tokens, H]; cp carries the combine's addressing.
    uint8_t* output;
    uint8_t const* shared; // FULL: optional [local_num_tokens, H] bf16 shared-expert output added to the result
    int64_t shared_stride_bytes;
    int local_num_tokens;
    flashinfer::moe_alltoall_lamport::CombineParams cp;
};

__device__ __forceinline__ void store_volatile(void* ptr, uint4 v)
{
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 load_vec(void const* ptr)
{
    return *reinterpret_cast<uint4 const*>(ptr);
}

__device__ __forceinline__ uint32_t canon_lanes(uint32_t word)
{
    if ((word & 0xFFFFu) == 0xFFFFu)
        word = (word & 0xFFFF0000u) | 0x7FFFu;
    if ((word >> 16) == 0xFFFFu)
        word = (word & 0x0000FFFFu) | 0x7FFF0000u;
    return word;
}

template <int TOPK>
__device__ __forceinline__ bool one_valid_k(int const (&idx)[TOPK])
{
    int c = 0;
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
        c += idx[k] >= 0 ? 1 : 0;
    return c == 1;
}

__device__ __forceinline__ uint4 canon(uint4 v)
{
    return make_uint4(canon_lanes(v.x), canon_lanes(v.y), canon_lanes(v.z), canon_lanes(v.w));
}

__device__ __forceinline__ void unpack(uint4 v, float (&f)[8])
{
    uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ uint4 pack(float const (&f)[8])
{
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
        w[i] = *reinterpret_cast<uint32_t*>(&h);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int TOPK, int KSPLIT, bool DRY, bool FULL>
__global__ void __launch_bounds__(kVecThreads) finPushKernel(Params p)
{
    // blockIdx.x = (t * blocks_per_token + chunk) * kSourceLanes + lane; lane takes sources lane, lane + L, ...
    int const lane = blockIdx.x % kSourceLanes;
    int const chunk = (blockIdx.x / kSourceLanes) % p.blocks_per_token;
    int const t = blockIdx.x / (kSourceLanes * p.blocks_per_token);
    int const tid = threadIdx.x;
    int const vec = chunk * kVecThreads + tid; // 16-byte vector of the row
    bool const active = vec * 8 < p.H;
    constexpr int kMaxPerLane = kMaxRanks / kSourceLanes;

    __shared__ int s_src[kMaxPerLane];
    __shared__ int s_n;
    __shared__ int s_idx[kMaxPerLane][TOPK];
    __shared__ float s_w[kMaxPerLane][TOPK];

    // The combine kernel waits on this grid's completion; let it become resident now.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    // Prologue (before the wait): the round's routing state was complete before GEMM1 started
    // (the stock finalize reads its permute map before its wait too).
    if (tid < 32)
    {
        // The slot's sources, this rank first when it is one (so lane 0 computes the own row, which
        // the FULL receive phase reads back), then the others in ascending order; lane l keeps the
        // sources at positions l, l + L, ...
        uint64_t const all = p.recv_source_mask[t];
        bool const own = (all >> p.ep_rank) & 1ull;
        uint64_t const mask = all & ~(1ull << p.ep_rank);
        int const first = own ? 1 : 0;
        uint32_t const low = static_cast<uint32_t>(mask), high = static_cast<uint32_t>(mask >> 32);
        uint32_t const below = (1u << tid) - 1u;
        if ((low >> tid) & 1u)
        {
            int const j = first + __popc(low & below);
            if (j % kSourceLanes == lane)
                s_src[j / kSourceLanes] = tid;
        }
        if ((high >> tid) & 1u)
        {
            int const j = first + __popc(low) + __popc(high & below);
            if (j % kSourceLanes == lane)
                s_src[j / kSourceLanes] = 32 + tid;
        }
        if (tid == 0)
        {
            if (own && lane == 0)
                s_src[0] = p.ep_rank;
            int const total = first + __popc(low) + __popc(high);
            s_n = total > lane ? (total - lane + kSourceLanes - 1) / kSourceLanes : 0;
        }
    }
    __syncthreads();
    int const n = s_n;
    for (int i = tid; i < n * TOPK; i += kVecThreads)
    {
        int const j = i / TOPK, k = i % TOPK;
        int64_t const r = static_cast<int64_t>(s_src[j]) * p.T + t;
        s_idx[j][k] = p.idx[r * TOPK + k];
        s_w[j][k] = p.weights_fp32 ? static_cast<float const*>(p.weights)[r * TOPK + k]
                                   : __bfloat162float(static_cast<__nv_bfloat16 const*>(p.weights)[r * TOPK + k]);
    }
    __syncthreads();

    // GEMM2's output.
    asm volatile("griddepcontrol.wait;" ::: "memory");

    if (active)
    {
        int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
        for (int j0 = 0; j0 < n; j0 += kSrcPerRound)
        {
            uint4 v[kSrcPerRound][TOPK];
            bool skip[kSrcPerRound];
#pragma unroll
            for (int q = 0; q < kSrcPerRound; ++q)
            {
                int const j = j0 + q;
                skip[q] = j >= n || (p.skip_single && one_valid_k<TOPK>(s_idx[j]));
            }
            // every load of the round in flight before any FMA
#pragma unroll
            for (int q = 0; q < kSrcPerRound; ++q)
            {
                int const j = j0 + q;
#pragma unroll
                for (int k = 0; k < TOPK; ++k)
                {
                    int const pi = skip[q] ? -1 : s_idx[j][k];
                    if (pi >= 0)
                        v[q][k] = load_vec(p.rows + static_cast<int64_t>(pi) * p.row_stride_bytes + vec * 16);
                }
            }
#pragma unroll
            for (int q = 0; q < kSrcPerRound; ++q)
            {
                int const j = j0 + q;
                if (skip[q])
                    continue;
                float total[8];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    total[e] = 0.f;
#pragma unroll
                for (int g = 0; g < KSPLIT; ++g)
                {
                    float acc[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        acc[e] = 0.f;
#pragma unroll
                    for (int k = g; k < TOPK; k += KSPLIT)
                    {
                        if (s_idx[j][k] < 0)
                            continue;
                        float x[8];
                        unpack(v[q][k], x);
                        float const w = s_w[j][k];
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            acc[e] = __fmaf_rn(w, x[e], acc[e]);
                    }
                    if (g == 0)
                    {
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            total[e] = acc[e];
                    }
                    else
                    {
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            total[e] = __fadd_rn(total[e], acc[e]);
                    }
                }
                uint4 const out = pack(total);
                int const s = s_src[j];
                if constexpr (DRY)
                {
                    *reinterpret_cast<uint4*>(p.dry_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes + vec * 16)
                        = out;
                }
                else if (s == p.ep_rank)
                {
                    *reinterpret_cast<uint4*>(p.own_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes + vec * 16)
                        = out;
                }
                else
                {
                    uint8_t* const dst = p.ws0 + static_cast<int64_t>(s) * p.ws_stride + p.combine_offset
                        + (static_cast<int64_t>(p.ep_rank) * p.T + t) * row_bytes + vec * 16;
                    store_volatile(dst, canon(out));
                }
            }
        }
    }

    if constexpr (FULL)
    {
        // Receive and reduce this rank's token t, chunk `chunk` (FlashInfer's Lamport combine C1 + C3,
        // its own device functions): lane 0's CTA, which also wrote the own row above (same thread,
        // same vector).
#if defined(__CUDA_ARCH__) && MOE_A2A_LAMPORT_COMPILE
        namespace fl = flashinfer::moe_alltoall_lamport;
        constexpr int kNumGroups = (TOPK + 7) / 8;
        __shared__ int s_tsrc[TOPK > 8 ? TOPK : 8];
        __shared__ int s_tn;
        if (lane == 0 && t < p.local_num_tokens)
        {
            if (tid < 32)
                fl::list_target_ranks(p.cp, t, TOPK, s_tsrc, &s_tn);
            __syncthreads();
            bool timed_out = false;
            if (active)
            {
                long long const wait_start = clock64();
                float group_sums[kNumGroups][8];
#pragma unroll
                for (int g = 0; g < kNumGroups; ++g)
                    fl::receive_group(p.cp, t, vec, g, s_tn, s_tsrc, wait_start, timed_out, group_sums[g]);
                uint4 routed = fl::join_groups<kNumGroups>(group_sums, s_tn);
                if (p.shared != nullptr)
                {
                    // the runner's shared + routed add, folded: bf16(float(shared) + float(routed))
                    uint4 const sh = *reinterpret_cast<uint4 const*>(
                        p.shared + static_cast<int64_t>(t) * p.shared_stride_bytes + vec * 16);
                    float a[8], b[8];
                    unpack(routed, a);
                    unpack(sh, b);
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        a[e] = __fadd_rn(b[e], a[e]);
                    routed = pack(a);
                }
                *reinterpret_cast<uint4*>(p.output + (static_cast<int64_t>(t) * p.H) * 2 + vec * 16) = routed;
            }
            if (timed_out)
                fl::report_and_trap(p.cp.round_state, p.ep_rank, "timed out waiting for a peer (moex)");
        }
#else
        __trap();
#endif
    }

    if constexpr (!DRY)
    {
        // Rule 5: the last CTA of slot t clears its mask (every CTA of the slot read it in its
        // prologue, before its arrival here).
        __syncthreads();
        if (tid == 0)
        {
            __threadfence();
            int const prev = atomicAdd(p.counters + t, 1);
            if (prev == p.blocks_per_token * kSourceLanes - 1)
            {
                p.recv_source_mask[t] = 0ull;
                p.counters[t] = 0;
            }
        }
    }
}

template <int TOPK, int KSPLIT>
void launch(Params const& p, bool dry, bool full, bool pdl, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.T * p.blocks_per_token * kSourceLanes);
    cfg.blockDim = dim3(kVecThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = dry ? cudaLaunchKernelEx(&cfg, finPushKernel<TOPK, KSPLIT, true, false>, p)
        : full            ? cudaLaunchKernelEx(&cfg, finPushKernel<TOPK, KSPLIT, false, true>, p)
                          : cudaLaunchKernelEx(&cfg, finPushKernel<TOPK, KSPLIT, false, false>, p);
    TVM_FFI_ICHECK(err == cudaSuccess) << "moex_fin_push launch failed: " << cudaGetErrorString(err);
}

constexpr int kWaveEntriesPerRound = 16; // GEMM2 row loads in flight per thread

template <int TOPK>
__global__ void __launch_bounds__(kVecThreads, 4) finPushWaveKernel(Params p)
{
    // blockIdx.x = t * blocks_per_token + chunk
    int const chunk = blockIdx.x % p.blocks_per_token;
    int const t = blockIdx.x / p.blocks_per_token;
    int const tid = threadIdx.x;
    int const vec = chunk * kVecThreads + tid; // 16-byte vector of the row
    bool const active = vec * 8 < p.H;
    constexpr int kMaxEntries = kMaxRanks * TOPK;
    constexpr unsigned kFull = 0xFFFFFFFFu;

    __shared__ int s_idx[kMaxRanks * TOPK]; // row (s, t)'s permute map, by source rank s
    __shared__ float s_w[kMaxRanks * TOPK];
    __shared__ int s_src[kMaxRanks];        // the slot's sources: own first, then ascending
    __shared__ int s_ent_row[kMaxEntries];  // valid (source, k) entries, k ascending within a source
    __shared__ float s_ent_w[kMaxEntries];
    __shared__ int s_ent_tag[kMaxEntries];  // source rank | 0x100 on the source's last entry
    __shared__ uint64_t s_mask;
    __shared__ int s_ne;
    __shared__ int s_tsrc[TOPK > 8 ? TOPK : 8];
    __shared__ int s_tn;
    __shared__ bool s_last;

    // The combine-side dependents (add3) may launch once every CTA of this grid has started.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    bool const receives = t < p.local_num_tokens;

    // ---- prologue (before the wait): the round's routing state was complete before GEMM1 started.
    // (a) every rank's idx / weight row of slot t: rows of ranks that did not send the slot are read
    //     and ignored (the mask selects), so these loads do not wait for the mask.
    for (int i = tid; i < p.ep_size * TOPK; i += kVecThreads)
    {
        int const s = i / TOPK, k = i % TOPK;
        int64_t const r = static_cast<int64_t>(s) * p.T + t;
        s_idx[i] = p.idx[r * TOPK + k];
        s_w[i] = p.weights_fp32 ? static_cast<float const*>(p.weights)[r * TOPK + k]
                                : __bfloat162float(static_cast<__nv_bfloat16 const*>(p.weights)[r * TOPK + k]);
    }
    if (tid == 32)
        s_mask = p.recv_source_mask[t];
#if defined(__CUDA_ARCH__) && MOE_A2A_LAMPORT_COMPILE
    // (b) C1: the token's target ranks in top-k slot order (warp 0, FlashInfer's code).
    if (tid < 32 && receives)
        flashinfer::moe_alltoall_lamport::list_target_ranks(p.cp, t, TOPK, s_tsrc, &s_tn);
#endif
    __syncthreads();

    // (d) rule 5, counted now: this CTA read the mask above (its value reached shared memory before the
    //     barrier), so it counts; warp 1 resolves the atomic while warp 0 builds the lists below, and
    //     the slot's last CTA clears the mask and re-zeroes the counter at its end (the round close
    //     reads the mask only after this grid).
    if (tid == 32)
        s_last = atomicAdd(p.counters + t, 1) == p.blocks_per_token - 1;

    // (c) warp 0: the source list (own first, then ascending) and the compact entry list.
    if (tid < 32)
    {
        uint64_t const all = s_mask;
        bool const own = (all >> p.ep_rank) & 1ull;
        uint64_t const others = all & ~(1ull << p.ep_rank);
        int const first = own ? 1 : 0;
        uint32_t const low = static_cast<uint32_t>(others), high = static_cast<uint32_t>(others >> 32);
        uint32_t const below = (1u << tid) - 1u;
        if ((low >> tid) & 1u)
            s_src[first + __popc(low & below)] = tid;
        if ((high >> tid) & 1u)
            s_src[first + __popc(low) + __popc(high & below)] = 32 + tid;
        if (tid == 0 && own)
            s_src[0] = p.ep_rank;
        int const n = first + __popc(low) + __popc(high);
        __syncwarp();
        // per source j (lanes take j = lane, lane + 32): its valid k count, at least one entry (a source
        // without a valid k still pushes its zero row)
        int cnt[2], base[2];
        int total = 0;
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            int const j = h * 32 + tid;
            int c = 0;
            if (j < n)
            {
                int const s = s_src[j];
#pragma unroll
                for (int k = 0; k < TOPK; ++k)
                    c += s_idx[s * TOPK + k] >= 0 ? 1 : 0;
                // kh1b: a one-k row was pushed by the FC2 epilogue (no entry); otherwise at least one
                // entry (a source without a valid k still pushes its zero row)
                c = (p.skip_single && c == 1) ? 0 : (c > 0 ? c : 1);
            }
            int x = c; // inclusive warp scan
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                int const y = __shfl_up_sync(kFull, x, o);
                if (tid >= o)
                    x += y;
            }
            cnt[h] = c;
            base[h] = total + x - c;
            total += __shfl_sync(kFull, x, 31);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            int const j = h * 32 + tid;
            if (j < n && cnt[h] > 0)
            {
                int const s = s_src[j];
                int e = base[h];
                int const last = base[h] + cnt[h] - 1;
                bool any = false;
#pragma unroll
                for (int k = 0; k < TOPK; ++k)
                {
                    int const r = s_idx[s * TOPK + k];
                    if (r >= 0)
                    {
                        s_ent_row[e] = r;
                        s_ent_w[e] = s_w[s * TOPK + k];
                        s_ent_tag[e] = s | (e == last ? 0x100 : 0);
                        ++e;
                        any = true;
                    }
                }
                if (!any)
                {
                    s_ent_row[e] = -1;
                    s_ent_w[e] = 0.f;
                    s_ent_tag[e] = s | 0x100;
                }
            }
        }
        if (tid == 0)
            s_ne = total;
    }
    __syncthreads();

    // GEMM2's output.
    asm volatile("griddepcontrol.wait;" ::: "memory");

    // ---- push: every source's partial of this chunk, own first.
    int const num_entries = s_ne;
    if (active)
    {
        int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
            acc[e] = 0.f;
        for (int e0 = 0; e0 < num_entries; e0 += kWaveEntriesPerRound)
        {
            uint4 v[kWaveEntriesPerRound];
            // every load of the round in flight before any FMA
#pragma unroll
            for (int i = 0; i < kWaveEntriesPerRound; ++i)
            {
                int const r = e0 + i < num_entries ? s_ent_row[e0 + i] : -1;
                if (r >= 0)
                    v[i] = load_vec(p.rows + static_cast<int64_t>(r) * p.row_stride_bytes + vec * 16);
            }
#pragma unroll
            for (int i = 0; i < kWaveEntriesPerRound; ++i)
            {
                int const e = e0 + i;
                if (e < num_entries)
                {
                    if (s_ent_row[e] >= 0)
                    {
                        float x[8];
                        unpack(v[i], x);
                        float const w = s_ent_w[e];
#pragma unroll
                        for (int el = 0; el < 8; ++el)
                            acc[el] = __fmaf_rn(w, x[el], acc[el]);
                    }
                    int const tag = s_ent_tag[e];
                    if (tag & 0x100)
                    {
                        uint4 const out = pack(acc);
                        int const s = tag & 0xFF;
                        if (s == p.ep_rank)
                        {
                            *reinterpret_cast<uint4*>(
                                p.own_out + (static_cast<int64_t>(s) * p.T + t) * row_bytes + vec * 16)
                                = out;
                        }
                        else
                        {
                            uint8_t* const dst = p.ws0 + static_cast<int64_t>(s) * p.ws_stride + p.combine_offset
                                + (static_cast<int64_t>(p.ep_rank) * p.T + t) * row_bytes + vec * 16;
                            store_volatile(dst, canon(out));
                        }
#pragma unroll
                        for (int el = 0; el < 8; ++el)
                            acc[el] = 0.f;
                    }
                }
            }
        }
    }

    // ---- receive and reduce this rank's token t, chunk `chunk` (FlashInfer's Lamport combine C3, its
    // own device functions, as the FULL kernel). The own partial it reads was written above by this
    // thread (same vector).
#if defined(__CUDA_ARCH__) && MOE_A2A_LAMPORT_COMPILE
    namespace fl = flashinfer::moe_alltoall_lamport;
    constexpr int kNumGroups = (TOPK + 7) / 8;
    if (receives)
    {
        bool timed_out = false;
        if (active)
        {
            long long const wait_start = clock64();
            float group_sums[kNumGroups][8];
#pragma unroll
            for (int g = 0; g < kNumGroups; ++g)
                fl::receive_group(p.cp, t, vec, g, s_tn, s_tsrc, wait_start, timed_out, group_sums[g]);
            uint4 routed = fl::join_groups<kNumGroups>(group_sums, s_tn);
            if (p.shared != nullptr)
            {
                // the runner's shared + routed add, folded: bf16(float(shared) + float(routed))
                uint4 const sh = *reinterpret_cast<uint4 const*>(
                    p.shared + static_cast<int64_t>(t) * p.shared_stride_bytes + vec * 16);
                float a[8], b[8];
                unpack(routed, a);
                unpack(sh, b);
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    a[e] = __fadd_rn(b[e], a[e]);
                routed = pack(a);
            }
            *reinterpret_cast<uint4*>(p.output + (static_cast<int64_t>(t) * p.H) * 2 + vec * 16) = routed;
        }
        if (timed_out)
            fl::report_and_trap(p.cp.round_state, p.ep_rank, "timed out waiting for a peer (moex a1w)");
    }
#else
    __trap();
#endif
    if (tid == 32 && s_last)
    { // (d), the slot's last CTA
        p.recv_source_mask[t] = 0ull;
        p.counters[t] = 0;
    }
}

template <int TOPK>
void launch_wave(Params const& p, bool pdl, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.T * p.blocks_per_token);
    cfg.blockDim = dim3(kVecThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, finPushWaveKernel<TOPK>, p);
    TVM_FFI_ICHECK(err == cudaSuccess) << "moex_fin_push_wave launch failed: " << cudaGetErrorString(err);
}

} // namespace moex

// rows [P, >=H] bf16; weights [ep*T, topk] fp32|bf16; idx [ep*T, topk] int32; own_out [ep*T, H]
// bf16 (combine input buffer); workspace [ep, slice] uint8 (MNNVL, every slice mapped);
// counters int32 [>= T]; dry_out [ep*T, H] bf16 (used when dry).
void moex_fin_push(TensorView rows, TensorView weights, TensorView idx, TensorView own_out, TensorView workspace,
    int64_t combine_offset, int64_t mask_offset, TensorView counters, int64_t ep_rank, int64_t ep_size,
    int64_t tokens_per_rank, int64_t ksplit, TensorView dry_out, bool dry, bool pdl, TensorView output,
    int64_t local_num_tokens, bool full, int64_t state_offset, int64_t topk_target_ranks_offset, int64_t timeout_cycles,
    Optional<TensorView> shared, bool skip_single)
{
    CHECK_CUDA(rows);
    CHECK_INPUT(idx);
    CHECK_INPUT(weights);
    CHECK_INPUT(own_out);
    CHECK_INPUT(counters);
    TVM_FFI_ICHECK(rows.dtype() == dl_bfloat16 && own_out.dtype() == dl_bfloat16);
    TVM_FFI_ICHECK(idx.dtype() == dl_int32 && counters.dtype() == dl_int32);
    TVM_FFI_ICHECK(weights.dtype() == dl_float32 || weights.dtype() == dl_bfloat16);
    TVM_FFI_ICHECK(rows.stride(1) == 1) << "GEMM2 rows must be row-major";
    int64_t const H = own_out.size(1);
    int64_t const topk = idx.size(1);
    TVM_FFI_ICHECK(H % 1024 == 0 && rows.size(1) >= H);
    TVM_FFI_ICHECK(ep_size > 0 && ep_size <= moex::kMaxRanks && ep_rank >= 0 && ep_rank < ep_size);
    TVM_FFI_ICHECK(idx.size(0) == ep_size * tokens_per_rank && own_out.size(0) == idx.size(0));
    TVM_FFI_ICHECK(counters.size(0) >= tokens_per_rank);
    TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == ep_size);

    moex::Params p{};
    p.rows = static_cast<uint8_t const*>(rows.data_ptr());
    p.row_stride_bytes = rows.stride(0) * 2;
    p.weights = weights.data_ptr();
    p.weights_fp32 = weights.dtype() == dl_float32;
    p.idx = static_cast<int32_t const*>(idx.data_ptr());
    p.own_out = static_cast<uint8_t*>(own_out.data_ptr());
    p.ws0 = static_cast<uint8_t*>(workspace.data_ptr());
    p.ws_stride = workspace.stride(0);
    p.combine_offset = combine_offset;
    p.recv_source_mask = reinterpret_cast<uint64_t*>(
        static_cast<uint8_t*>(workspace.data_ptr()) + ep_rank * workspace.stride(0) + mask_offset);
    p.counters = static_cast<int32_t*>(counters.data_ptr());
    p.dry_out = static_cast<uint8_t*>(dry_out.data_ptr());
    p.ep_size = static_cast<int>(ep_size);
    p.ep_rank = static_cast<int>(ep_rank);
    p.T = static_cast<int>(tokens_per_rank);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(topk);
    p.blocks_per_token = static_cast<int>(H / 1024);
    p.skip_single = skip_single ? 1 : 0;
    TVM_FFI_ICHECK(!(skip_single && dry)) << "moex: skip_single (kh1b) and dry are exclusive";
    p.output = static_cast<uint8_t*>(output.data_ptr());
    p.local_num_tokens = static_cast<int>(local_num_tokens);
    p.shared = nullptr;
    if (shared.has_value())
    {
        TensorView const& sh = shared.value();
        TVM_FFI_ICHECK(full && sh.dtype() == dl_bfloat16 && sh.ndim() == 2 && sh.size(0) >= local_num_tokens
            && sh.size(1) == own_out.size(1) && sh.stride(1) == 1)
            << "moex: shared must be a [>= local_num_tokens, H] bf16 row-major tensor (FULL only)";
        p.shared = static_cast<uint8_t const*>(sh.data_ptr());
        p.shared_stride_bytes = sh.stride(0) * 2;
    }
    if (full)
    {
        TVM_FFI_ICHECK(output.dtype() == dl_bfloat16 && output.ndim() == 2 && output.size(0) == local_num_tokens
            && output.size(1) == H && output.stride(1) == 1 && output.stride(0) == H)
            << "moex FULL: output must be a contiguous [local_num_tokens, H] bf16 tensor";
        TVM_FFI_ICHECK(local_num_tokens <= tokens_per_rank);
        namespace fl = flashinfer::moe_alltoall_lamport;
        fl::CombineParams& cp = p.cp;
        for (int r = 0; r < ep_size; ++r)
            cp.rank_workspaces[r] = p.ws0 + r * p.ws_stride;
        cp.landing.combine_offset = combine_offset;
        cp.expert_output = p.own_out;
        cp.output = p.output;
        uint8_t* const mine = p.ws0 + ep_rank * p.ws_stride;
        cp.topk_target_ranks = reinterpret_cast<int32_t const*>(mine + topk_target_ranks_offset);
        cp.recv_source_mask = p.recv_source_mask;
        cp.round_state = reinterpret_cast<int32_t*>(mine + state_offset);
        cp.ep_size = p.ep_size;
        cp.ep_rank = p.ep_rank;
        cp.top_k = static_cast<int>(topk);
        cp.local_num_tokens = p.local_num_tokens;
        cp.max_tokens_per_rank = p.T;
        cp.hidden_size = p.H;
        cp.row_vectors = p.H / 8;
        cp.blocks_per_token = p.blocks_per_token;
        cp.active_rank_mask = ~0ull;
        cp.timeout_cycles = timeout_cycles;
    }
    cudaStream_t stream = get_current_stream();
    bool const ks2 = ksplit > 1;
    switch (topk)
    {
    case 8: ks2 ? moex::launch<8, 2>(p, dry, full, pdl, stream) : moex::launch<8, 1>(p, dry, full, pdl, stream); break;
    case 6: ks2 ? moex::launch<6, 2>(p, dry, full, pdl, stream) : moex::launch<6, 1>(p, dry, full, pdl, stream); break;
    case 4: moex::launch<4, 1>(p, dry, full, pdl, stream); break;
    case 2: moex::launch<2, 1>(p, dry, full, pdl, stream); break;
    case 1: moex::launch<1, 1>(p, dry, full, pdl, stream); break;
    default: TVM_FFI_ICHECK(false) << "moex_fin_push: unsupported top_k " << topk;
    }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(moex_fin_push, moex_fin_push);

// kcomb a1w (glm53/kcomb 01df07d65dfe, 13/13 exact vs a1f), with kh1b's skip_single: the a1f FULL
// kernel's work in one resident wave (one CTA per (token slot, chunk), every source of the slot).
void moex_fin_push_wave(TensorView rows, TensorView weights, TensorView idx, TensorView own_out, TensorView workspace,
    int64_t combine_offset, int64_t mask_offset, TensorView counters, int64_t ep_rank, int64_t ep_size,
    int64_t tokens_per_rank, int64_t ksplit, bool pdl, TensorView output, int64_t local_num_tokens,
    int64_t state_offset, int64_t topk_target_ranks_offset, int64_t timeout_cycles, Optional<TensorView> shared,
    bool skip_single)
{
    CHECK_CUDA(rows);
    CHECK_INPUT(idx);
    CHECK_INPUT(weights);
    CHECK_INPUT(own_out);
    CHECK_INPUT(counters);
    TVM_FFI_ICHECK(rows.dtype() == dl_bfloat16 && own_out.dtype() == dl_bfloat16);
    TVM_FFI_ICHECK(idx.dtype() == dl_int32 && counters.dtype() == dl_int32);
    TVM_FFI_ICHECK(weights.dtype() == dl_float32 || weights.dtype() == dl_bfloat16);
    TVM_FFI_ICHECK(rows.stride(1) == 1) << "GEMM2 rows must be row-major";
    TVM_FFI_ICHECK(ksplit == 1) << "moex a1w: k-split finalize order (tiny calls) is not supported";
    int64_t const H = own_out.size(1);
    int64_t const topk = idx.size(1);
    TVM_FFI_ICHECK(H % 1024 == 0 && rows.size(1) >= H);
    TVM_FFI_ICHECK(ep_size > 0 && ep_size <= moex::kMaxRanks && ep_rank >= 0 && ep_rank < ep_size);
    TVM_FFI_ICHECK(idx.size(0) == ep_size * tokens_per_rank && own_out.size(0) == idx.size(0));
    TVM_FFI_ICHECK(counters.size(0) >= tokens_per_rank);
    TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == ep_size);
    TVM_FFI_ICHECK(output.dtype() == dl_bfloat16 && output.ndim() == 2 && output.size(0) == local_num_tokens
        && output.size(1) == H && output.stride(1) == 1 && output.stride(0) == H)
        << "moex a1w: output must be a contiguous [local_num_tokens, H] bf16 tensor";
    TVM_FFI_ICHECK(local_num_tokens <= tokens_per_rank);
    int sms = 0;
    {
        int dev = 0;
        TVM_FFI_ICHECK(cudaGetDevice(&dev) == cudaSuccess);
        TVM_FFI_ICHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
    }
    // One resident wave is what makes the receive spin safe: every CTA pushes before it polls, and
    // every CTA must be resident (the kernel uses <= 128 registers x 128 threads: >= 4 per SM).
    TVM_FFI_ICHECK(tokens_per_rank * (H / 1024) <= 4 * static_cast<int64_t>(sms))
        << "moex a1w: grid " << tokens_per_rank * (H / 1024) << " exceeds 4 CTAs per SM (" << sms << " SMs)";

    moex::Params p{};
    p.rows = static_cast<uint8_t const*>(rows.data_ptr());
    p.row_stride_bytes = rows.stride(0) * 2;
    p.weights = weights.data_ptr();
    p.weights_fp32 = weights.dtype() == dl_float32;
    p.idx = static_cast<int32_t const*>(idx.data_ptr());
    p.own_out = static_cast<uint8_t*>(own_out.data_ptr());
    p.ws0 = static_cast<uint8_t*>(workspace.data_ptr());
    p.ws_stride = workspace.stride(0);
    p.combine_offset = combine_offset;
    p.recv_source_mask = reinterpret_cast<uint64_t*>(
        static_cast<uint8_t*>(workspace.data_ptr()) + ep_rank * workspace.stride(0) + mask_offset);
    p.counters = static_cast<int32_t*>(counters.data_ptr());
    p.dry_out = nullptr;
    p.ep_size = static_cast<int>(ep_size);
    p.ep_rank = static_cast<int>(ep_rank);
    p.T = static_cast<int>(tokens_per_rank);
    p.H = static_cast<int>(H);
    p.topk = static_cast<int>(topk);
    p.blocks_per_token = static_cast<int>(H / 1024);
    p.skip_single = skip_single ? 1 : 0;
    p.output = static_cast<uint8_t*>(output.data_ptr());
    p.local_num_tokens = static_cast<int>(local_num_tokens);
    p.shared = nullptr;
    if (shared.has_value())
    {
        TensorView const& sh = shared.value();
        TVM_FFI_ICHECK(sh.dtype() == dl_bfloat16 && sh.ndim() == 2 && sh.size(0) >= local_num_tokens
            && sh.size(1) == own_out.size(1) && sh.stride(1) == 1)
            << "moex a1w: shared must be a [>= local_num_tokens, H] bf16 row-major tensor";
        p.shared = static_cast<uint8_t const*>(sh.data_ptr());
        p.shared_stride_bytes = sh.stride(0) * 2;
    }
    {
        namespace fl = flashinfer::moe_alltoall_lamport;
        fl::CombineParams& cp = p.cp;
        for (int r = 0; r < ep_size; ++r)
            cp.rank_workspaces[r] = p.ws0 + r * p.ws_stride;
        cp.landing.combine_offset = combine_offset;
        cp.expert_output = p.own_out;
        cp.output = p.output;
        uint8_t* const mine = p.ws0 + ep_rank * p.ws_stride;
        cp.topk_target_ranks = reinterpret_cast<int32_t const*>(mine + topk_target_ranks_offset);
        cp.recv_source_mask = p.recv_source_mask;
        cp.round_state = reinterpret_cast<int32_t*>(mine + state_offset);
        cp.ep_size = p.ep_size;
        cp.ep_rank = p.ep_rank;
        cp.top_k = static_cast<int>(topk);
        cp.local_num_tokens = p.local_num_tokens;
        cp.max_tokens_per_rank = p.T;
        cp.hidden_size = p.H;
        cp.row_vectors = p.H / 8;
        cp.blocks_per_token = p.blocks_per_token;
        cp.active_rank_mask = ~0ull;
        cp.timeout_cycles = timeout_cycles;
    }
    cudaStream_t stream = get_current_stream();
    switch (topk)
    {
    case 8: moex::launch_wave<8>(p, pdl, stream); break;
    case 6: moex::launch_wave<6>(p, pdl, stream); break;
    case 4: moex::launch_wave<4>(p, pdl, stream); break;
    case 2: moex::launch_wave<2>(p, pdl, stream); break;
    case 1: moex::launch_wave<1>(p, pdl, stream); break;
    default: TVM_FFI_ICHECK(false) << "moex_fin_push_wave: unsupported top_k " << topk;
    }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(moex_fin_push_wave, moex_fin_push_wave);
