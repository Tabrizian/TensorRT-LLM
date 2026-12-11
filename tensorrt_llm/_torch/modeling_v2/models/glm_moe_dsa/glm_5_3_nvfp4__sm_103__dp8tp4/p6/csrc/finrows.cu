// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// P6 combine B ("rows", vprof/moe2/track2/TRACK2.md 5c1 / 7): the P6 chain's finalize + combine with the base
// (MegaMoE + row-slice tail) rounding points. Replaces moex_tail's finPush (FULL) when _P6_COMBINE = "rows".
//
// finPush sums each receive row's local top-k entries in FP32 and rounds that partial to BF16 before it crosses NVLink;
// its receiver then adds the token's 5-8 partials and rounds again: one more BF16 rounding than the base, 1.41x its
// RMS rounding error. The base delivers every (token, k) FC2 row unweighted in BF16 to the token's rank, and the
// row-slice tail (TopkReduceAddRMSNormKernel) sums w_k * row_k with one FP32 FMA per k in ascending k from +0 and
// rounds once. finRows does what the base does:
//   PUSH  every receive row (s, t) sends each of its local entries' GEMM2 row (unweighted BF16, as GEMM2 wrote it) to
//         source s's landing row t * TOPK + k, k = the entry's top-k slot in s's routing (the permute map's column).
//   RECV  lane 0's CTAs of slot t poll this rank's token t rows k with ids[t][k] in [0, num_experts) (all in flight),
//         re-arm them, and sum w[t][k] * row with fma.rn.f32 (no flush to zero, as the CuTe DSL tail's fma.rn.f32x2)
//         over k = 0..TOPK-1 from +0, an invalid k adding fma(0, 0, acc) as the tail does; one round to BF16.
// For the same GEMM2 rows and routing weights the routed row is the base tail's TopkReduce bit for bit; the P6 tail
// then runs at top-k 1 with weight 1 (an exact pass) and adds the shared expert and the residual as the base tail does.
//
// Lamport protocol (FlashInfer moe_alltoall_lamport.cuh; moex_tail.cu rules 3 and 5):
//  - Rows: FlashInfer's combine landing region of every rank's workspace slice (LAMPORT_COMBINE_LANDING_OFFSET), armed
//    with 0xFFFFFFFF words at init, holds ep * max_tokens rows; finRows uses rows t * TOPK + k (T * TOPK <= those rows,
//    checked at launch: T <= 256 at EP32). finPush and
//    FlashInfer's own combine (rows src * T + t) never run on an engine whose P6 runs finRows; both protocols leave
//    every row armed after each round, so even a mix would only need each round to complete.
//  - Payload domain: a sender stores canonicalized 16-byte vectors with st.volatile (each bf16 lane 0xFFFF becomes
//  0x7FFF;
//    only NaN payloads change, and the FMA returns the canonical NaN for either), so no landed 32-bit word equals the
//    sentinel. 32-bit stores are single-copy atomic: a torn vector still shows a sentinel word until it is complete.
//  - Writers: row t * TOPK + k of rank s is written once per round, by the rank owning expert ids_s[t][k], only after
//    that rank received s's round dispatch of token t, which s sent after its previous round's receive re-armed the
//    row.
//  - Reader / reset: the receiving thread is the row vector's only reader and re-arms it after reading all of its rows.
//  - Rule 5: the last CTA of slot t clears recv_source_mask[t] (frecv's next dispatch expects it clear).
//  - Progress: lane 0 of slot t takes this rank's own source first (as finPush), so its receive never waits on another
//  CTA
//    of this grid on this GPU, only on other GPUs' grids. Those need their push CTAs resident: T * blocks_per_token * 4
//    CTAs of 128 threads (336 at T 14, the engine's B8), finPush's grid and residency assumption.
//
// Grid: T * blocks_per_token * kLanes CTAs of 128 threads (blocks_per_token = H / 1024, one 16-byte vector per thread);
// the CTA of source lane l takes the slot's sources l, l + kLanes, ... (finPush's grid and prologue). Phases: 3 in the
// engine; the lab runs PUSH (1) and RECV (2) as separate launches to test late pushes and late readers.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#include "tvm_ffi_utils.h"

using tvm::ffi::TensorView;

namespace finrows
{

constexpr int kThreads = 128;
constexpr int kLanes = 4;
constexpr int kMaxRanks = 64;
constexpr int kMaxTopK = 8;
constexpr uint32_t kSentinel = 0xFFFFFFFFu;

struct Params
{
    uint8_t const* rows;        // GEMM2 output [P, row_stride] bf16 (unweighted)
    int64_t row_stride_bytes;
    int32_t const* idx;         // [ep * T, TOPK] permuted row of (receive row s * T + t, k); -1: not on this rank
    uint8_t* ws0;               // rank 0's workspace slice (every rank's slice mapped here)
    int64_t ws_stride;          // bytes between rank slices
    int64_t landing_offset;     // the combine landing region in a slice
    uint64_t* recv_source_mask; // this rank's [T]
    int32_t* counters;          // [>= T], zero between kernels
    int32_t const* own_ids;     // [n, TOPK] this rank's tokens' experts
    float const* own_w;         // [n, TOPK] their routing weights
    uint8_t* output;            // [n, H] bf16
    int ep_size, ep_rank, T, H, blocks_per_token, num_experts, n_local;
    long long timeout_cycles;
};

__device__ __forceinline__ void store_volatile(void* ptr, uint4 v)
{
    asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 load_volatile(void const* ptr)
{
    uint4 v;
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

// fma.rn.f32 without .ftz: the module builds with fast math, where __fmaf_rn would flush subnormals.
__device__ __forceinline__ float fma_rn(float a, float b, float c)
{
    float d;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}

__device__ __forceinline__ uint32_t canon_lanes(uint32_t word)
{
    if ((word & 0xFFFFu) == 0xFFFFu)
        word = (word & 0xFFFF0000u) | 0x7FFFu;
    if ((word >> 16) == 0xFFFFu)
        word = (word & 0x0000FFFFu) | 0x7FFF0000u;
    return word;
}

__device__ __forceinline__ uint4 canon(uint4 v)
{
    return make_uint4(canon_lanes(v.x), canon_lanes(v.y), canon_lanes(v.z), canon_lanes(v.w));
}

__device__ __forceinline__ bool landed(uint4 v)
{
    return v.x != kSentinel && v.y != kSentinel && v.z != kSentinel && v.w != kSentinel;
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

// cvt.rn.bf16x2.f32 (round to nearest even), as the CuTe DSL tail's Float32 -> BFloat16 conversion.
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

template <int TOPK, int PHASES>
__global__ void __launch_bounds__(kThreads) finRowsKernel(Params p)
{
    constexpr bool kPush = (PHASES & 1) != 0;
    constexpr bool kRecv = (PHASES & 2) != 0;
    int const lane = blockIdx.x % kLanes;
    int const chunk = (blockIdx.x / kLanes) % p.blocks_per_token;
    int const t = blockIdx.x / (kLanes * p.blocks_per_token);
    int const tid = threadIdx.x;
    int const vec = chunk * kThreads + tid; // 16-byte vector of the row
    bool const active = vec * 8 < p.H;
    int64_t const row_bytes = static_cast<int64_t>(p.H) * 2;
    constexpr int kMaxPerLane = kMaxRanks / kLanes;

    // The tail waits on this grid's completion; let it become resident now.
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

    if constexpr (kPush)
    {
        __shared__ int s_src[kMaxPerLane];
        __shared__ int s_n;
        __shared__ int s_idx[kMaxPerLane][TOPK];
        // Prologue before the wait, as finPush's: the round's routing state (mask, permute map) was written by the
        // dispatch, which completed before GEMM1 started. Slot sources: this rank first when it is one (lane 0, so the
        // receive below reads its own rows from its own stores), then the others in ascending order; lane l keeps the
        // sources at positions l, l + kLanes, ...
        if (tid < 32)
        {
            uint64_t const all = p.recv_source_mask[t];
            bool const own = (all >> p.ep_rank) & 1ull;
            uint64_t const mask = all & ~(1ull << p.ep_rank);
            int const first = own ? 1 : 0;
            uint32_t const low = static_cast<uint32_t>(mask), high = static_cast<uint32_t>(mask >> 32);
            uint32_t const below = (1u << tid) - 1u;
            if ((low >> tid) & 1u)
            {
                int const j = first + __popc(low & below);
                if (j % kLanes == lane)
                    s_src[j / kLanes] = tid;
            }
            if ((high >> tid) & 1u)
            {
                int const j = first + __popc(low) + __popc(high & below);
                if (j % kLanes == lane)
                    s_src[j / kLanes] = 32 + tid;
            }
            if (tid == 0)
            {
                if (own && lane == 0)
                    s_src[0] = p.ep_rank;
                int const total = first + __popc(low) + __popc(high);
                s_n = total > lane ? (total - lane + kLanes - 1) / kLanes : 0;
            }
        }
        __syncthreads();
        int const n = s_n;
        for (int i = tid; i < n * TOPK; i += kThreads)
        {
            int const j = i / TOPK, k = i % TOPK;
            s_idx[j][k] = p.idx[(static_cast<int64_t>(s_src[j]) * p.T + t) * TOPK + k];
        }
        __syncthreads();

        // GEMM2's output.
        asm volatile("griddepcontrol.wait;" ::: "memory");

        if (active)
        {
            for (int j = 0; j < n; ++j)
            {
                uint8_t* const slot = p.ws0 + static_cast<int64_t>(s_src[j]) * p.ws_stride + p.landing_offset
                    + static_cast<int64_t>(t) * TOPK * row_bytes + vec * 16;
                uint4 v[TOPK];
#pragma unroll
                for (int k = 0; k < TOPK; ++k)
                { // every load of the source in flight before its stores
                    int const pi = s_idx[j][k];
                    if (pi >= 0)
                        v[k] = *reinterpret_cast<uint4 const*>(
                            p.rows + static_cast<int64_t>(pi) * p.row_stride_bytes + vec * 16);
                }
#pragma unroll
                for (int k = 0; k < TOPK; ++k)
                    if (s_idx[j][k] >= 0)
                        store_volatile(slot + k * row_bytes, canon(v[k]));
            }
        }
    }
    else
    {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }

    if constexpr (kRecv)
    {
        if (lane == 0 && t < p.n_local && active)
        {
            uint8_t* const mine = p.ws0 + static_cast<int64_t>(p.ep_rank) * p.ws_stride + p.landing_offset
                + static_cast<int64_t>(t) * TOPK * row_bytes + vec * 16;
            float w[TOPK];
            uint32_t valid = 0;
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
            {
                int const id = p.own_ids[static_cast<int64_t>(t) * TOPK + k];
                w[k] = p.own_w[static_cast<int64_t>(t) * TOPK + k];
                if (id >= 0 && id < p.num_experts)
                    valid |= 1u << k;
            }
            uint4 v[TOPK];
            uint32_t pending = valid;
            long long const start = clock64();
            while (true)
            {
#pragma unroll
                for (int k = 0; k < TOPK; ++k)
                {
                    if ((pending >> k) & 1u)
                    {
                        v[k] = load_volatile(mine + k * row_bytes);
                        if (landed(v[k]))
                            pending &= ~(1u << k);
                    }
                }
                if (!pending)
                    break;
                if (clock64() - start > p.timeout_cycles)
                {
                    printf("P6 finRows: rank %d token %d timed out waiting for its rows (pending mask 0x%x)\n",
                        p.ep_rank, t, pending);
                    __trap();
                }
            }
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
                if ((valid >> k) & 1u)
                    store_volatile(mine + k * row_bytes, make_uint4(kSentinel, kSentinel, kSentinel, kSentinel));
            // The base tail's TopkReduce: acc = fma(term_k, w_k, acc) for k = 0..TOPK-1 from +0, an invalid k as
            // fma(0, 0, acc); one round to bf16.
            float acc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e)
                acc[e] = 0.f;
#pragma unroll
            for (int k = 0; k < TOPK; ++k)
            {
                bool const ok = (valid >> k) & 1u;
                float x[8];
                if (ok)
                {
                    unpack(v[k], x);
                }
                else
                {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        x[e] = 0.f;
                }
                float const wk = ok ? w[k] : 0.f;
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    acc[e] = fma_rn(x[e], wk, acc[e]);
            }
            *reinterpret_cast<uint4*>(p.output + static_cast<int64_t>(t) * row_bytes + vec * 16) = pack(acc);
        }
    }

    if constexpr (kPush)
    {
        // Rule 5: the last CTA of slot t clears its mask (every CTA of the slot read it in its prologue).
        __syncthreads();
        if (tid == 0)
        {
            __threadfence();
            int const prev = atomicAdd(p.counters + t, 1);
            if (prev == p.blocks_per_token * kLanes - 1)
            {
                p.recv_source_mask[t] = 0ull;
                p.counters[t] = 0;
            }
        }
    }
}

template <int TOPK>
void launch(Params const& p, int phases, bool pdl, cudaStream_t stream)
{
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(static_cast<unsigned>(p.T * p.blocks_per_token * kLanes));
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaError_t err = phases == 3 ? cudaLaunchKernelEx(&cfg, finRowsKernel<TOPK, 3>, p)
        : phases == 1             ? cudaLaunchKernelEx(&cfg, finRowsKernel<TOPK, 1>, p)
                                  : cudaLaunchKernelEx(&cfg, finRowsKernel<TOPK, 2>, p);
    TVM_FFI_ICHECK(err == cudaSuccess) << "p6_fin_rows launch failed: " << cudaGetErrorString(err);
}

} // namespace finrows

// rows [P, >= H] bf16 (GEMM2, row-major); idx [ep * T, topk] int32 (the permute map); workspace [ep, slice] uint8
// (FlashInfer's, every slice mapped); landing_offset / landing_rows: its combine landing region (ep * max_tokens rows
// of H bf16); mask_offset: recv_source_mask in a slice; counters int32 [>= T]; own_ids [n, topk] int32; own_w [n, topk]
// fp32; output [n, H] bf16; phases 1 push, 2 receive, 3 both (the engine).
void p6_fin_rows(TensorView rows, TensorView idx, TensorView workspace, int64_t landing_offset, int64_t landing_rows,
    int64_t mask_offset, TensorView counters, TensorView own_ids, TensorView own_w, TensorView output, int64_t ep_rank,
    int64_t ep_size, int64_t tokens_per_rank, int64_t num_experts, int64_t timeout_cycles, int64_t phases, bool pdl)
{
    CHECK_CUDA(rows);
    CHECK_INPUT(idx);
    CHECK_INPUT(counters);
    CHECK_INPUT(own_ids);
    CHECK_INPUT(own_w);
    TVM_FFI_ICHECK(rows.dtype() == dl_bfloat16 && output.dtype() == dl_bfloat16);
    TVM_FFI_ICHECK(idx.dtype() == dl_int32 && own_ids.dtype() == dl_int32 && counters.dtype() == dl_int32);
    TVM_FFI_ICHECK(own_w.dtype() == dl_float32) << "p6_fin_rows: the routing weights must be fp32 (the base tail's)";
    TVM_FFI_ICHECK(rows.stride(1) == 1) << "GEMM2 rows must be row-major";
    TVM_FFI_ICHECK(phases >= 1 && phases <= 3);
    int64_t const H = output.size(1);
    int64_t const topk = idx.size(1);
    TVM_FFI_ICHECK(H % 1024 == 0 && rows.size(1) >= H);
    TVM_FFI_ICHECK(topk <= finrows::kMaxTopK);
    TVM_FFI_ICHECK(ep_size > 0 && ep_size <= finrows::kMaxRanks && ep_rank >= 0 && ep_rank < ep_size);
    TVM_FFI_ICHECK(tokens_per_rank > 0 && idx.size(0) == ep_size * tokens_per_rank);
    TVM_FFI_ICHECK(workspace.ndim() == 2 && workspace.size(0) == ep_size);
    TVM_FFI_ICHECK(tokens_per_rank * topk <= landing_rows && landing_offset >= 0
        && landing_offset + landing_rows * H * 2 <= workspace.size(1))
        << "p6_fin_rows: " << tokens_per_rank << " x " << topk << " landing rows past the region's " << landing_rows;
    TVM_FFI_ICHECK(own_ids.ndim() == 2 && own_ids.size(1) == topk && own_w.ndim() == 2 && own_w.size(1) == topk
        && own_ids.size(0) == output.size(0) && own_w.size(0) == output.size(0));
    TVM_FFI_ICHECK(output.ndim() == 2 && output.size(0) <= tokens_per_rank && output.stride(1) == 1
        && (output.size(0) == 0 || output.stride(0) == H));
    TVM_FFI_ICHECK(counters.size(0) >= tokens_per_rank);
    finrows::Params p{};
    p.rows = static_cast<uint8_t const*>(rows.data_ptr());
    p.row_stride_bytes = rows.stride(0) * 2;
    p.idx = static_cast<int32_t const*>(idx.data_ptr());
    p.ws0 = static_cast<uint8_t*>(workspace.data_ptr());
    p.ws_stride = workspace.stride(0);
    p.landing_offset = landing_offset;
    p.recv_source_mask = reinterpret_cast<uint64_t*>(
        static_cast<uint8_t*>(workspace.data_ptr()) + ep_rank * workspace.stride(0) + mask_offset);
    p.counters = static_cast<int32_t*>(counters.data_ptr());
    p.own_ids = static_cast<int32_t const*>(own_ids.data_ptr());
    p.own_w = static_cast<float const*>(own_w.data_ptr());
    p.output = static_cast<uint8_t*>(output.data_ptr());
    p.ep_size = static_cast<int>(ep_size);
    p.ep_rank = static_cast<int>(ep_rank);
    p.T = static_cast<int>(tokens_per_rank);
    p.H = static_cast<int>(H);
    p.blocks_per_token = static_cast<int>(H / 1024);
    p.num_experts = static_cast<int>(num_experts);
    p.n_local = static_cast<int>(output.size(0));
    p.timeout_cycles = timeout_cycles;
    cudaStream_t const stream = get_current_stream();
    int const ph = static_cast<int>(phases);
    switch (topk)
    {
    case 8: finrows::launch<8>(p, ph, pdl, stream); break;
    case 6: finrows::launch<6>(p, ph, pdl, stream); break;
    case 4: finrows::launch<4>(p, ph, pdl, stream); break;
    default: TVM_FFI_ICHECK(false) << "p6_fin_rows: unsupported top_k " << topk;
    }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(p6_fin_rows, p6_fin_rows);
