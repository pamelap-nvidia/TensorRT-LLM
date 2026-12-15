/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The target's TMA prompt attention (see contextFmhaSm120Tma.h): e4m3 Q and paged e4m3 KV cache (32-token pages,
// [block][2 heads][32 tokens][256]), 12 query heads over 2 KV heads (this rank's half at TP2), head size 256, causal
// over the cached prefix, BF16 output.
//
// One CTA = 128 query rows of one query head: 8 compute warps (16 rows each, two warpgroups at 240 registers) and one
// loader warpgroup (24 registers, setmaxnreg) whose warp 8 streams Q and K and warp 9 streams V, in 64-key tiles (two
// 32-token pages, 2 stages each) with TMA (128B swizzle) and full / empty mbarriers. Each compute warp
// software-pipelines its tiles: iteration t computes S(t+1) = Q K(t+1)^T while it takes the softmax of S(t), then
// O += P(t) V(t); the masked (diagonal) tiles run in a separate tail loop. QK^T and PV run on mma.m16n8k32 e4m3 with
// FP32 accumulators; V is read untransposed with ldmatrix.m16n16.trans.b8. The softmax is base 2 with the running row
// max; P is stored as e4m3 of 2^(s*scale*log2e - max + 8) (256 x p), the row sum is taken over the unquantized values.
//
// Key order inside a 32-key half (so that S accumulators become the PV A operand in registers, and both the K and V
// ldmatrix are bank-conflict free under the 128B swizzle): S n-tile jj (0..3) column c holds key
// 16*(jj>>1) + kappa(jj&1, c), kappa(0,c) = c, kappa(1,c) = 8 + ((c+4)&7); the PV k-slot 4*tig+i of a 16-slot half
// takes the key of n-tile (i>>1), column 2*tig+(i&1).

//
// Work items are (sequence, query head, 128-row q-tile), head-major with the last (longest) q-tile first. One sequence
// over a long prefix whose last wave is at most half full runs that wave's items as KV pieces (one wave) that write
// unnormalized partials to the split workspace; a merge kernel combines them. With lastOnly (a caller that reads only
// each sequence's last row, as the MTP drafter's pass over a prompt chunk) a sequence owns one item per head, its
// own last q-tile, and those items run as KV pieces over one wave when they fill less than one.

#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/csrc/fmha/contextFmhaSm120Tma.h"

#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaDriverWrapper.h"
#include "tensorrt_llm/common/cudaUtils.h"
#include "tensorrt_llm/modeling_v2/common/namespace.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{
namespace fmha_sm120_tma
{

constexpr int kH = 12;  // TP2: this rank's half of 24
constexpr int kHkv = 2; // TP2: this rank's half of 4
constexpr int kGroup = kH / kHkv;
constexpr int kD = 256;
constexpr int kBM = 128;
constexpr int kBN = 64;
constexpr int kStages = 2;
constexpr int kTpb = 32;
constexpr int kCWarps = 8;
constexpr int kThreads = kCWarps * 32 + 128; // + one loader warpgroup

struct Smem
{
    uint8_t q[2][kBM * 128];          // two 128-byte halves of d, swizzled rows
    uint8_t k[kStages][2][kBN * 128]; // [stage][d half][64 keys x 128 B]
    uint8_t v[kStages][2][kBN * 128];
    uint64_t qFull;
    uint64_t kFull[kStages];
    uint64_t vFull[kStages];
    uint64_t kEmpty[kStages];
    uint64_t vEmpty[kStages];
};

constexpr size_t kSmemBytes = sizeof(Smem) + 1024; // + alignment slack (the TMA swizzle atoms need 1024 B)

struct Params
{
    __nv_bfloat16* out;    // [T][12][256]
    int const* cuQ;        // [B + 1]
    int const* cuKv;       // [B + 1]
    int const* blockTable; // [B][2][maxBlocks]
    int maxBlocks;
    int qTiles;     // max q tiles of a sequence; a sequence owns qTiles * kH work items (head-major, last q-tile first)
    int lastOnly;   // != 0: a sequence owns kH work items instead, one per head, each its own last q-tile
    int fullCtas;   // CTAs [0, fullCtas) run whole items
    int pieces;     // the items after fullCtas run as `pieces` CTAs each over contiguous KV tile ranges (1: none)
    float* partO;   // [piece CTA][128][256] unnormalized O of the split items
    float2* partML; // [piece CTA][128] (row max in the scaled log2 domain, row sum)
    float const* bmm1ScaleDevice; // [2]: [1] = qk scale * log2(e)
    float const* bmm2ScaleDevice; // [1]
};

__device__ __forceinline__ uint32_t smemAddr(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarInit(uint64_t* b, uint32_t count)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smemAddr(b)), "r"(count));
}

__device__ __forceinline__ void mbarExpectTx(uint64_t* b, uint32_t bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" ::"r"(smemAddr(b)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void mbarArrive(uint64_t* b)
{
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(smemAddr(b)) : "memory");
}

__device__ __forceinline__ void mbarWait(uint64_t* b, uint32_t parity)
{
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra DONE;\n"
        "bra LAB_WAIT;\n"
        "DONE:\n"
        "}\n" ::"r"(smemAddr(b)),
        "r"(parity)
        : "memory");
}

__device__ __forceinline__ void tmaLoad3d(void* dst, CUtensorMap const* map, uint64_t* bar, int c0, int c1, int c2)
{
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n" ::
            "r"(smemAddr(dst)),
        "l"(map), "r"(smemAddr(bar)), "r"(c0), "r"(c1), "r"(c2)
        : "memory");
}

__device__ __forceinline__ void tmaLoad4d(
    void* dst, CUtensorMap const* map, uint64_t* bar, int c0, int c1, int c2, int c3)
{
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5, %6}], "
        "[%2];\n" ::"r"(smemAddr(dst)),
        "l"(map), "r"(smemAddr(bar)), "r"(c0), "r"(c1), "r"(c2), "r"(c3)
        : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldsmT8x2(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// bytes [x0, x1, x2, x3] (x0 lowest) as e4m3, saturated.
__device__ __forceinline__ uint32_t pack4(float x0, float x1, float x2, float x3)
{
    uint32_t r;
    asm("{\n"
        ".reg .b16 lo, hi;\n"
        "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(r)
        : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
    return r;
}

__device__ __forceinline__ void namedBarSync(int id, int n)
{
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ void namedBarArrive(int id, int n)
{
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ void fenceProxyAsync()
{
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

// Key (0..15) of column c of the even / odd S n-tile of a 16-key pair.
__device__ __forceinline__ int kappa(int odd, int c)
{
    return odd ? 8 + ((c + 4) & 7) : c;
}

__global__ void __launch_bounds__(kThreads, 1) contextFmhaSm120TmaKernel(
    __grid_constant__ CUtensorMap const tmQ, __grid_constant__ CUtensorMap const tmKv, Params const p)
{
    extern __shared__ uint8_t smemRaw[];
    Smem& sm = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(smemRaw) + 1023) & ~uintptr_t{1023});

    int const warp = threadIdx.x >> 5;
    int const lane = threadIdx.x & 31;

    int const cta = blockIdx.x;
    int item = cta;
    int piece = -1; // >= 0: this CTA is piece `part` of a split item, slot `piece` of the partials
    int part = 0;
    if (cta >= p.fullCtas)
    {
        piece = cta - p.fullCtas;
        item = p.fullCtas + piece / p.pieces;
        part = piece % p.pieces;
    }
    int const perSeq = p.lastOnly ? kH : p.qTiles * kH;
    int const seq = item / perSeq;
    int const x = item - seq * perSeq;
    int const qBegin = p.cuQ[seq];
    int const qLen = p.cuQ[seq + 1] - qBegin;
    int const kvLen = p.cuKv[seq + 1] - p.cuKv[seq];
    int const nQT = (qLen + kBM - 1) / kBM;
    int const head = p.lastOnly ? x : x / p.qTiles;
    // Longest (last) q-tile first; with lastOnly, the sequence's own last q-tile.
    int const qt = p.lastOnly ? nQT - 1 : p.qTiles - 1 - (x - head * p.qTiles);
    if (qt < 0 || qt >= nQT)
    {
        return;
    }
    int const kvHead = head / kGroup;
    int const prefix = kvLen - qLen;
    int const q0 = qt * kBM;
    int const qEnd = min(q0 + kBM, qLen);
    int const kvVisEnd = prefix + qEnd;            // keys [0, kvVisEnd) are visible to some valid row
    int const allTiles = (kvVisEnd + kBN - 1) / kBN;
    int const fullTiles = (prefix + q0 + 1) / kBN; // tiles visible to every row: no mask
    // This CTA's KV tiles [tStart, tStart + nTiles) (all of them unless it is a piece).
    int const tStart = piece < 0 ? 0 : part * allTiles / p.pieces;
    int const nTiles = (piece < 0 ? allTiles : (part + 1) * allTiles / p.pieces) - tStart;
    if (nTiles <= 0)
    {
        // An empty piece (an item with fewer KV tiles than pieces): the merge skips it.
        if (threadIdx.x < kBM)
        {
            p.partML[piece * kBM + threadIdx.x] = make_float2(-INFINITY, 0.f);
        }
        return;
    }

    int const nPages = (kvVisEnd + kTpb - 1) / kTpb;
    int const* btK = p.blockTable + static_cast<size_t>(seq) * 2 * p.maxBlocks;
    int const* btV = btK + p.maxBlocks;

    if (threadIdx.x == 0)
    {
        mbarInit(&sm.qFull, 1);
        for (int s = 0; s < kStages; ++s)
        {
            mbarInit(&sm.kFull[s], 1);
            mbarInit(&sm.vFull[s], 1);
            mbarInit(&sm.kEmpty[s], kCWarps);
            mbarInit(&sm.vEmpty[s], kCWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (warp >= kCWarps)
    {
        // Loader warpgroup.
        asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
        if (warp == kCWarps || warp == kCWarps + 1)
        {
            bool const isV = warp == kCWarps + 1;
            int const* bt = isV ? btV : btK;
            if (lane == 0)
            {
                asm volatile("prefetch.tensormap [%0];\n" ::"l"(&tmKv) : "memory");
                if (!isV)
                {
                    mbarExpectTx(&sm.qFull, 2 * kBM * 128);
                    tmaLoad3d(sm.q[0], &tmQ, &sm.qFull, 0, head, qBegin + q0);
                    tmaLoad3d(sm.q[1], &tmQ, &sm.qFull, 128, head, qBegin + q0);
                }
            }
            int baseP = -64;
            int cache = 0;
            for (int t = 0; t < nTiles; ++t)
            {
                int const pg0 = 2 * (tStart + t);
                if (pg0 - baseP >= 32)
                {
                    baseP = pg0;
                    int const pg = baseP + lane;
                    cache = pg < nPages ? (bt[pg] & 0x7fffffff) : 0;
                }
                int const b0 = __shfl_sync(0xffffffffu, cache, pg0 - baseP);
                int b1 = __shfl_sync(0xffffffffu, cache, pg0 + 1 - baseP);
                if (pg0 + 1 >= nPages)
                {
                    b1 = b0; // past the sequence: the first page again (finite data, masked keys)
                }
                if (lane == 0)
                {
                    int const s = t & 1;
                    if (t >= 2)
                    {
                        mbarWait(isV ? &sm.vEmpty[s] : &sm.kEmpty[s], ((t >> 1) - 1) & 1);
                    }
                    uint64_t* bar = isV ? &sm.vFull[s] : &sm.kFull[s];
                    uint8_t* dst0 = isV ? sm.v[s][0] : sm.k[s][0];
                    uint8_t* dst1 = isV ? sm.v[s][1] : sm.k[s][1];
                    mbarExpectTx(bar, 4 * 4096);
                    tmaLoad4d(dst0, &tmKv, bar, 0, 0, kvHead, b0);
                    tmaLoad4d(dst1, &tmKv, bar, 128, 0, kvHead, b0);
                    tmaLoad4d(dst0 + 4096, &tmKv, bar, 0, 0, kvHead, b1);
                    tmaLoad4d(dst1 + 4096, &tmKv, bar, 128, 0, kvHead, b1);
                }
                __syncwarp();
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 240;\n" ::: "memory");

    int const r0 = warp * 16;
    int const g = lane >> 2;
    int const tig = lane & 3;

    uint32_t const qBase = smemAddr(sm.q);
    uint32_t const kBase = smemAddr(sm.k);
    uint32_t const vBase = smemAddr(sm.v);

    // Q ldmatrix.x4: matrices (rows 0-7, +0), (rows 8-15, +0), (rows 0-7, +16 B), (rows 8-15, +16 B).
    int const qRow = r0 + (lane & 7) + ((lane >> 3) & 1) * 8;
    int const qChunkAdd = lane >> 4;
    // K ldmatrix.x4 per n-tile pair: matrices (even n-tile, +0), (even, +16 B), (odd, +0), (odd, +16 B).
    int const kMi = lane >> 3;
    int const kKeyInPair = kappa(kMi >> 1, lane & 7);
    int const kChunkAdd = kMi & 1;
    // V ldmatrix.m16n16.x2.trans: lanes 0-15 address k-slots 0-15, lanes 16-31 k-slots 16-31 of a 32-key half.
    int const vr = lane & 15;
    int const vKey = 16 * (lane >> 4) + kappa((vr & 3) >> 1, 2 * (vr >> 2) + (vr & 1));

    float o[32][4];
#pragma unroll
    for (int n = 0; n < 32; ++n)
    {
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    }
    float m0 = -INFINITY;
    float m1 = -INFINITY;
    float l0 = 0.f;
    float l1 = 0.f;
    float const c = p.bmm1ScaleDevice[1];
    int const lim0 = prefix + q0 + r0 + g; // last visible key of row g (and +8 for row g + 8)
    int const lim1 = lim0 + 8;

    // S = Q K(tile)^T into acc (waits for the K stage, then releases it).
    auto qkT = [&](float(&acc)[8][4], int tile)
    {
        mbarWait(&sm.kFull[tile & 1], (tile >> 1) & 1);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
        }
        uint32_t const kS = kBase + (tile & 1) * (2 * kBN * 128);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            int const qc = 2 * ks + qChunkAdd;
            uint32_t a0, a1, a2, a3;
            ldsm4(a0, a1, a2, a3, qBase + (qc >> 3) * (kBM * 128) + qRow * 128 + (((qc & 7) ^ (qRow & 7)) << 4));
            int const kc = 2 * ks + kChunkAdd;
#pragma unroll
            for (int jp = 0; jp < 4; ++jp)
            {
                int const key = 16 * jp + kKeyInPair;
                uint32_t b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3, kS + (kc >> 3) * (kBN * 128) + key * 128 + (((kc & 7) ^ (key & 7)) << 4));
                mma(acc[2 * jp], a0, a1, a2, a3, b0, b1);
                mma(acc[2 * jp + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        __syncwarp();
        if (lane == 0)
        {
            mbarArrive(&sm.kEmpty[tile & 1]);
        }
    };

    // Softmax of S(tile) (optionally masked) into the PV operand pa; rescales O (when a row max moved) and the sums.
    auto softmax = [&](float(&acc)[8][4], int tile, bool doMask, uint32_t(&pa)[2][4])
    {
        if (doMask)
        {
            int const key0 = (tStart + tile) * kBN;
#pragma unroll
            for (int j = 0; j < 8; ++j)
            {
#pragma unroll
                for (int e = 0; e < 2; ++e)
                {
                    int const key = key0 + 32 * (j >> 2) + 16 * ((j & 3) >> 1) + kappa(j & 1, 2 * tig + e);
                    if (key > lim0 || key >= kvLen)
                    {
                        acc[j][e] = -INFINITY;
                    }
                    if (key > lim1 || key >= kvLen)
                    {
                        acc[j][2 + e] = -INFINITY;
                    }
                }
            }
        }
        float mx0 = -INFINITY;
        float mx1 = -INFINITY;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            mx0 = fmaxf(mx0, fmaxf(acc[j][0], acc[j][1]));
            mx1 = fmaxf(mx1, fmaxf(acc[j][2], acc[j][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        float const mn0 = fmaxf(m0, mx0 * c);
        float const mn1 = fmaxf(m1, mx1 * c);
        // A row that has seen only masked keys keeps max -inf: use 0 as its base (all its terms are 0).
        float const base0 = mn0 == -INFINITY ? 0.f : mn0;
        float const base1 = mn1 == -INFINITY ? 0.f : mn1;
        float const al0 = ex2(m0 - base0);
        float const al1 = ex2(m1 - base1);
        m0 = mn0;
        m1 = mn1;
        float const b0 = 8.f - base0;
        float const b1 = 8.f - base1;
        float rs0 = 0.f;
        float rs1 = 0.f;
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
#pragma unroll
            for (int jjp = 0; jjp < 2; ++jjp)
            {
                int const jA = 4 * h + 2 * jjp;
                int const jB = jA + 1;
                float const x0 = ex2(fmaf(acc[jA][0], c, b0));
                float const x1 = ex2(fmaf(acc[jA][1], c, b0));
                float const x2 = ex2(fmaf(acc[jB][0], c, b0));
                float const x3 = ex2(fmaf(acc[jB][1], c, b0));
                float const y0 = ex2(fmaf(acc[jA][2], c, b1));
                float const y1 = ex2(fmaf(acc[jA][3], c, b1));
                float const y2 = ex2(fmaf(acc[jB][2], c, b1));
                float const y3 = ex2(fmaf(acc[jB][3], c, b1));
                rs0 += (x0 + x1) + (x2 + x3);
                rs1 += (y0 + y1) + (y2 + y3);
                pa[h][2 * jjp] = pack4(x0, x1, x2, x3);
                pa[h][2 * jjp + 1] = pack4(y0, y1, y2, y3);
            }
        }
        l0 = l0 * al0 + rs0;
        l1 = l1 * al1 + rs1;
        if (__any_sync(0xffffffffu, al0 != 1.f || al1 != 1.f))
        {
#pragma unroll
            for (int n = 0; n < 32; ++n)
            {
                o[n][0] *= al0;
                o[n][1] *= al0;
                o[n][2] *= al1;
                o[n][3] *= al1;
            }
        }
    };

    // O += P V(tile) (waits for the V stage, then releases it).
    auto pv = [&](uint32_t const(&pa)[2][4], int tile)
    {
        mbarWait(&sm.vFull[tile & 1], (tile >> 1) & 1);
        uint32_t const vS = vBase + (tile & 1) * (2 * kBN * 128);
#pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            int const key = 32 * h + vKey;
#pragma unroll
            for (int nd = 0; nd < 16; ++nd)
            {
                uint32_t v0, v1, v2, v3;
                ldsmT8x2(v0, v1, v2, v3, vS + (nd >> 3) * (kBN * 128) + key * 128 + (((nd & 7) ^ (key & 7)) << 4));
                mma(o[2 * nd], pa[h][0], pa[h][1], pa[h][2], pa[h][3], v0, v2);
                mma(o[2 * nd + 1], pa[h][0], pa[h][1], pa[h][2], pa[h][3], v1, v3);
            }
        }
        __syncwarp();
        if (lane == 0)
        {
            mbarArrive(&sm.vEmpty[tile & 1]);
        }
    };

    // One iteration: S(t+1) into sNext (if it exists), softmax of sCur = S(t), O += P(t) V(t).
    auto step = [&](float(&sCur)[8][4], float(&sNext)[8][4], int t, bool doMask)
    {
        uint32_t pa[2][4];
        if (t + 1 < nTiles)
        {
            qkT(sNext, t + 1);
        }
        softmax(sCur, t, doMask, pa);
        pv(pa, t);
    };

    mbarWait(&sm.qFull, 0);
    float s0[8][4];
    float s1[8][4];
    qkT(s0, 0);
    // Unmasked iterations (t < fullTiles, t + 1 < nTiles), two per trip so S alternates between s0 and s1.
    int const mainEnd = min(fullTiles - tStart, nTiles - 1);
    int t = 0;
    for (; t + 1 < mainEnd; t += 2)
    {
        step(s0, s1, t, false);
        step(s1, s0, t + 1, false);
    }
    if (t < mainEnd)
    {
        step(s0, s1, t, false);
        ++t;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            s0[j][0] = s1[j][0];
            s0[j][1] = s1[j][1];
            s0[j][2] = s1[j][2];
            s0[j][3] = s1[j][3];
        }
    }
    // Tail: the masked tiles and the last tile.
    for (; t < nTiles; ++t)
    {
        step(s0, s1, t, tStart + t >= fullTiles);
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            s0[j][0] = s1[j][0];
            s0[j][1] = s1[j][1];
            s0[j][2] = s1[j][2];
            s0[j][3] = s1[j][3];
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    if (piece >= 0)
    {
        float* po = p.partO + (static_cast<size_t>(piece) * kBM + r0 + g) * kD + 2 * tig;
#pragma unroll
        for (int n = 0; n < 32; ++n)
        {
            *reinterpret_cast<float2*>(po + 8 * n) = make_float2(o[n][0], o[n][1]);
            *reinterpret_cast<float2*>(po + 8 * kD + 8 * n) = make_float2(o[n][2], o[n][3]);
        }
        if (tig == 0)
        {
            p.partML[piece * kBM + r0 + g] = make_float2(m0, l0);
            p.partML[piece * kBM + r0 + g + 8] = make_float2(m1, l1);
        }
        return;
    }
    float const outScale = p.bmm2ScaleDevice[0];
    float const inv0 = outScale / l0;
    float const inv1 = outScale / l1;
    int const rowA = q0 + r0 + g;
    int const rowB = rowA + 8;
    __nv_bfloat16* outA = p.out + (static_cast<size_t>(qBegin + rowA) * kH + head) * kD + 2 * tig;
    __nv_bfloat16* outB = outA + static_cast<size_t>(8) * kH * kD;
#pragma unroll
    for (int n = 0; n < 32; ++n)
    {
        if (rowA < qLen)
        {
            *reinterpret_cast<__nv_bfloat162*>(outA + 8 * n) = __floats2bfloat162_rn(o[n][0] * inv0, o[n][1] * inv0);
        }
        if (rowB < qLen)
        {
            *reinterpret_cast<__nv_bfloat162*>(outB + 8 * n) = __floats2bfloat162_rn(o[n][2] * inv1, o[n][3] * inv1);
        }
    }
}

// Combines the pieces of each split item. Grid (items, 16): each CTA's 8 warps take one row each (rows y*8 .. y*8+7);
// lane k < pieces reads piece k's (max, sum), lanes then take 8 columns each.
__global__ void __launch_bounds__(256) contextFmhaSm120TmaMergeKernel(Params const p)
{
    int const item = p.fullCtas + blockIdx.x;
    int const perSeq = p.lastOnly ? kH : p.qTiles * kH;
    int const seq = item / perSeq;
    int const x = item - seq * perSeq;
    int const qBegin = p.cuQ[seq];
    int const qLen = p.cuQ[seq + 1] - qBegin;
    int const head = p.lastOnly ? x : x / p.qTiles;
    int const qt = p.lastOnly ? (qLen + kBM - 1) / kBM - 1 : p.qTiles - 1 - (x - head * p.qTiles);
    int const lane = threadIdx.x & 31;
    int const r = blockIdx.y * 8 + (threadIdx.x >> 5);
    int const row = qt * kBM + r;
    if (qt < 0 || row >= qLen)
    {
        return;
    }
    int const piece0 = blockIdx.x * p.pieces;
    float2 ml = make_float2(-INFINITY, 0.f);
    if (lane < p.pieces)
    {
        ml = p.partML[(piece0 + lane) * kBM + r];
    }
    float mStar = ml.x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        mStar = fmaxf(mStar, __shfl_xor_sync(0xffffffffu, mStar, o));
    }
    float const w = ml.x == -INFINITY ? 0.f : exp2f(ml.x - mStar);
    float l = w * ml.y;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        l += __shfl_xor_sync(0xffffffffu, l, o);
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < p.pieces; ++k)
    {
        float const wk = __shfl_sync(0xffffffffu, w, k);
        if (wk == 0.f)
        {
            continue; // no visible key in that piece (or an empty piece): its O is not written
        }
        float4 const* src
            = reinterpret_cast<float4 const*>(p.partO + (static_cast<size_t>(piece0 + k) * kBM + r) * kD) + 2 * lane;
        float4 const a = src[0];
        float4 const b = src[1];
        acc[0] += wk * a.x;
        acc[1] += wk * a.y;
        acc[2] += wk * a.z;
        acc[3] += wk * a.w;
        acc[4] += wk * b.x;
        acc[5] += wk * b.y;
        acc[6] += wk * b.z;
        acc[7] += wk * b.w;
    }
    float const inv = p.bmm2ScaleDevice[0] / l;
    __nv_bfloat162 outv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        outv[i] = __floats2bfloat162_rn(acc[2 * i] * inv, acc[2 * i + 1] * inv);
    }
    *reinterpret_cast<uint4*>(p.out + (static_cast<size_t>(qBegin + row) * kH + head) * kD + 8 * lane)
        = *reinterpret_cast<uint4*>(outv);
}

} // namespace fmha_sm120_tma

namespace
{

namespace ft = fmha_sm120_tma;

CUtensorMap makeTensorMap(
    void* base, cuuint32_t rank, cuuint64_t const* dims, cuuint64_t const* strides, cuuint32_t const* box)
{
    CUtensorMap map;
    cuuint32_t const elementStrides[4] = {1, 1, 1, 1};
    auto const driver = tensorrt_llm::common::CUDADriverWrapper::getInstance();
    CUresult const r = driver->cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, base, dims, strides,
        box, elementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TLLM_CHECK_WITH_INFO(
        r == CUDA_SUCCESS, "SM120 TMA context FMHA: cuTensorMapEncodeTiled failed (%d)", static_cast<int>(r));
    return map;
}

// The block extent of the KV tensor map: past any pool's block index (the TMA reads only the boxes it is asked for).
constexpr cuuint64_t kMaxPoolBlocks = cuuint64_t{1} << 26;

void setSmemAttribute()
{
    constexpr int kMaxDevices = 64;
    static bool sDone[kMaxDevices] = {};
    int device = 0;
    TLLM_CUDA_CHECK(cudaGetDevice(&device));
    if (device >= 0 && device < kMaxDevices && sDone[device])
    {
        return;
    }
    TLLM_CUDA_CHECK(cudaFuncSetAttribute(
        ft::contextFmhaSm120TmaKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(ft::kSmemBytes)));
    if (device >= 0 && device < kMaxDevices)
    {
        sDone[device] = true;
    }
}

} // namespace

size_t contextFmhaSm120TmaSplitBytesPerPiece()
{
    return sizeof(float) * ft::kBM * ft::kD + sizeof(float2) * ft::kBM;
}

void runContextFmhaSm120Tma(ContextFmhaSm120TmaArgs const& a, cudaStream_t stream)
{
    if (a.batch <= 0 || a.maxQSeqLen <= 0 || a.qTokens <= 0)
    {
        return;
    }
    TLLM_CHECK_WITH_INFO(
        a.kvCache.mTokensPerBlock == ft::kTpb && a.kvCache.mBytesPerBlock == ft::kTpb * ft::kHkv * ft::kD,
        "SM120 TMA context FMHA: 32-token FP8 pages of 4 x 256 expected");

    cuuint64_t const qDims[3]
        = {static_cast<cuuint64_t>(ft::kD), static_cast<cuuint64_t>(ft::kH), static_cast<cuuint64_t>(a.qTokens)};
    cuuint64_t const qStrides[2] = {static_cast<cuuint64_t>(ft::kD), static_cast<cuuint64_t>(ft::kH * ft::kD)};
    cuuint32_t const qBox[3] = {128, 1, ft::kBM};
    CUtensorMap const tmQ = makeTensorMap(const_cast<void*>(a.qFp8), 3, qDims, qStrides, qBox);
    cuuint64_t const kvDims[4] = {static_cast<cuuint64_t>(ft::kD), static_cast<cuuint64_t>(ft::kTpb),
        static_cast<cuuint64_t>(ft::kHkv), kMaxPoolBlocks};
    cuuint64_t const kvStrides[3] = {static_cast<cuuint64_t>(ft::kD), static_cast<cuuint64_t>(ft::kTpb * ft::kD),
        static_cast<cuuint64_t>(a.kvCache.mBytesPerBlock)};
    cuuint32_t const kvBox[4] = {128, ft::kTpb, 1, 1};
    CUtensorMap const tmKv = makeTensorMap(a.kvCache.mPrimaryPoolPtr, 4, kvDims, kvStrides, kvBox);

    ft::Params p{};
    p.out = static_cast<__nv_bfloat16*>(a.output);
    p.cuQ = a.cuQSeqlens;
    p.cuKv = a.cuKvSeqlens;
    p.blockTable = reinterpret_cast<int const*>(a.kvCache.data);
    p.maxBlocks = a.kvCache.mMaxBlocksPerSeq;
    p.qTiles = (a.maxQSeqLen + ft::kBM - 1) / ft::kBM;
    p.lastOnly = a.lastQTileOnly ? 1 : 0;
    p.bmm1ScaleDevice = a.bmm1ScaleDevice;
    p.bmm2ScaleDevice = a.bmm2ScaleDevice;

    int const sms = a.multiProcessorCount;
    int const items = (a.lastQTileOnly ? 1 : p.qTiles) * ft::kH * a.batch;
    int const fullWaves = items / sms;
    int const tail = items - fullWaves * sms;
    int pieces = 1;
    if (a.lastQTileOnly)
    {
        // Each sequence's last q-tile alone: the kH items of a few sequences fill less than one wave (188 SMs), so
        // split every item along KV over one wave (15 pieces for one sequence at TP2), at least 4 KV tiles per piece
        // where the KV length is known (one sequence).
        if (fullWaves == 0 && a.splitWorkspace != nullptr)
        {
            pieces = std::min(sms / items, 16);
            if (a.hostKvLen > 0)
            {
                pieces = std::min(pieces, a.hostKvLen / ft::kBN / 4);
            }
        }
    }
    else if (a.batch == 1 && a.hostKvLen >= 2 * a.maxQSeqLen && tail > 0 && 2 * tail <= sms
        && a.splitWorkspace != nullptr)
    {
        // One long-prefix sequence (items of nearly equal work) whose last wave is at most half full: split the items
        // of that wave along KV over one wave, at least 4 KV tiles per piece.
        int const prefixTiles = (a.hostKvLen - a.maxQSeqLen) / ft::kBN;
        pieces = std::min(std::min(sms / tail, 16), prefixTiles / 4);
    }
    size_t const perPiece = contextFmhaSm120TmaSplitBytesPerPiece();
    while (pieces >= 2 && static_cast<size_t>(tail) * pieces * perPiece > a.splitWorkspaceBytes)
    {
        --pieces;
    }
    if (pieces >= 2)
    {
        p.fullCtas = fullWaves * sms;
        p.pieces = pieces;
        p.partO = static_cast<float*>(a.splitWorkspace);
        p.partML = reinterpret_cast<float2*>(p.partO + static_cast<size_t>(tail) * pieces * ft::kBM * ft::kD);
    }
    else
    {
        pieces = 1;
        p.fullCtas = items;
        p.pieces = 1;
    }

    setSmemAttribute();
    int const ctas = pieces > 1 ? p.fullCtas + tail * pieces : items;
    ft::contextFmhaSm120TmaKernel<<<ctas, ft::kThreads, ft::kSmemBytes, stream>>>(tmQ, tmKv, p);
    TLLM_CUDA_CHECK(cudaGetLastError());
    if (pieces > 1)
    {
        ft::contextFmhaSm120TmaMergeKernel<<<dim3(tail, ft::kBM / 8), 256, 0, stream>>>(p);
        TLLM_CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
