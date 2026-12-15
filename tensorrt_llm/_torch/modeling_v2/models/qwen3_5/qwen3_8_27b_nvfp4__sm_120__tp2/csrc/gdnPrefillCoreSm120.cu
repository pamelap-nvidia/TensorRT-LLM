/*
 * Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// The fused GDN prefill core (see gdnPrefillCoreSm120.h): one cooperative persistent kernel, one 256-thread CTA per
// SM, in two roles.
//
// Aux CTAs (all SMs but 96): units u = 16 gc + kh for u = ai, ai + na, ...; unit (gc, kh) computes, for global chunk
//   gc and the 3 value heads of key head kh, the state-independent operands into ring slot gc % R:
//   - the gates: G = the chunk's inclusive cumsum of g, beta; gam = [scale e^G | e^(G_C - G) | e^(G_C)];
//   - A = strictly lower diag(beta) (e^(G_t - G_s) K K^T), T = (I + A)^-1 by blocks (fp32 diagonal blocks, tf32 MMAs
//     for the merges), P = scale e^(G_t - G_s) Q K^T (s <= t);
//   - W' = T diag(beta e^G) K and U = T diag(beta) V (bf16 MMAs), stored as swizzled bf16 images to global memory.
// State CTAs (96: value head x half of the value rows): chunk by chunk over all sequences in order, the state h
//   (64 x 128 fp32) in the registers of 4 compute warps:
//   - N^T = U^T - h W'^T;  O^T = gam_0 (h Q^T) + bf16(N^T) P^T;  h = e^(G_C) h + bf16(N^T diag(e^(G_C - G))) K.
//   - A load warp waits for the ready flags, copies the slot's images, the chunk's q / k rows and gam into shared
//     memory, releases the slot (used flag) and stores O; it hands the buffers over through named barriers
//     (W'/Q full / free, K/U/P/gam full / free; O double-buffered). Warps 5..7 exit.
// Flags (int32, zeroed per launch): ready[16][R] = gc + 1 once unit (gc, kh) is in its slot; used[16][R] += 1 by each
//   of the 6 state CTAs of kh once their copies of the slot have landed. Unit (gc, kh) writes its slot only once
//   used >= 6 (gc / R). An aux CTA releases a unit's ready flag at the start of its next unit (after issuing that
//   unit's loads, so that the fence overlaps them), then waits for that unit's slot. Every wait is on an earlier unit
//   or chunk, and the cooperative launch makes all CTAs co-resident: no deadlock for R >= 2.
// Sequences: up to 512 packed in one row (cu_seqlens). Each CTA builds a chunk table in shared memory (each sequence's
//   first token and first global chunk); global chunk gc runs over the sequences in order, ceil(len / 64) chunks
//   each; a chunk's sequence is found by binary search. A partial last chunk is zero-padded: rows past its end are
//   zero-filled in K, Q and V and their g and beta are 0 (they leave T, W', U, P and the state untouched); their o
//   rows are not written. The state CTAs load h0[n] at a sequence's first chunk and store h1[n] after its last; an
//   empty sequence copies h0 to h1.

#include "qwen3_5/qwen3_8_27b_nvfp4__sm_120__tp2/csrc/gdnPrefillCoreSm120.h"
#include "tensorrt_llm/common/assert.h"
#include "tensorrt_llm/common/cudaUtils.h"

#include <atomic>
#include <cstdint>
#include <cuda_bf16.h>

TRTLLM_MV2_NAMESPACE_BEGIN

namespace kernels
{

namespace
{

constexpr int NHK = 16, NHV = 48, NTHR = 256, NSTATE = kGdnPrefillCoreStateCtas, NST_THR = 128;
constexpr int LDF = 68; // fp32 row stride of A and T

// aux dynamic smem (bytes), as J2c
constexpr int A_K = 0;                     // K image (16 KB)
constexpr int A_V0 = 16384;                // Q image (tiles); then V of head 1
constexpr int A_V1 = 32768;                // V of heads 0, 2
constexpr int A_A = 49152;                 // A fp32 [64][68]; then TB1 | TB2 [64][64] bf16 (8 KB each)
constexpr int A_T = A_A + 64 * LDF * 4;    // T fp32 [64][68]; temporaries in its upper block triangle
constexpr int A_G = A_T + 64 * LDF * 4;    // gates fp32 [3 heads][G | exp G | beta][64]
constexpr int A_BYTES = A_G + 3 * 192 * 4; // 86,272
// state dynamic smem (bytes), as J1c (N form)
constexpr int S_W = 0;                                        // W' image (16 KB)
constexpr int S_Q = 16384;                                    // Q rows (split image)
constexpr int S_K = 32768;                                    // K rows (split image)
constexpr int S_U = 49152;                                    // U image, this CTA's V half: [64 tok][64 v] (8 KB)
constexpr int S_P = 57344;                                    // P image [64 t][64 s] (8 KB)
constexpr int S_G = 65536;                                    // gam [3][64] fp32
constexpr int S_O = S_G + 1024;                               // O [64 tok][64 v] (8 KB), two buffers (chunk parity)
constexpr int S_BYTES = S_O + 16384;                          // 82,944
constexpr int NSEQ_MAX = kGdnPrefillCoreMaxSeqs;
constexpr int TB_OFF = A_BYTES > S_BYTES ? A_BYTES : S_BYTES; // chunk table: tok[NSEQ_MAX + 1], chk[NSEQ_MAX + 1]
constexpr int SM_BYTES = TB_OFF + ((2 * (NSEQ_MAX + 1) * 4 + 15) & ~15); // 90,384

//! Byte offsets of the ring workspace's parts for R slots: W' and U images [48][R][8192] bf16, P images
//! [48][R][4096] bf16, gam [48][R][192] fp32, then the flags ready[16][R] and used[16][R] (int32).
constexpr size_t wsUimgOffset(int R)
{
    return static_cast<size_t>(R) * 48 * 8192 * 2;
}

constexpr size_t wsPimgOffset(int R)
{
    return 2 * wsUimgOffset(R);
}

constexpr size_t wsGamOffset(int R)
{
    return wsPimgOffset(R) + static_cast<size_t>(R) * 48 * 4096 * 2;
}

constexpr size_t wsFlagsOffset(int R)
{
    return wsGamOffset(R) + static_cast<size_t>(R) * 48 * 192 * 4;
}

static_assert(wsFlagsOffset(1) + 2 * 16 * 4 == kGdnPrefillCoreSlotBytes, "workspace layout");

struct CoreArgs
{
    __nv_bfloat16 const* q; // [T, 16, 128]
    __nv_bfloat16 const* k; // [T, 16, 128]
    __nv_bfloat16 const* v; // [T, 48, 128]
    float const* g;         // [T, 48], log decay
    float const* beta;      // [T, 48]
    __nv_bfloat16* wimg;    // [48][R][8192]
    __nv_bfloat16* uimg;    // [48][R][8192]
    __nv_bfloat16* pimg;    // [48][R][4096]
    float* gam;             // [48][R][192]
    int* ready;             // [16][R]
    int* used;              // [16][R]
    float const* h0;        // [N][48][128 v][128 k]
    float* h1;              // [N][48][128][128]
    int64_t const* cu;      // [N + 1] token offsets of the sequences (cu_seqlens)
    __nv_bfloat16* o;       // [T, 48, 128]
    int nseq, ring, na;
    float scale;
};

__device__ __forceinline__ uint32_t smem_u32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// [64][128] split image: two [64][64] halves of 128-byte rows, the 16-byte chunk index XORed with (row & 7) so
// that ldmatrix reads of 8 rows hit 8 bank groups; row r, 16-byte chunk c in 0..15 (columns 8c .. 8c + 7)
__device__ __forceinline__ uint32_t swsp(int r, int c)
{
    return ((c >> 3) << 13) + r * 128 + (((c & 7) ^ (r & 7)) << 4);
}

// [64][64] image: row r, chunk c in 0..7
__device__ __forceinline__ uint32_t sw64(int r, int c)
{
    return r * 128 + ((c ^ (r & 7)) << 4);
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi)
{
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float2 unpack_bf16(uint32_t u)
{
    __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&u);
    return __bfloat1622float2(v);
}

__device__ __forceinline__ void mma(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma(float (&d)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1)
{
    mma(d, a[0], a[1], a[2], a[3], b0, b1);
}

__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void stsm4t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3)
{
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1),
        "r"(r2), "r"(r3));
}

__device__ __forceinline__ void cp16(uint32_t saddr, void const* g)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr), "l"(g));
}

__device__ __forceinline__ void cp_commit()
{
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
__device__ __forceinline__ void cp_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// D += A B, m16n8k8, tf32 inputs, fp32 accumulate. A: a0 (g, t4), a1 (g + 8, t4), a2 (g, t4 + 4), a3 (g + 8, t4 + 4);
// B: b0 (k t4, n g), b1 (k t4 + 4, n g); C as for m16n8k16
__device__ __forceinline__ void mma_tf32(float (&d)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// tf32 operands are passed as fp32 bits: the MMA ignores the low 13 mantissa bits (truncation, <= 2^-10
// relative; cvt.rna takes several instructions on sm_120).
// tf32 A fragment of rows r0 .. r0 + 15, columns c0 .. c0 + 7 of an fp32 row-major matrix (leading dimension ld)
__device__ __forceinline__ void frag_a_tf32(uint32_t (&a)[4], float const* m, int ld, int r0, int c0, int g, int t4)
{
    a[0] = __float_as_uint(m[(r0 + g) * ld + c0 + t4]);
    a[1] = __float_as_uint(m[(r0 + g + 8) * ld + c0 + t4]);
    a[2] = __float_as_uint(m[(r0 + g) * ld + c0 + t4 + 4]);
    a[3] = __float_as_uint(m[(r0 + g + 8) * ld + c0 + t4 + 4]);
}

// tf32 B fragment of rows (k) k0 .. k0 + 7, columns (n) n0 .. n0 + 7 of an fp32 row-major [k][n] matrix
__device__ __forceinline__ void frag_b_tf32(
    uint32_t& b0, uint32_t& b1, float const* m, int ld, int k0, int n0, int g, int t4)
{
    b0 = __float_as_uint(m[(k0 + t4) * ld + n0 + g]);
    b1 = __float_as_uint(m[(k0 + t4 + 4) * ld + n0 + g]);
}

// named barrier for n threads (whole warps)
__device__ __forceinline__ void bar_named(int id, int n)
{
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

// 4 x 4 transpose of 32-bit words across the 4 lanes of a quad: on return lane t4 holds word t4 of every lane's
// x[0 .. 3] in x[0 .. 3] (x[k] of lane l becomes x[l] of lane k)
__device__ __forceinline__ void quad_transpose(uint32_t (&x)[4], int t4)
{
    bool const o = t4 & 1, p = t4 & 2;
    uint32_t r0 = __shfl_xor_sync(0xffffffffu, o ? x[0] : x[1], 1);
    uint32_t r1 = __shfl_xor_sync(0xffffffffu, o ? x[2] : x[3], 1);
    if (o)
    {
        x[0] = r0;
        x[2] = r1;
    }
    else
    {
        x[1] = r0;
        x[3] = r1;
    }
    r0 = __shfl_xor_sync(0xffffffffu, p ? x[0] : x[2], 2);
    r1 = __shfl_xor_sync(0xffffffffu, p ? x[1] : x[3], 2);
    if (p)
    {
        x[0] = r0;
        x[1] = r1;
    }
    else
    {
        x[2] = r0;
        x[3] = r1;
    }
}

// The C fragments of a 16 x 16 block (n-tiles j = 0, 1: acc[j][0..3]) as bf16 into a [64][128] split image in global
// memory: rows r0 .. r0 + 15, 16-byte chunks c0, c0 + 1. One 16-byte store per lane after a quad transpose.
__device__ __forceinline__ void stg_block16(__nv_bfloat16* img, float const (&acc)[2][4], int r0, int c0, int g, int t4)
{
    uint32_t x[4] = {pack_bf16(acc[0][0], acc[0][1]), pack_bf16(acc[1][0], acc[1][1]), pack_bf16(acc[0][2], acc[0][3]),
        pack_bf16(acc[1][2], acc[1][3])}; // chunk k = 2 h + j: row r0 + g + 8 h, chunk c0 + j
    quad_transpose(x, t4);
    int const h = t4 >> 1, j = t4 & 1;
    *reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(img) + swsp(r0 + g + 8 * h, c0 + j))
        = make_uint4(x[0], x[1], x[2], x[3]);
}

__device__ __forceinline__ int ld_acquire(int const* p)
{
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release(int* p, int v)
{
    asm volatile("st.release.gpu.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void red_release_add(int* p, int v)
{
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// spin until *p >= v
__device__ __forceinline__ void wait_ge(int const* p, int v)
{
    while (ld_acquire(p) < v)
    {
    }
}

// 16-byte cp.async, zero-filled (nothing read) if !valid
__device__ __forceinline__ void cp16z(uint32_t saddr, void const* g, bool valid)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr), "l"(g), "r"(valid ? 16 : 0));
}

struct Chunk
{
    int n, tok0, ntok; // sequence, first token, valid tokens (1 .. 64)
    bool first, last;  // the sequence's first / last chunk
};

// global chunk gc -> its sequence (the last n with chk[n] <= gc: skips empty sequences) and token range
__device__ __forceinline__ Chunk chunk_of(int const* tb, int nseq, int gc)
{
    int const* const tok = tb;
    int const* const chk = tb + NSEQ_MAX + 1;
    int lo = 0, hi = nseq - 1;
    while (lo < hi)
    {
        int const mid = (lo + hi + 1) >> 1;
        if (chk[mid] <= gc)
            lo = mid;
        else
            hi = mid - 1;
    }
    Chunk c;
    int const j = gc - chk[lo];
    c.n = lo;
    c.tok0 = tok[lo] + 64 * j;
    c.ntok = min(64, tok[lo + 1] - c.tok0);
    c.first = j == 0;
    c.last = gc + 1 == chk[lo + 1];
    return c;
}

// ======================================================================= aux role (8 warps)
__device__ __forceinline__ void auxRole(CoreArgs const& a, int ai, uint8_t* smem)
{
    int const tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    int const g = lane >> 2, t4 = lane & 3, mi = lane >> 3, rr = lane & 7;
    int const* const tb = reinterpret_cast<int const*>(smem + TB_OFF);
    int const R = a.ring, nu = NHK * tb[NSEQ_MAX + 1 + a.nseq];
    uint32_t const s0 = smem_u32(smem);
    uint32_t const sK = s0 + A_K, sQ = s0 + A_V0, sA = s0 + A_A;
    float* const fA = reinterpret_cast<float*>(smem + A_A);
    float* const fT = reinterpret_cast<float*>(smem + A_T);
    float* const fGates = reinterpret_cast<float*>(smem + A_G);

    // 64 rows x 128 from a [T, H, 128] tensor -> image; rows >= nrows zero-filled
    auto load_img = [&](uint32_t s, __nv_bfloat16 const* gsrc, size_t gs, int nrows)
    {
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            int const idx = tid + i * NTHR, r = idx >> 4, ch = idx & 15;
            bool const ok = r < nrows;
            cp16z(s + swsp(r, ch), gsrc + (ok ? r : 0) * gs + ch * 8, ok);
        }
    };

    // K K^T and Q K^T tiles (16 x 8) on the lower block triangle: warp w takes row block iw, n-tiles n0 .. n0+cnt-1
    int iw, n0, cnt;
    switch (w)
    {
    case 0: iw = 3, n0 = 0, cnt = 3; break;
    case 1: iw = 3, n0 = 3, cnt = 3; break;
    case 2: iw = 3, n0 = 6, cnt = 2; break;
    case 3: iw = 2, n0 = 3, cnt = 3; break;
    case 4: iw = 0, n0 = 0, cnt = 2; break;
    case 5: iw = 1, n0 = 0, cnt = 2; break;
    case 6: iw = 2, n0 = 0, cnt = 3; break;
    default: iw = 1, n0 = 2, cnt = 2; break;
    }

    int pend = -1, pend_val = 0; // the previous unit's ready flag (index, value), released by thread 224
    for (int u = ai; u < nu; u += a.na)
    {
        int const kh = u % NHK, gc = u / NHK, slot = gc % R, round = gc / R;
        Chunk const ck = chunk_of(tb, a.nseq, gc);
        size_t const tok0 = (size_t) ck.tok0;
        int const ntok = ck.ntok;
        __syncthreads(); // (0) the previous unit's shared-memory reads and global stores are issued
        load_img(sK, a.k + (tok0 * NHK + kh) * 128, NHK * 128, ntok);
        load_img(sQ, a.q + (tok0 * NHK + kh) * 128, NHK * 128, ntok);
        cp_commit();
        load_img(s0 + A_V1, a.v + (tok0 * NHV + 3 * kh) * 128, NHV * 128, ntok);
        cp_commit();
        if (tid == 224)
        {
            if (pend >= 0)
            {
                __threadfence();
                st_release(a.ready + pend, pend_val);
            }
            if (round > 0)
                wait_ge(a.used + kh * R + slot, 6 * round);
        }

        // ---- gates of the 3 v heads (warps 0..2): G = inclusive cumsum of g, exp(G), beta -> smem (g = beta = 0 past
        // the chunk's end); gam (written once the slot is free)
        float2 gm0, gm1, gm2;
        float* const go = a.gam + ((size_t) (3 * kh + (w < 3 ? w : 0)) * R + slot) * 192;
        if (w < 3)
        {
            int const head = 3 * kh + w, t0 = 2 * lane;
            bool const ok0 = t0 < ntok, ok1 = t0 + 1 < ntok;
            float const l0 = ok0 ? a.g[(tok0 + t0) * NHV + head] : 0.f;
            float const l1 = ok1 ? a.g[(tok0 + t0 + 1) * NHV + head] : 0.f;
            float const b0 = ok0 ? a.beta[(tok0 + t0) * NHV + head] : 0.f;
            float const b1 = ok1 ? a.beta[(tok0 + t0 + 1) * NHV + head] : 0.f;
            float s = l0 + l1;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                float const y = __shfl_up_sync(0xffffffffu, s, o);
                if (lane >= o)
                    s += y;
            }
            float const gcum = __shfl_sync(0xffffffffu, s, 31), ga = s - l1, e0 = __expf(ga), e1 = __expf(s);
            float* const gg = fGates + w * 192;
            *reinterpret_cast<float2*>(gg + t0) = make_float2(ga, s);
            *reinterpret_cast<float2*>(gg + 64 + t0) = make_float2(e0, e1);
            *reinterpret_cast<float2*>(gg + 128 + t0) = make_float2(b0, b1);
            gm0 = make_float2(a.scale * e0, a.scale * e1);
            gm1 = make_float2(__expf(gcum - ga), __expf(gcum - s));
            gm2 = make_float2(__expf(gcum), __expf(gcum));
        }
        cp_wait<1>();    // K, Q
        __syncthreads(); // K, Q landed; gates in smem; the slot is free
        if (w < 3)
        {
            int const t0 = 2 * lane;
            *reinterpret_cast<float2*>(go + t0) = gm0;
            *reinterpret_cast<float2*>(go + 64 + t0) = gm1;
            *reinterpret_cast<float2*>(go + 128 + t0) = gm2;
        }

        float ak[3][4], aq[3][4];
#pragma unroll
        for (int p = 0; p < 3; ++p)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                ak[p][e] = aq[p][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            uint32_t fk[4], fq[4], b01[4], b23[4];
            uint32_t const aoff = swsp(16 * iw + 8 * (mi & 1) + rr, 2 * ks + (mi >> 1));
            ldsm4(fk, sK + aoff);
            ldsm4(fq, sQ + aoff);
            ldsm4(b01, sK + swsp(8 * (n0 + (mi >> 1)) + rr, 2 * ks + (mi & 1)));
            mma(ak[0], fk, b01[0], b01[1]);
            mma(aq[0], fq, b01[0], b01[1]);
            mma(ak[1], fk, b01[2], b01[3]);
            mma(aq[1], fq, b01[2], b01[3]);
            if (cnt > 2)
            {
                ldsm4(b23, sK + swsp(8 * (n0 + 2 + (mi >> 1)) + rr, 2 * ks + (mi & 1)));
                mma(ak[2], fk, b23[0], b23[1]);
                mma(aq[2], fq, b23[0], b23[1]);
            }
        }

        for (int r = 0; r < 3; ++r)
        {
            int const head = 3 * kh + r;
            size_t const hc = (size_t) head * R + slot;
            float const* const gG = fGates + r * 192;
            float const* const gGt = gG + 64;
            float const* const gB = gG + 128;
            uint32_t const sV = s0 + ((r & 1) ? A_V0 : A_V1);

            // (1) the previous head's MMAs are done (TB and its V are dead); for r = 0, the tiles are done (Q is dead)
            __syncthreads();
            if (r < 2)
            {
                load_img(s0 + ((r & 1) ? A_V1 : A_V0), a.v + (tok0 * NHV + head + 1) * 128, NHV * 128, ntok);
                cp_commit();
            }

            // ---- A (fp32, s < t) -> smem, P (bf16, s <= t) -> global image, from this warp's tiles
            {
                int const ta = 16 * iw + g, tb = ta + 8;
                float const Gt0 = gG[ta], Gt1 = gG[tb], bt0 = gB[ta], bt1 = gB[tb];
                uint32_t* const pdst = reinterpret_cast<uint32_t*>(a.pimg + hc * 4096);
#pragma unroll
                for (int p = 0; p < 3; ++p)
                {
                    if (p < cnt)
                    {
                        int const n = n0 + p, s = 8 * n + 2 * t4;
                        float2 const Gs = *reinterpret_cast<float2 const*>(gG + s);
                        float const d00 = __expf(fminf(Gt0 - Gs.x, 0.f)), d01 = __expf(fminf(Gt0 - Gs.y, 0.f));
                        float const d10 = __expf(fminf(Gt1 - Gs.x, 0.f)), d11 = __expf(fminf(Gt1 - Gs.y, 0.f));
                        *reinterpret_cast<float2*>(fA + ta * LDF + s)
                            = make_float2(s < ta ? bt0 * d00 * ak[p][0] : 0.f, s + 1 < ta ? bt0 * d01 * ak[p][1] : 0.f);
                        *reinterpret_cast<float2*>(fA + tb * LDF + s)
                            = make_float2(s < tb ? bt1 * d10 * ak[p][2] : 0.f, s + 1 < tb ? bt1 * d11 * ak[p][3] : 0.f);
                        pdst[(sw64(ta, n) >> 2) + t4] = pack_bf16(
                            s <= ta ? a.scale * d00 * aq[p][0] : 0.f, s + 1 <= ta ? a.scale * d01 * aq[p][1] : 0.f);
                        pdst[(sw64(tb, n) >> 2) + t4] = pack_bf16(
                            s <= tb ? a.scale * d10 * aq[p][2] : 0.f, s + 1 <= tb ? a.scale * d11 * aq[p][3] : 0.f);
                    }
                }
            }
            __syncthreads(); // (2)

            if (w < 4)
            {
                // ---- T = (I + A)^-1, the 16x16 diagonal blocks: warp b inverts block b
                float* const tb = fT + 16 * w * LDF + 16 * w;
                float const* const ab = fA + 16 * w * LDF + 16 * w;
                if (lane < 16)
                { // 8x8 diagonal sub-block sb, column cc, by forward substitution
                    int const sb = lane >> 3, cc = lane & 7;
                    float const* const as = ab + 8 * sb * LDF + 8 * sb;
                    float am[8][8];
#pragma unroll
                    for (int j = 1; j < 8; ++j)
                    {
                        float4 const lo = *reinterpret_cast<float4 const*>(as + j * LDF);
                        float4 const hi = *reinterpret_cast<float4 const*>(as + j * LDF + 4);
                        am[j][0] = lo.x;
                        am[j][1] = lo.y;
                        am[j][2] = lo.z;
                        am[j][3] = lo.w;
                        am[j][4] = hi.x;
                        am[j][5] = hi.y;
                        am[j][6] = hi.z;
                        am[j][7] = hi.w;
                    }
                    float x[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                    {
                        float s = j == cc ? 1.f : 0.f;
#pragma unroll
                        for (int m = 0; m < j; ++m)
                            s = fmaf(-am[j][m], x[m], s);
                        x[j] = s;
                    }
                    float* const ts = tb + 8 * sb * LDF + 8 * sb + cc;
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        ts[j * LDF] = x[j];
                }
                __syncwarp();
                int const ri = lane >> 2, c2 = 2 * (lane & 3);
                { // M = A_21 T_11 -> the block's upper-right 8x8 (scratch)
                    float m0 = 0.f, m1 = 0.f;
#pragma unroll
                    for (int m = 0; m < 8; ++m)
                    {
                        float const av = ab[(8 + ri) * LDF + m];
                        float2 const tv = *reinterpret_cast<float2 const*>(tb + m * LDF + c2);
                        m0 = fmaf(av, tv.x, m0);
                        m1 = fmaf(av, tv.y, m1);
                    }
                    *reinterpret_cast<float2*>(tb + ri * LDF + 8 + c2) = make_float2(m0, m1);
                }
                __syncwarp();
                { // T_21 = -T_22 M
                    float m0 = 0.f, m1 = 0.f;
#pragma unroll
                    for (int m = 0; m < 8; ++m)
                    {
                        float const tv = tb[(8 + ri) * LDF + 8 + m];
                        float2 const mv = *reinterpret_cast<float2 const*>(tb + m * LDF + 8 + c2);
                        m0 = fmaf(tv, mv.x, m0);
                        m1 = fmaf(tv, mv.y, m1);
                    }
                    *reinterpret_cast<float2*>(tb + (8 + ri) * LDF + c2) = make_float2(-m0, -m1);
                }
                __syncwarp();
                *reinterpret_cast<float2*>(tb + ri * LDF + 8 + c2) = make_float2(0.f, 0.f);

                // ---- level 1 (tf32 MMAs): T_10 = -T_11 (A_10 T_00) (warps 0, 1), T_32 = -T_33 (A_32 T_22)
                // (warps 2, 3); warp: which = w >> 1, output n-tile j = w & 1; M = A T in the T rows 0..15,
                // columns 32 + 16 which + 8 j
                bar_named(5 + (w >> 1), 64); // the two diagonal blocks of this pair are done
                int const which = w >> 1, j = w & 1;
                int const r0 = 16 + 32 * which, cb = 32 * which, mc = 32 + 16 * which + 8 * j;
                float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                {
                    if (kk >= j) // T_cb[k][8 j + n] = 0 for k < 8 j
                    {
                        uint32_t af[4], b0, b1;
                        frag_a_tf32(af, fA, LDF, r0, cb + 8 * kk, g, t4);
                        frag_b_tf32(b0, b1, fT, LDF, cb + 8 * kk, cb + 8 * j, g, t4);
                        mma_tf32(d, af, b0, b1);
                    }
                }
                *reinterpret_cast<float2*>(fT + g * LDF + mc + 2 * t4) = make_float2(d[0], d[1]);
                *reinterpret_cast<float2*>(fT + (g + 8) * LDF + mc + 2 * t4) = make_float2(d[2], d[3]);
                __syncwarp();
                float e[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 2; ++kk)
                {
                    uint32_t af[4], b0, b1;
                    frag_a_tf32(af, fT, LDF, r0, r0 + 8 * kk, g, t4);
                    frag_b_tf32(b0, b1, fT, LDF, 8 * kk, mc, g, t4);
                    mma_tf32(e, af, b0, b1);
                }
                *reinterpret_cast<float2*>(fT + (r0 + g) * LDF + cb + 8 * j + 2 * t4) = make_float2(-e[0], -e[1]);
                *reinterpret_cast<float2*>(fT + (r0 + g + 8) * LDF + cb + 8 * j + 2 * t4) = make_float2(-e[2], -e[3]);
            }
            __syncthreads(); // (3)

            // ---- level 2 (tf32 MMAs): T_[23][01] = -T_[23][23] (A_[23][01] T_[01][01]); warp: n-tile j = w & 3 of the
            // 32 columns, m-tile mt = w >> 2; M2 = A T in the T rows 0..31, columns 32..63; warps j and j + 4 pair up
            {
                int const j = w & 3, mt = w >> 2, ra = 32 + 16 * mt;
                float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk)
                {
                    if (kk >= j) // T[k][8 j + n] = 0 for k < 8 j
                    {
                        uint32_t af[4], b0, b1;
                        frag_a_tf32(af, fA, LDF, ra, 8 * kk, g, t4);
                        frag_b_tf32(b0, b1, fT, LDF, 8 * kk, 8 * j, g, t4);
                        mma_tf32(d, af, b0, b1);
                    }
                }
                *reinterpret_cast<float2*>(fT + (16 * mt + g) * LDF + 32 + 8 * j + 2 * t4) = make_float2(d[0], d[1]);
                *reinterpret_cast<float2*>(fT + (16 * mt + g + 8) * LDF + 32 + 8 * j + 2 * t4)
                    = make_float2(d[2], d[3]);
                bar_named(1 + j, 64);
                float e[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk)
                {
                    if (kk < 2 * mt + 2) // T[ra + r][32 + k] = 0 for k > 16 mt + 15
                    {
                        uint32_t af[4], b0, b1;
                        frag_a_tf32(af, fT, LDF, ra, 32 + 8 * kk, g, t4);
                        frag_b_tf32(b0, b1, fT, LDF, 8 * kk, 32 + 8 * j, g, t4);
                        mma_tf32(e, af, b0, b1);
                    }
                }
                *reinterpret_cast<float2*>(fT + (ra + g) * LDF + 8 * j + 2 * t4) = make_float2(-e[0], -e[1]);
                *reinterpret_cast<float2*>(fT + (ra + g + 8) * LDF + 8 * j + 2 * t4) = make_float2(-e[2], -e[3]);
            }
            __syncthreads(); // (4)

            // ---- TB1 = bf16(T diag(beta gamma)), TB2 = bf16(T diag(beta)) (s <= t) into the A region
            {
                int const t = tid >> 2, sb = (tid & 3) * 16;
                uint32_t p1[8], p2[8];
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4)
                {
                    float4 const x = *reinterpret_cast<float4 const*>(fT + t * LDF + sb + 4 * q4);
                    float4 const bb = *reinterpret_cast<float4 const*>(gB + sb + 4 * q4);
                    float4 const gt = *reinterpret_cast<float4 const*>(gGt + sb + 4 * q4);
                    int const s = sb + 4 * q4;
                    float const x0 = s <= t ? x.x * bb.x : 0.f, x1 = s + 1 <= t ? x.y * bb.y : 0.f;
                    float const x2 = s + 2 <= t ? x.z * bb.z : 0.f, x3 = s + 3 <= t ? x.w * bb.w : 0.f;
                    p1[2 * q4] = pack_bf16(x0 * gt.x, x1 * gt.y);
                    p1[2 * q4 + 1] = pack_bf16(x2 * gt.z, x3 * gt.w);
                    p2[2 * q4] = pack_bf16(x0, x1);
                    p2[2 * q4 + 1] = pack_bf16(x2, x3);
                }
                *reinterpret_cast<uint4*>(smem + A_A + sw64(t, sb / 8)) = make_uint4(p1[0], p1[1], p1[2], p1[3]);
                *reinterpret_cast<uint4*>(smem + A_A + sw64(t, sb / 8 + 1)) = make_uint4(p1[4], p1[5], p1[6], p1[7]);
                *reinterpret_cast<uint4*>(smem + A_A + 8192 + sw64(t, sb / 8)) = make_uint4(p2[0], p2[1], p2[2], p2[3]);
                *reinterpret_cast<uint4*>(smem + A_A + 8192 + sw64(t, sb / 8 + 1))
                    = make_uint4(p2[4], p2[5], p2[6], p2[7]);
            }
            if (r < 2)
                cp_wait<1>(); // V of this head (the next head's may be in flight)
            else
                cp_wait<0>();
            __syncthreads(); // (5)

            // ---- W' = TB1 K, U = TB2 V: warp w -> columns 16w .. 16w + 15. k-step kk (16 tokens) adds to row blocks
            // i >= kk; row block kk is then complete and goes out while the later k-steps run
            __nv_bfloat16* const wdst = a.wimg + hc * 8192;
            __nv_bfloat16* const udst = a.uimg + hc * 8192;
            float wa[4][2][4], ua[4][2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int jj = 0; jj < 2; ++jj)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        wa[i][jj][e] = ua[i][jj][e] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                uint32_t bk[4], bv[4];
                uint32_t const boff = swsp(16 * kk + 8 * (mi & 1) + rr, 2 * w + (mi >> 1));
                ldsm4t(bk, sK + boff);
                ldsm4t(bv, sV + boff);
#pragma unroll
                for (int i = kk; i < 4; ++i)
                {
                    uint32_t a1[4], a2[4];
                    uint32_t const aoff = sw64(16 * i + 8 * (mi & 1) + rr, 2 * kk + (mi >> 1));
                    ldsm4(a1, sA + aoff);
                    ldsm4(a2, sA + 8192 + aoff);
                    mma(wa[i][0], a1, bk[0], bk[1]);
                    mma(wa[i][1], a1, bk[2], bk[3]);
                    mma(ua[i][0], a2, bv[0], bv[1]);
                    mma(ua[i][1], a2, bv[2], bv[3]);
                }
                stg_block16(wdst, wa[kk], 16 * kk, 2 * w, g, t4);
                stg_block16(udst, ua[kk], 16 * kk, 2 * w, g, t4);
            }
        }
        pend = kh * R + slot;
        pend_val = gc + 1;
    }
    __syncthreads();
    if (tid == 224 && pend >= 0)
    {
        __threadfence();
        st_release(a.ready + pend, pend_val);
    }
}

// ======================================================================= state role (4 compute warps + 1 load warp)
constexpr int NB_WQ_FULL = 2, NB_WQ_FREE = 3, NB_KUP_FULL = 4, NB_KUP_FREE = 5, NB_CNT = NST_THR + 32;

__device__ __forceinline__ void bar_arrive(int id, int n)
{
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

// load warp: N16 x 16 bytes, linear
template <int N16>
__device__ __forceinline__ void copy_lin32(uint32_t s, __nv_bfloat16 const* g, int lane)
{
#pragma unroll 8
    for (int i = 0; i < N16 / 32; ++i)
    {
        int const idx = lane + 32 * i;
        cp16(s + idx * 16, g + idx * 8);
    }
}

// load warp: 64 rows x 128 of a [T, 16, 128] tensor (row stride 16 x 128) -> split image; rows >= nrows zero-filled
__device__ __forceinline__ void load_rows32(uint32_t s, __nv_bfloat16 const* g, int lane, int nrows)
{
#pragma unroll 8
    for (int i = 0; i < 32; ++i)
    {
        int const idx = lane + 32 * i, r = idx >> 4, ch = idx & 15;
        bool const ok = r < nrows;
        cp16z(s + swsp(r, ch), g + (size_t) (ok ? r : 0) * NHK * 128 + ch * 8, ok);
    }
}

__device__ __forceinline__ void stateRole(CoreArgs const& a, int si, uint8_t* smem)
{
    int const tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (w > 4)
        return;
    int const g = lane >> 2, t4 = lane & 3, mi = lane >> 3, rr = lane & 7;
    int const head = si >> 1, half = si & 1, kh = head / 3;
    int const* const tb = reinterpret_cast<int const*>(smem + TB_OFF);
    int const nseq = a.nseq, nc = tb[NSEQ_MAX + 1 + nseq], R = a.ring;
    uint32_t const s0 = smem_u32(smem);
    uint32_t const sW = s0 + S_W, sQ = s0 + S_Q, sK = s0 + S_K, sU = s0 + S_U, sP = s0 + S_P, sG = s0 + S_G,
                   sO = s0 + S_O;
    float const* gS = reinterpret_cast<float const*>(smem + S_G);

    if (w == 4)
    {
        // ---------------- load warp
        int const* const rdy = a.ready + kh * R;
        int* const usd = a.used + kh * R;
        auto issue_wq = [&](int c)
        {
            size_t const sl = c % R;
            Chunk const ck = chunk_of(tb, nseq, c);
            copy_lin32<1024>(sW, a.wimg + ((size_t) head * R + sl) * 8192, lane);
            load_rows32(sQ, a.q + ((size_t) ck.tok0 * NHK + kh) * 128, lane, ck.ntok);
            cp_commit();
        };
        auto issue_kup = [&](int c)
        {
            size_t const sl = c % R;
            Chunk const ck = chunk_of(tb, nseq, c);
            load_rows32(sK, a.k + ((size_t) ck.tok0 * NHK + kh) * 128, lane, ck.ntok);
            copy_lin32<512>(sU, a.uimg + ((size_t) head * R + sl) * 8192 + 4096 * half, lane);
            copy_lin32<512>(sP, a.pimg + ((size_t) head * R + sl) * 4096, lane);
            float const* const gsrc = a.gam + ((size_t) head * R + sl) * 192;
            cp16(sG + lane * 16, gsrc + lane * 4);
            if (lane < 16)
                cp16(sG + (32 + lane) * 16, gsrc + (32 + lane) * 4);
            cp_commit();
        };
        if (nc > 0)
        {
            if (lane == 0)
                wait_ge(rdy, 1);
            __syncwarp();
            issue_wq(0);
            issue_kup(0);
        }
        for (int c = 0; c < nc; ++c)
        {
            cp_wait<1>(); // W', Q (c)
            bar_arrive(NB_WQ_FULL, NB_CNT);
            cp_wait<0>(); // K, U, P, gam (c)
            bar_arrive(NB_KUP_FULL, NB_CNT);
            __syncwarp();
            if (lane == 0)
                red_release_add(usd + c % R, 1); // every copy from slot c % R has landed
            if (c + 1 < nc)
            {
                if (lane == 0)
                    wait_ge(rdy + (c + 1) % R, c + 2);
                __syncwarp();
                bar_named(NB_WQ_FREE, NB_CNT); // the compute warps are done with W', Q (c)
                issue_wq(c + 1);
            }
            bar_named(NB_KUP_FREE, NB_CNT); // ... with K, U, P, gam (c), and O(c) is in its buffer
            // O(c) -> global: the chunk's valid tokens x 128 B
            uint8_t const* const ob = smem + S_O + (c & 1) * 8192;
            Chunk const ck = chunk_of(tb, nseq, c);
#pragma unroll
            for (int i = 0; i < 16; ++i)
            {
                int const idx = lane + 32 * i, row = idx >> 3, ch = idx & 7;
                uint4 const val = *reinterpret_cast<uint4 const*>(ob + sw64(row, ch));
                if (row < ck.ntok)
                    *reinterpret_cast<uint4*>(a.o + ((size_t) (ck.tok0 + row) * NHV + head) * 128 + half * 64 + ch * 8)
                        = val;
            }
            if (c + 1 < nc)
                issue_kup(c + 1);
        }
        return;
    }

    // ---------------- compute warps 0..3: the state rows v0 = 64 half + 16 w + g and v0 + 8; n-tile n covers keys
    // 8n .. 8n + 7
    int const v0 = half * 64 + 16 * w + g;
    float h[16][4];
    {
        // an empty sequence keeps its state: h1 = h0 for this CTA's rows
        int const* const chk = tb + NSEQ_MAX + 1;
        for (int n = 0; n < nseq; ++n)
            if (chk[n] == chk[n + 1])
            {
                size_t const off = ((size_t) n * NHV + head) * 128 * 128;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                {
                    *reinterpret_cast<float2*>(a.h1 + off + v0 * 128 + 8 * j + 2 * t4)
                        = *reinterpret_cast<float2 const*>(a.h0 + off + v0 * 128 + 8 * j + 2 * t4);
                    *reinterpret_cast<float2*>(a.h1 + off + (v0 + 8) * 128 + 8 * j + 2 * t4)
                        = *reinterpret_cast<float2 const*>(a.h0 + off + (v0 + 8) * 128 + 8 * j + 2 * t4);
                }
            }
    }

    for (int c = 0; c < nc; ++c)
    {
        Chunk const ck = chunk_of(tb, nseq, c);
        if (ck.first)
        {
            float const* hp = a.h0 + ((size_t) ck.n * NHV + head) * 128 * 128;
#pragma unroll
            for (int n = 0; n < 16; ++n)
            {
                float2 const f0 = *reinterpret_cast<float2 const*>(hp + v0 * 128 + 8 * n + 2 * t4);
                float2 const f1 = *reinterpret_cast<float2 const*>(hp + (v0 + 8) * 128 + 8 * n + 2 * t4);
                h[n][0] = f0.x;
                h[n][1] = f0.y;
                h[n][2] = f1.x;
                h[n][3] = f1.y;
            }
        }
        bar_named(NB_WQ_FULL, NB_CNT); // W', Q (c) in shared memory

        // ---- Z = h W'^T, Y = h Q^T over 8 k-steps of 16 keys
        float z[8][4], y[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                z[j][e] = y[j][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            uint32_t const a0 = pack_bf16(h[2 * ks][0], h[2 * ks][1]);
            uint32_t const a1 = pack_bf16(h[2 * ks][2], h[2 * ks][3]);
            uint32_t const a2 = pack_bf16(h[2 * ks + 1][0], h[2 * ks + 1][1]);
            uint32_t const a3 = pack_bf16(h[2 * ks + 1][2], h[2 * ks + 1][3]);
#pragma unroll
            for (int np = 0; np < 4; ++np)
            {
                uint32_t const off = swsp(8 * (2 * np + (mi >> 1)) + rr, 2 * ks + (mi & 1));
                uint32_t bw[4], bx[4];
                ldsm4(bw, sW + off);
                ldsm4(bx, sQ + off);
                mma(z[2 * np], a0, a1, a2, a3, bw[0], bw[1]);
                mma(z[2 * np + 1], a0, a1, a2, a3, bw[2], bw[3]);
                mma(y[2 * np], a0, a1, a2, a3, bx[0], bx[1]);
                mma(y[2 * np + 1], a0, a1, a2, a3, bx[2], bx[3]);
            }
        }
        bar_arrive(NB_WQ_FREE, NB_CNT);
        bar_named(NB_KUP_FULL, NB_CNT); // K, U, P, gam (c) in shared memory

                                        // ---- N = U^T - Z (in z): f[2m], f[2m + 1] = rows lo, hi of n-tile 2q + m
#pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            uint32_t f[4];
            ldsm4t(f, sU + sw64(8 * (2 * q + (mi >> 1)) + rr, 2 * w + (mi & 1)));
#pragma unroll
            for (int m = 0; m < 2; ++m)
            {
                int const j = 2 * q + m;
                float2 const ua = unpack_bf16(f[2 * m]), ub = unpack_bf16(f[2 * m + 1]);
                z[j][0] = ua.x - z[j][0];
                z[j][1] = ua.y - z[j][1];
                z[j][2] = ub.x - z[j][2];
                z[j][3] = ub.y - z[j][3];
            }
        }
        // ---- O^T = gq * Y + bf16(N) P^T, in y
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            float2 const gq = *reinterpret_cast<float2 const*>(gS + 8 * j + 2 * t4);
            y[j][0] *= gq.x;
            y[j][1] *= gq.y;
            y[j][2] *= gq.x;
            y[j][3] *= gq.y;
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            uint32_t const a0 = pack_bf16(z[2 * ks][0], z[2 * ks][1]);
            uint32_t const a1 = pack_bf16(z[2 * ks][2], z[2 * ks][3]);
            uint32_t const a2 = pack_bf16(z[2 * ks + 1][0], z[2 * ks + 1][1]);
            uint32_t const a3 = pack_bf16(z[2 * ks + 1][2], z[2 * ks + 1][3]);
#pragma unroll
            for (int np = ks; np < 4; ++np) // P^T[s][t] = 0 for s > t
            {
                uint32_t bp[4];
                ldsm4(bp, sP + sw64(8 * (2 * np + (mi >> 1)) + rr, 2 * ks + (mi & 1)));
                mma(y[2 * np], a0, a1, a2, a3, bp[0], bp[1]);
                mma(y[2 * np + 1], a0, a1, a2, a3, bp[2], bp[3]);
            }
        }
        // O^T -> smem [tok][v] (transposed), 4 x stmatrix.x4.trans per warp, buffer c & 1
        uint32_t const sOc = sO + (c & 1) * 8192;
#pragma unroll
        for (int jp = 0; jp < 4; ++jp)
        {
            int const tok = 8 * (2 * jp + (mi >> 1)) + rr;
            stsm4t(sOc + sw64(tok, 2 * w + (mi & 1)), pack_bf16(y[2 * jp][0], y[2 * jp][1]),
                pack_bf16(y[2 * jp][2], y[2 * jp][3]), pack_bf16(y[2 * jp + 1][0], y[2 * jp + 1][1]),
                pack_bf16(y[2 * jp + 1][2], y[2 * jp + 1][3]));
        }

        // ---- h = gC h + bf16(N * gu) K over 4 k-steps of 16 tokens
        float const gC = gS[128];
#pragma unroll
        for (int n = 0; n < 16; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                h[n][e] *= gC;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            float2 const gu0 = *reinterpret_cast<float2 const*>(gS + 64 + 16 * ks + 2 * t4);
            float2 const gu1 = *reinterpret_cast<float2 const*>(gS + 64 + 16 * ks + 8 + 2 * t4);
            uint32_t const a0 = pack_bf16(z[2 * ks][0] * gu0.x, z[2 * ks][1] * gu0.y);
            uint32_t const a1 = pack_bf16(z[2 * ks][2] * gu0.x, z[2 * ks][3] * gu0.y);
            uint32_t const a2 = pack_bf16(z[2 * ks + 1][0] * gu1.x, z[2 * ks + 1][1] * gu1.y);
            uint32_t const a3 = pack_bf16(z[2 * ks + 1][2] * gu1.x, z[2 * ks + 1][3] * gu1.y);
#pragma unroll
            for (int np = 0; np < 8; ++np)
            {
                uint32_t bk[4];
                ldsm4t(bk, sK + swsp(16 * ks + 8 * (mi & 1) + rr, 2 * np + (mi >> 1)));
                mma(h[2 * np], a0, a1, a2, a3, bk[0], bk[1]);
                mma(h[2 * np + 1], a0, a1, a2, a3, bk[2], bk[3]);
            }
        }
        bar_arrive(NB_KUP_FREE, NB_CNT); // done with K, U, P, gam (c); O(c) written
        if (ck.last)
        {
            float* hp = a.h1 + ((size_t) ck.n * NHV + head) * 128 * 128;
#pragma unroll
            for (int n = 0; n < 16; ++n)
            {
                *reinterpret_cast<float2*>(hp + v0 * 128 + 8 * n + 2 * t4) = make_float2(h[n][0], h[n][1]);
                *reinterpret_cast<float2*>(hp + (v0 + 8) * 128 + 8 * n + 2 * t4) = make_float2(h[n][2], h[n][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(NTHR, 1) gdnPrefillCoreKernel(CoreArgs const a)
{
    extern __shared__ __align__(1024) uint8_t smem[];
    // chunk table: tok[n] = cu[n], chk[n] = the first global chunk of sequence n (n <= N; chk[N] = the chunk count)
    if (threadIdx.x < 32)
    {
        int* const tb = reinterpret_cast<int*>(smem + TB_OFF);
        int const lane = threadIdx.x;
        int carry = 0;
        for (int base = 0; base <= a.nseq; base += 32)
        {
            int const n = base + lane;
            int const nch = n < a.nseq ? (int) ((a.cu[n + 1] - a.cu[n] + 63) >> 6) : 0;
            int x = nch;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1)
            {
                int const y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o)
                    x += y;
            }
            if (n <= a.nseq)
            {
                tb[n] = (int) a.cu[n];
                tb[NSEQ_MAX + 1 + n] = carry + x - nch;
            }
            carry += __shfl_sync(0xffffffffu, x, 31);
        }
    }
    __syncthreads();
    // roles by block index: the first na blocks are aux CTAs, the rest state CTAs (one block per SM)
    if ((int) blockIdx.x < a.na)
        auxRole(a, (int) blockIdx.x, smem);
    else
        stateRole(a, (int) blockIdx.x - a.na, smem);
}

} // namespace

void invokeGdnPrefillCore(GdnPrefillCoreParams const& p, cudaStream_t stream)
{
    TLLM_CHECK_WITH_INFO(p.ring >= 2, "gdnPrefillCore: the ring needs at least 2 chunk slots");
    TLLM_CHECK_WITH_INFO(p.numSeqs >= 1 && p.numSeqs <= kGdnPrefillCoreMaxSeqs,
        "gdnPrefillCore: 1 to %d sequences, got %d", kGdnPrefillCoreMaxSeqs, p.numSeqs);
    int const device = tensorrt_llm::common::getDevice();
    int const numSms = tensorrt_llm::common::getMultiProcessorCount();
    TLLM_CHECK_WITH_INFO(numSms > NSTATE, "gdnPrefillCore needs more than %d SMs", NSTATE);
    // once per device: the dynamic shared memory beyond 48 KB
    static std::atomic<uint64_t> configured{0};
    uint64_t const bit = device < 64 ? (uint64_t{1} << device) : 0;
    if (bit == 0 || !(configured.load(std::memory_order_acquire) & bit))
    {
        TLLM_CUDA_CHECK(
            cudaFuncSetAttribute(gdnPrefillCoreKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SM_BYTES));
        configured.fetch_or(bit, std::memory_order_acq_rel);
    }
    auto* const ws = static_cast<uint8_t*>(p.workspace);
    int* const flags = reinterpret_cast<int*>(ws + wsFlagsOffset(p.ring));
    TLLM_CUDA_CHECK(cudaMemsetAsync(flags, 0, 2 * NHK * p.ring * sizeof(int), stream));

    CoreArgs a{};
    a.q = static_cast<__nv_bfloat16 const*>(p.q);
    a.k = static_cast<__nv_bfloat16 const*>(p.k);
    a.v = static_cast<__nv_bfloat16 const*>(p.v);
    a.g = p.g;
    a.beta = p.beta;
    a.wimg = reinterpret_cast<__nv_bfloat16*>(ws);
    a.uimg = reinterpret_cast<__nv_bfloat16*>(ws + wsUimgOffset(p.ring));
    a.pimg = reinterpret_cast<__nv_bfloat16*>(ws + wsPimgOffset(p.ring));
    a.gam = reinterpret_cast<float*>(ws + wsGamOffset(p.ring));
    a.ready = flags;
    a.used = flags + NHK * p.ring;
    a.h0 = p.h0;
    a.h1 = p.h1;
    a.cu = p.cuSeqlens;
    a.o = static_cast<__nv_bfloat16*>(p.o);
    a.nseq = p.numSeqs;
    a.ring = p.ring;
    a.na = numSms - NSTATE;
    a.scale = p.scale;

    // one CTA per SM (its shared memory and registers admit no second), all co-resident
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(numSms));
    cfg.blockDim = dim3(NTHR);
    cfg.dynamicSmemBytes = SM_BYTES;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    TLLM_CUDA_CHECK(cudaLaunchKernelEx(&cfg, gdnPrefillCoreKernel, a));
}

} // namespace kernels

TRTLLM_MV2_NAMESPACE_END
