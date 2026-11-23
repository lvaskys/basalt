// SPDX-License-Identifier: MIT
// Trellis lane decoding shared by CUDA expert decode and prompt MMQ.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "basalt/ggml/ggml_common_tq.h"
#include "tq_lut_i8.cuh"

namespace basalt::kernels::trellis {

// ---------------------------------------------------------------- APR trellis types (ggml 144 TQ2_T, 145 TQK6, 146 TQK7,
// 147-149 TQP5 / TQP6 / TQP7)
// Adapted from the agention llama.cpp fork's ggml-cuda/tq.cuh (MIT; format in ggml_common_tq.h).  A 128-value block
// is 8 lanes of 16 values: 4 trellis steps of TQ2_T / TQK, 8 steps of TQP (one codebook point each); the dot of lane
// l reads q8_1 block l/2, ints 4(l&1).
template<int TY> struct TqInfo;
template<> struct TqInfo<144> { using block_t = block_tq2_t; static constexpr bool pair = false; };   // byte-aligned, no K
template<> struct TqInfo<145> { using block_t = block_tqk6; static constexpr int K = 6; static constexpr bool pair = false; };
template<> struct TqInfo<146> { using block_t = block_tqk7; static constexpr int K = 7; static constexpr bool pair = false; };
template<> struct TqInfo<147> { using block_t = block_tqp5; static constexpr int K = 5; static constexpr bool pair = true; };
template<> struct TqInfo<148> { using block_t = block_tqp6; static constexpr int K = 6; static constexpr bool pair = true; };
template<> struct TqInfo<149> { using block_t = block_tqp7; static constexpr int K = 7; static constexpr bool pair = true; };
template<int TY> inline constexpr bool kTq = TY >= 144 && TY <= 149;
static __device__ __forceinline__ float tq_h2f(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
// the four unscaled weights of the step with state s: (a.x, a.y, b.x, b.y)
static __device__ __forceinline__ void tq_step(uint32_t s, float2& a, float2& b) {
    const uint32_t* lut = (const uint32_t*) tq_lut_f16;
    const uint32_t x = (s & TQ_STATE_MASK) * 0x9e3779b1u;
    const uint32_t pa = lut[x >> 21], pb = lut[(x >> 10) & 2047u];
    a = make_float2(tq_h2f(pa & 0xFFFFu), tq_h2f(pa >> 16));
    b = make_float2(tq_h2f(pb & 0xFFFFu), tq_h2f(pb >> 16));
}
// the states of steps 4l..4l+3 of one block (qs is 2-byte aligned: every trellis block has an even size)
template<int TY>
__device__ __forceinline__ void tq_states4(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* qs16 = (const uint16_t*) qs;
    if constexpr (TY == 144) {   // s_t = qs[(t + 31) % 32] << 8 | qs[t]
        const uint32_t w01 = qs16[2 * l + 0], w23 = qs16[2 * l + 1];
        const uint32_t prev = qs[(4 * l + 31) & 31];
        const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
        s[0] = (prev << 8) | b0;
        s[1] = (b0 << 8) | b1;
        s[2] = (b1 << 8) | b2;
        s[3] = (b2 << 8) | b3;
    } else {
        // step t's state: the 16 stream bits from bit (31 - t)*K, circular over 2K u16 words; steps 4l..4l+3 all
        // lie in the four words from (28 - 4l)*K >> 4
        constexpr int K = TqInfo<TY>::K, nwords = 2 * K;
        const int off3 = (28 - 4 * l) * K, wb = off3 >> 4, r = off3 & 15;
        const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
        const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
        const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
        const uint64_t v = (uint64_t) qs16[wb] | ((uint64_t) qs16[wi1] << 16) | ((uint64_t) qs16[wi2] << 32) |
                           ((uint64_t) qs16[wi3] << 48);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = (uint32_t) (v >> (r + (3 - i) * K)) & 0xFFFFu;
    }
}
// TQP: the 15-bit states of steps 8l..8l+7 (s[j] = step 8l + j).  Step t's window starts at stream bit (63 - t)*K, so
// the lane's steps lie in the bits from S = (56 - 8l)*K: step 8l + j at S + (7 - j)*K.  S = 8*(7 - l)*K, so r = S & 15
// is 0 or 8 and r + 7*K + 15 <= 72: five u16 words (wrapped modulo the 4*K words of the stream) cover it, the fifth
// only when r + 7*K + 15 > 64 (never for K = 5).
template<int TY>
__device__ __forceinline__ void tqp_states8(const uint8_t* qs, int l, uint32_t s[8]) {
    constexpr int K = TqInfo<TY>::K, nwords = 4 * K;
    const uint16_t* qs16 = (const uint16_t*) qs;
    const int S = (56 - 8 * l) * K, wb = S >> 4, r = S & 15;
    const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
    const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
    const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
    uint64_t v = (uint64_t) qs16[wb] | ((uint64_t) qs16[wi1] << 16) | ((uint64_t) qs16[wi2] << 32) |
                 ((uint64_t) qs16[wi3] << 48);
    v >>= r;
    if constexpr (8 + 7 * K + TQ_STATE_BITS > 64) {
        const int wi4 = wb + 4 >= nwords ? wb + 4 - nwords : wb + 4;
        v |= r ? (uint64_t) qs16[wi4] << (64 - r) : 0;   // r = 0 needs no fifth word (and a shift by 64 is undefined)
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = (uint32_t) (v >> ((7 - j) * K)) & TQ_STATE_MASK;
}
// The 8 codebook points of lane l in weight-pair order (point p = weights 16l + 2p, 16l + 2p + 1): every trellis
// type reduces a lane to these, and the int8 dot (tq_load) and the fp16 dequantizer (dq_tq) both read them.
template<int TY>
__device__ __forceinline__ void tq_lane_idx(const uint8_t* qs, int l, uint32_t idx[8]) {
    if constexpr (TqInfo<TY>::pair) {
        uint32_t s[8];
        tqp_states8<TY>(qs, l, s);
#pragma unroll
        for (int j = 0; j < 8; ++j) idx[j] = (s[j] * 0x9e3779b1u) >> 21;
    } else {
        uint32_t s[4];
        tq_states4<TY>(qs, l, s);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t x = (s[i] & TQ_STATE_MASK) * 0x9e3779b1u;
            idx[2 * i + 0] = x >> 21;
            idx[2 * i + 1] = (x >> 10) & 2047u;
        }
    }
}
// One lane's 16 weights as four packed int8 words. The block scale d is kept separate
// from TQ_LUT_I8_SCALE, which converts the int8 codebook back to its original units.
struct TqLane { int q[4]; float d; };
// lut: the int8 codebook, tq_lut_i8 in global memory or its copy in shared memory (stage_iq_grid, the same bytes)
template<int TY>
__device__ __forceinline__ TqLane tq_load_lut(const void* __restrict__ vbq, int kbx, int iqs,
                                              const uint16_t* __restrict__ lut) {
    const auto* b = (const typename TqInfo<TY>::block_t*) vbq + kbx;
    uint32_t idx[8];
    tq_lane_idx<TY>(b->qs, iqs / 4, idx);
    TqLane r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r.q[i] = (int) ((uint32_t) lut[idx[2 * i]] | ((uint32_t) lut[idx[2 * i + 1]] << 16));
    r.d = tq_h2f(b->d);
    return r;
}
template<int TY>
__device__ __forceinline__ TqLane tq_load(const void* __restrict__ vbq, int kbx, int iqs) {
    return tq_load_lut<TY>(vbq, kbx, iqs, tq_lut_i8);
}
}  // namespace basalt::kernels::trellis
