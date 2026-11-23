// Multi-token AVX-512 i-quant dot products, ported from Strata (https://github.com/Niko1221/Strata, commit 6e38f588a,
// engine/src/kernels/cpu/iq_avx512.cpp, the iq512x rows; MIT License, Copyright (c) 2026 Niko1221 and the Strata contributors).
//
// ggml-cpu's x86 dot products for these formats are AVX2 and single-token: every token decodes the weights again. Here 64
// values are decoded once (grid lookups, one 64-bit sign mask, a vector of scales) and every token applies them with a masked
// subtract, a maddubs and a vpdpwssd. The sums follow ggml's AVX2 dot: the integer lanes of a block fold to eight, the block
// scale is f16(d) * y.d, eight float lanes accumulate across blocks, ggml's horizontal sum and the format's constant come last.
// The grid lookups are scalar loads (gathers are slow on client cores with the GDS microcode).
//
// Built for AVX-512 F/BW/VL/VNNI/VPOPCNTDQ; called only after the CPUID check in hpcache_iq512_dot().

#include "hpcache-iq512.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace {

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }
inline uint32_t u32(const uint8_t * p) { uint32_t v; memcpy(&v, p, 4); return v; }
inline uint16_t u16(const uint8_t * p) { uint16_t v; memcpy(&v, p, 2); return v; }
inline uint64_t u64(const uint8_t * p) { uint64_t v; memcpy(&v, p, 8); return v; }

// bytes ahead of the decode to prefetch (the weight rows stream from DRAM)
constexpr int PREFETCH_AHEAD = 2048;

// lanes 0-7 -> s0, 8-15 -> s1, 16-23 -> s2, 24-31 -> s3 (int16 lanes of a maddubs result: two values each)
inline __m512i scales4(int s0, int s1, int s2, int s3) {
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}

// The sign masks of IQ2_XXS / IQ2_XS / IQ3_XXS come from a 7-bit index whose 8th bit is the parity of the other seven
// (ksigns_iq2xs[i] = i | parity(i) << 7): popcount makes all eight groups of a 64-value chunk in one vector.
inline __mmask64 sign_mask_from_idx(__m256i si) {
    const __m256i par = _mm256_slli_epi32(_mm256_and_si256(_mm256_popcnt_epi32(si), _mm256_set1_epi32(1)), 7);
    return _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(_mm256_cvtepi32_epi8(_mm256_or_si256(si, par))));
}
// four 7-bit fields of each of two words -> eight dwords
inline __m256i sign_idx_xxs(uint32_t lo4, uint32_t hi4) {
    const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi32((int) lo4)), _mm_set1_epi32((int) hi4), 1);
    return _mm256_and_si256(_mm256_srlv_epi32(w, _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)), _mm256_set1_epi32(127));
}

// per format: 64 values (chunk j of a 256-value block) -> grid magnitudes g, sign mask m, scales sc
template <int TY> struct fmt;

template <> struct fmt<GGML_TYPE_IQ2_XXS> {   // d, qs[32] u16
    static constexpr int   bytes = 66;
    static constexpr float K     = 0.125f;
    static inline void decode(const uint8_t * b, int j, __m512i & g, __mmask64 & m, __m512i & sc) {
        const uint8_t * q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        g = _mm512_set_epi64((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                             (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255],
                             (long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                             (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        m = sign_mask_from_idx(sign_idx_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct fmt<GGML_TYPE_IQ2_XS> {   // d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int   bytes = 74;
    static constexpr float K     = 0.125f;
    static inline void decode(const uint8_t * b, int j, __m512i & g, __mmask64 & m, __m512i & sc) {
        const uint8_t * q = b + 2 + 16 * j;
        uint16_t v[8];
        memcpy(v, q, 16);
        g = _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                             (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                             (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                             (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        m = sign_mask_from_idx(_mm256_srli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) q)), 9));
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct fmt<GGML_TYPE_IQ2_S> {   // d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int   bytes = 82;
    static constexpr float K     = 0.125f;
    static inline void decode(const uint8_t * b, int j, __m512i & g, __mmask64 & m, __m512i & sc) {
        const uint8_t * qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        g = _mm512_set_epi64((long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)],
                             (long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                             (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
        m = _cvtu64_mask64(u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        sc = scales4(2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct fmt<GGML_TYPE_IQ3_XXS> {   // d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int   bytes = 98;
    static constexpr float K     = 0.25f;
    static inline void decode(const uint8_t * b, int j, __m512i & g, __mmask64 & m, __m512i & sc) {
        const uint8_t * q = b + 2 + 16 * j;
        g = _mm512_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                             (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]],  (int) iq3xxs_grid[q[8]],
                             (int) iq3xxs_grid[q[7]],  (int) iq3xxs_grid[q[6]],  (int) iq3xxs_grid[q[5]],  (int) iq3xxs_grid[q[4]],
                             (int) iq3xxs_grid[q[3]],  (int) iq3xxs_grid[q[2]],  (int) iq3xxs_grid[q[1]],  (int) iq3xxs_grid[q[0]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), c = u32(b + 2 + 64 + 8 * j + 4);
        m = sign_mask_from_idx(sign_idx_xxs(a, c));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (c >> 28) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

template <> struct fmt<GGML_TYPE_IQ3_S> {   // d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int   bytes = 110;
    static constexpr float K     = 1.0f;
    static inline void decode(const uint8_t * b, int j, __m512i & g, __mmask64 & m, __m512i & sc) {
        const uint8_t * q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
#define G3(k, h, kk) (int) iq3s_grid[q[k] | (((h >> kk) & 1) << 8)]
        g = _mm512_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                             G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1),  G3(8, h1, 0),
                             G3(7, h0, 7),  G3(6, h0, 6),  G3(5, h0, 5),  G3(4, h0, 4),
                             G3(3, h0, 3),  G3(2, h0, 2),  G3(1, h0, 1),  G3(0, h0, 0));
#undef G3
        m = _cvtu64_mask64(u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        sc = scales4(sa, sa, sb, sb);
    }
};

inline __m256i fold256(__m512i a) { return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1)); }

inline float hsum8_ggml(__m256 x) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int TY, int NT>
inline void row_dot(const uint8_t * row, int nblocks, const block_q8_K * const * y, float * res) {
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) {
        accf[t] = _mm256_setzero_ps();
    }
    const __m512i zero = _mm512_setzero_si512();
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t * blk = row + (size_t) i * fmt<TY>::bytes;
        _mm_prefetch((const char *) blk + PREFETCH_AHEAD, _MM_HINT_T0);
        _mm_prefetch((const char *) blk + PREFETCH_AHEAD + 64, _MM_HINT_T0);
        __m512i acci[NT];
        for (int t = 0; t < NT; ++t) {
            acci[t] = _mm512_setzero_si512();
        }
        for (int j = 0; j < 4; ++j) {
            __m512i g, sc;
            __mmask64 m;
            fmt<TY>::decode(blk, j, g, m, sc);
            for (int t = 0; t < NT; ++t) {
                const __m512i yv = _mm512_loadu_si512((const void *) (y[t][i].qs + 64 * j));
                const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                acci[t] = _mm512_dpwssd_epi32(acci[t], _mm512_maddubs_epi16(g, ys), sc);
            }
        }
        const float dx = h2f(u16(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold256(acci[t])), accf[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res[t] = fmt<TY>::K * hsum8_ggml(accf[t]);
    }
}

template <int TY>
void dot_nt(int n, const void * row, const void * const * act, int nt, float * res) {
    const uint8_t * w = static_cast<const uint8_t *>(row);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const block_q8_K * y[4];
        const int k = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < k; ++t) {
            y[t] = static_cast<const block_q8_K *>(act[t0 + t]);
        }
        switch (k) {
            case 1:  row_dot<TY, 1>(w, nb, y, res + t0); break;
            case 2:  row_dot<TY, 2>(w, nb, y, res + t0); break;
            case 3:  row_dot<TY, 3>(w, nb, y, res + t0); break;
            default: row_dot<TY, 4>(w, nb, y, res + t0); break;
        }
    }
}

bool cpu_ok() {
    static const bool ok = [] {
        int r[4];
#if defined(_MSC_VER)
        __cpuid(r, 0);
        if (r[0] < 7) {
            return false;
        }
        __cpuidex(r, 1, 0);
        const bool osxsave = (r[2] & (1 << 27)) != 0;
        __cpuidex(r, 7, 0);
#else
        unsigned a, b, c, d;
        __cpuid(0, a, b, c, d);
        if (a < 7) {
            return false;
        }
        __cpuid_count(1, 0, a, b, c, d);
        const bool osxsave = (c & (1u << 27)) != 0;
        __cpuid_count(7, 0, a, b, c, d);
        r[0] = (int) a; r[1] = (int) b; r[2] = (int) c; r[3] = (int) d;
#endif
        if (!osxsave || (_xgetbv(0) & 0xE6) != 0xE6) {   // XMM/YMM/opmask/ZMM state enabled by the OS
            return false;
        }
        const bool f    = (r[1] & (1 << 16)) != 0;
        const bool bw   = (r[1] & (1 << 30)) != 0;
        const bool vl   = (r[1] & (1u << 31)) != 0;
        const bool vnni = (r[2] & (1 << 11)) != 0;
        const bool popc = (r[2] & (1 << 14)) != 0;
        return f && bw && vl && vnni && popc && getenv("HPCACHE_NO_IQ512") == nullptr;
    }();
    return ok;
}

} // namespace

hpcache_multi_dot_t hpcache_iq512_dot(ggml_type type) {
    if (!cpu_ok()) {
        return nullptr;
    }
    switch (type) {
        case GGML_TYPE_IQ2_XXS: return dot_nt<GGML_TYPE_IQ2_XXS>;
        case GGML_TYPE_IQ2_XS:  return dot_nt<GGML_TYPE_IQ2_XS>;
        case GGML_TYPE_IQ2_S:   return dot_nt<GGML_TYPE_IQ2_S>;
        case GGML_TYPE_IQ3_XXS: return dot_nt<GGML_TYPE_IQ3_XXS>;
        case GGML_TYPE_IQ3_S:   return dot_nt<GGML_TYPE_IQ3_S>;
        default:                return nullptr;
    }
}

#else

hpcache_multi_dot_t hpcache_iq512_dot(ggml_type) {
    return nullptr;
}

#endif
