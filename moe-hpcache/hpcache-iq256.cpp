// Multi-token i-quant dot products for AVX2 + AVX-VNNI (256-bit, VEX), for CPUs without AVX-512 (Alder Lake and later
// client cores). Same scheme as hpcache-iq512.cpp: 64 values are decoded once and every token applies them. A chunk is two
// 32-byte halves; the signs are +1/-1 bytes applied with vpsignb; both halves add into the same eight dword lanes, so the
// integer sum of a block equals the one of the AVX-512 rows and of ggml's AVX2 dot.
//
// Built for AVX2/FMA/F16C/AVX-VNNI; called only after the CPUID check in hpcache_iq256_dot().

#include "hpcache-iq256.h"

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

constexpr int PREFETCH_AHEAD = 2048;

// one 64-value chunk: grid magnitudes, +1/-1 sign bytes and int16 scales, per 32-value half
struct chunk {
    __m256i g[2];
    __m256i s[2];
    __m256i sc[2];
};

// bit k of a 32-bit mask -> byte k: -1 when set, +1 when not
inline __m256i signs32(uint32_t m) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                                          2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bits = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i v    = _mm256_shuffle_epi8(_mm256_set1_epi32((int) m), shuf);
    const __m256i neg  = _mm256_cmpeq_epi8(_mm256_and_si256(v, bits), bits);
    return _mm256_or_si256(neg, _mm256_set1_epi8(1));
}

inline void set_signs(chunk & c, uint64_t m) {
    c.s[0] = signs32((uint32_t) m);
    c.s[1] = signs32((uint32_t) (m >> 32));
}

// int16 lanes of a half's maddubs result: lanes 0-7 take the first scale, 8-15 the second
inline void set_scales(chunk & c, int s0, int s1, int s2, int s3) {
    c.sc[0] = _mm256_set_m128i(_mm_set1_epi16((short) s1), _mm_set1_epi16((short) s0));
    c.sc[1] = _mm256_set_m128i(_mm_set1_epi16((short) s3), _mm_set1_epi16((short) s2));
}

// four 7-bit sign indices of each of two words -> the 64-bit sign mask (ksigns_iq2xs adds the parity bit)
inline uint64_t signs_xxs(uint32_t lo4, uint32_t hi4) {
    uint64_t m = 0;
    for (int k = 0; k < 4; ++k) {
        m |= (uint64_t) ksigns_iq2xs[(lo4 >> (7 * k)) & 127] << (8 * k);
        m |= (uint64_t) ksigns_iq2xs[(hi4 >> (7 * k)) & 127] << (8 * (k + 4));
    }
    return m;
}

template <int TY> struct fmt;

template <> struct fmt<GGML_TYPE_IQ2_XXS> {   // d, qs[32] u16
    static constexpr int   bytes = 66;
    static constexpr float K     = 0.125f;
    static inline void decode(const uint8_t * b, int j, chunk & c) {
        const uint8_t * q = b + 2 + 16 * j;
        const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
        c.g[0] = _mm256_set_epi64x((long long) iq2xxs_grid[a0 >> 24], (long long) iq2xxs_grid[(a0 >> 16) & 255],
                                   (long long) iq2xxs_grid[(a0 >> 8) & 255], (long long) iq2xxs_grid[a0 & 255]);
        c.g[1] = _mm256_set_epi64x((long long) iq2xxs_grid[b0 >> 24], (long long) iq2xxs_grid[(b0 >> 16) & 255],
                                   (long long) iq2xxs_grid[(b0 >> 8) & 255], (long long) iq2xxs_grid[b0 & 255]);
        set_signs(c, signs_xxs(a1, b1));
        const int sa = 2 * (int) (a1 >> 28) + 1, sb = 2 * (int) (b1 >> 28) + 1;
        set_scales(c, sa, sa, sb, sb);
    }
};

template <> struct fmt<GGML_TYPE_IQ2_XS> {   // d, qs[32] u16 (9-bit grid index + 7-bit sign index), scales[8]
    static constexpr int   bytes = 74;
    static constexpr float K     = 0.125f;
    static inline void decode(const uint8_t * b, int j, chunk & c) {
        const uint8_t * q = b + 2 + 16 * j;
        uint16_t v[8];
        memcpy(v, q, 16);
        c.g[0] = _mm256_set_epi64x((long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                                   (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        c.g[1] = _mm256_set_epi64x((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                                   (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511]);
        uint64_t m = 0;
        for (int k = 0; k < 8; ++k) {
            m |= (uint64_t) ksigns_iq2xs[v[k] >> 9] << (8 * k);
        }
        set_signs(c, m);
        const uint8_t s0 = b[66 + 2 * j], s1 = b[66 + 2 * j + 1];
        set_scales(c, 2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct fmt<GGML_TYPE_IQ2_S> {   // d, qs[64] (32 grid bytes, 32 sign bytes), qh[8], scales[8]
    static constexpr int   bytes = 82;
    static constexpr float K     = 0.125f;
    static inline void decode(const uint8_t * b, int j, chunk & c) {
        const uint8_t * qs = b + 2 + 8 * j;
        const uint8_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
        c.g[0] = _mm256_set_epi64x((long long) iq2s_grid[qs[3] | ((h0 << 2) & 0x300)], (long long) iq2s_grid[qs[2] | ((h0 << 4) & 0x300)],
                                   (long long) iq2s_grid[qs[1] | ((h0 << 6) & 0x300)], (long long) iq2s_grid[qs[0] | ((h0 << 8) & 0x300)]);
        c.g[1] = _mm256_set_epi64x((long long) iq2s_grid[qs[7] | ((h1 << 2) & 0x300)], (long long) iq2s_grid[qs[6] | ((h1 << 4) & 0x300)],
                                   (long long) iq2s_grid[qs[5] | ((h1 << 6) & 0x300)], (long long) iq2s_grid[qs[4] | ((h1 << 8) & 0x300)]);
        set_signs(c, u64(b + 2 + 32 + 8 * j));
        const uint8_t s0 = b[74 + 2 * j], s1 = b[74 + 2 * j + 1];
        set_scales(c, 2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
    }
};

template <> struct fmt<GGML_TYPE_IQ3_XXS> {   // d, qs[64] grid bytes, 8 x u32 (4 x 7-bit sign index + 4-bit scale)
    static constexpr int   bytes = 98;
    static constexpr float K     = 0.25f;
    static inline void decode(const uint8_t * b, int j, chunk & c) {
        const uint8_t * q = b + 2 + 16 * j;
        c.g[0] = _mm256_set_epi32((int) iq3xxs_grid[q[7]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[4]],
                                  (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[0]]);
        c.g[1] = _mm256_set_epi32((int) iq3xxs_grid[q[15]], (int) iq3xxs_grid[q[14]], (int) iq3xxs_grid[q[13]], (int) iq3xxs_grid[q[12]],
                                  (int) iq3xxs_grid[q[11]], (int) iq3xxs_grid[q[10]], (int) iq3xxs_grid[q[9]],  (int) iq3xxs_grid[q[8]]);
        const uint32_t a = u32(b + 2 + 64 + 8 * j), s = u32(b + 2 + 64 + 8 * j + 4);
        set_signs(c, signs_xxs(a, s));
        const int sa = 2 * (int) (a >> 28) + 1, sb = 2 * (int) (s >> 28) + 1;
        set_scales(c, sa, sa, sb, sb);
    }
};

template <> struct fmt<GGML_TYPE_IQ3_S> {   // d, qs[64], qh[8], signs[32], scales[4]
    static constexpr int   bytes = 110;
    static constexpr float K     = 1.0f;
    static inline void decode(const uint8_t * b, int j, chunk & c) {
        const uint8_t * q = b + 2 + 16 * j;
        const uint32_t h0 = b[66 + 2 * j], h1 = b[66 + 2 * j + 1];
#define G3(k, h, kk) (int) iq3s_grid[q[k] | (((h >> kk) & 1) << 8)]
        c.g[0] = _mm256_set_epi32(G3(7, h0, 7),  G3(6, h0, 6),  G3(5, h0, 5),  G3(4, h0, 4),
                                  G3(3, h0, 3),  G3(2, h0, 2),  G3(1, h0, 1),  G3(0, h0, 0));
        c.g[1] = _mm256_set_epi32(G3(15, h1, 7), G3(14, h1, 6), G3(13, h1, 5), G3(12, h1, 4),
                                  G3(11, h1, 3), G3(10, h1, 2), G3(9, h1, 1),  G3(8, h1, 0));
#undef G3
        set_signs(c, u64(b + 74 + 8 * j));
        const uint8_t s = b[106 + j];
        const int sa = 2 * (s & 15) + 1, sb = 2 * (s >> 4) + 1;
        set_scales(c, sa, sa, sb, sb);
    }
};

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
    for (int i = 0; i < nblocks; ++i) {
        const uint8_t * blk = row + (size_t) i * fmt<TY>::bytes;
        _mm_prefetch((const char *) blk + PREFETCH_AHEAD, _MM_HINT_T0);
        _mm_prefetch((const char *) blk + PREFETCH_AHEAD + 64, _MM_HINT_T0);
        __m256i acci[NT];
        for (int t = 0; t < NT; ++t) {
            acci[t] = _mm256_setzero_si256();
        }
        for (int j = 0; j < 4; ++j) {
            chunk c;
            fmt<TY>::decode(blk, j, c);
            for (int t = 0; t < NT; ++t) {
                for (int h = 0; h < 2; ++h) {
                    const __m256i yv = _mm256_loadu_si256((const __m256i *) (y[t][i].qs + 64 * j + 32 * h));
                    acci[t] = _mm256_dpwssd_avx_epi32(acci[t], _mm256_maddubs_epi16(c.g[h], _mm256_sign_epi8(yv, c.s[h])), c.sc[h]);
                }
            }
        }
        const float dx = h2f(u16(blk));
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(acci[t]), accf[t]);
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
        unsigned r1[4], r7[4], r71[4];
#if defined(_MSC_VER)
        int t[4];
        __cpuid(t, 0);
        if (t[0] < 7) {
            return false;
        }
        __cpuidex(t, 1, 0);  for (int k = 0; k < 4; ++k) r1[k]  = (unsigned) t[k];
        __cpuidex(t, 7, 0);  for (int k = 0; k < 4; ++k) r7[k]  = (unsigned) t[k];
        __cpuidex(t, 7, 1);  for (int k = 0; k < 4; ++k) r71[k] = (unsigned) t[k];
#else
        unsigned a, b, c, d;
        __cpuid(0, a, b, c, d);
        if (a < 7) {
            return false;
        }
        __cpuid_count(1, 0, r1[0], r1[1], r1[2], r1[3]);
        __cpuid_count(7, 0, r7[0], r7[1], r7[2], r7[3]);
        __cpuid_count(7, 1, r71[0], r71[1], r71[2], r71[3]);
#endif
        const bool osxsave = (r1[2] & (1u << 27)) != 0;
        if (!osxsave || (_xgetbv(0) & 0x6) != 0x6) {   // XMM/YMM state enabled by the OS
            return false;
        }
        const bool fma     = (r1[2] & (1u << 12)) != 0;
        const bool f16c    = (r1[2] & (1u << 29)) != 0;
        const bool avx2    = (r7[1] & (1u << 5)) != 0;
        const bool avxvnni = (r71[0] & (1u << 4)) != 0;
        return fma && f16c && avx2 && avxvnni && getenv("HPCACHE_NO_IQ256") == nullptr;
    }();
    return ok;
}

} // namespace

hpcache_multi_dot_t hpcache_iq256_dot(ggml_type type) {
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

hpcache_multi_dot_t hpcache_iq256_dot(ggml_type) {
    return nullptr;
}

#endif
