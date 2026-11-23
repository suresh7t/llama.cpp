#pragma once

#include "ggml.h"

// Multi-token AVX-512 dot products for the i-quant expert rows (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S) against q8_K
// activations: a row's 64-value chunks are decoded once and applied to every token, where ggml-cpu's vec_dot decodes the
// row again for each token. Ported from Strata (MIT, engine/src/kernels/cpu/iq_avx512.cpp, iq512x_rows), see the .cpp.

// res[t] = row . act[t] for nt tokens; act[t] is a q8_K row of n values (n a multiple of 256)
typedef void (*hpcache_multi_dot_t)(int n, const void * row, const void * const * act, int nt, float * res);

// the multi-token dot of a type, nullptr when the type has none or the CPU lacks AVX-512 F/BW/VL/VNNI/VPOPCNTDQ
// (HPCACHE_NO_IQ512=1 turns them off)
hpcache_multi_dot_t hpcache_iq512_dot(ggml_type type);
