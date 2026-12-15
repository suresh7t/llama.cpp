#pragma once

#include "hpcache-iq512.h"

// The multi-token dots of hpcache-iq512.h for CPUs with AVX2 and AVX-VNNI but no AVX-512 (256-bit, VEX encoded).

// the multi-token dot of a type, nullptr when the type has none or the CPU lacks AVX2/FMA/F16C/AVX-VNNI
// (HPCACHE_NO_IQ256=1 turns them off)
hpcache_multi_dot_t hpcache_iq256_dot(ggml_type type);
