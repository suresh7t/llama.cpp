#include "hpcache-cpu.h"
#include "hpcache-iq256.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <cstdio>
#include <cstring>

#if !defined(_WIN32)
#include <dirent.h>
#include <sched.h>
#endif

static std::atomic<int64_t> g_ns_b{0}, g_ns_c{0}, g_ns_d{0}, g_runs{0};
// HPCACHE_PHASES: time summed over all threads: 0 wake delay, 1 gate/up, 2 wait, 3 quantize, 4 wait, 5 down, 6 wait, 7 reduce
static const bool g_tm = getenv("HPCACHE_PHASES") != nullptr;
// run_multi (windows): calls, distinct experts, pairs, bytes of expert weights, and thread 0's wall per phase and per call, ns
static std::atomic<int64_t> g_m_runs{0}, g_m_groups{0}, g_m_pairs{0}, g_m_bytes{0}, g_m_gu{0}, g_m_q{0}, g_m_dn{0}, g_m_red{0}, g_m_call{0}, g_m_pre{0};
// the time the threads spend waiting at the barriers after the gate/up and the down phase, summed over threads, ns
static std::atomic<int64_t> g_m_wait_gu{0}, g_m_wait_dn{0};
// per pool thread (HPCACHE_PHASES, windows): start lag after the publish, gate/up work, gate/up items, wait after gate/up, down work, wait after down; ns
static std::atomic<int64_t> g_thr[32][6];
// per window call, thread 0's view (HPCACHE_PHASES): gate/up phase and whole call, 5 us buckets up to 5 ms
static std::atomic<int32_t> g_hist_gu[1001], g_hist_call[1001], g_hist_pe[1001];
static void hist_add(std::atomic<int32_t> * h, int64_t ns) { h[std::min<int64_t>(ns / 5000, 1000)]++; }
static void hist_print(const char * name, std::atomic<int32_t> * h) {
    int64_t n = 0;
    double sum = 0;
    for (int i = 0; i <= 1000; ++i) { n += h[i].load(); sum += h[i].load() * (i * 5.0 + 2.5); }
    if (n == 0) { return; }
    const double qs[5] = { 0.10, 0.50, 0.90, 0.99, 0.999 };
    double v[5] = {};
    int64_t c = 0; int k = 0;
    for (int i = 0; i <= 1000 && k < 5; ++i) { c += h[i].load(); while (k < 5 && c >= qs[k] * n) { v[k++] = i * 5.0 + 2.5; } }
    const double med = v[1];
    double over = 0;   // the time above 1.5x the median, summed and spread over all calls
    for (int i = 0; i <= 1000; ++i) { const double x = i * 5.0 + 2.5; if (x > 1.5 * med) { over += h[i].load() * (x - med); } }
    fprintf(stderr, "hpcache cpu pool, windows, %s per call us: mean %.0f p10 %.0f p50 %.0f p90 %.0f p99 %.0f p99.9 %.0f; above 1.5x median: %.1f us a call\n",
            name, sum / n, v[0], v[1], v[2], v[3], v[4], over / n);
}
static std::atomic<int64_t> g_ph[8];
#ifndef HPCACHE_UNLIKELY
#if defined(__GNUC__) || defined(__clang__)
#define HPCACHE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define HPCACHE_UNLIKELY(x) (x)
#endif
#endif
// tokens per CPU expert (HPCACHE_PHASES or HPCACHE_STATS_EVERY): g_tok_hist[k] = experts computed for k tokens (8 = 8 or more),
// single-token calls (run) count as 1; g_tok_multi = the experts of those that went through the multi-token rows
static const bool g_cnt = g_tm || getenv("HPCACHE_STATS_EVERY") != nullptr;
static std::atomic<int64_t> g_tok_hist[9], g_tok_multi{0}, g_tok_calls[33];
static inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define HPCACHE_PAUSE() _mm_pause()
#else
#define HPCACHE_PAUSE() std::this_thread::yield()
#endif

struct hpcache_cpu_pool::task {
    const hpcache_expert_desc * d = nullptr;
    const int32_t * ids = nullptr;
    const float *   w   = nullptr;
    int             m   = 0;
    float *         y   = nullptr;

    const uint8_t * xq_gate = nullptr;
    const uint8_t * xq_up   = nullptr;
    float *         act     = nullptr;
    uint8_t *       actq    = nullptr;
    float *         part    = nullptr;

    // several tokens, see run_multi: ids and w are per group and per pair then
    int             n_groups = 0;
    int             n_tok    = 0;
    const int32_t * g_first  = nullptr;
    const int32_t * p_tok    = nullptr;

    int64_t t_start = 0;
    std::atomic<int> next_b{0};
    std::atomic<int> next_d{0};
};

// the processors reserved for the spinning threads, by pool thread index
static std::vector<int> g_compute_cpus;

#if defined(_WIN32)
// CPU set id of each logical processor of group 0 (the CPU sets API names processors by id, not by index)
static std::vector<ULONG> cpu_set_ids() {
    std::vector<ULONG> ids;
    ULONG len = 0;
    GetSystemCpuSetInformation(nullptr, 0, &len, GetCurrentProcess(), 0);
    if (len == 0) {
        return ids;
    }
    std::vector<uint8_t> buf(len);
    auto * info = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION *>(buf.data());
    if (!GetSystemCpuSetInformation(info, len, &len, GetCurrentProcess(), 0)) {
        return ids;
    }
    for (ULONG off = 0; off < len;) {
        const auto * e = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION *>(buf.data() + off);
        if (e->Type == CpuSetInformation && e->CpuSet.Group == 0) {
            const int lp = e->CpuSet.LogicalProcessorIndex;
            if (lp >= (int) ids.size()) {
                ids.resize(size_t(lp) + 1, 0);
            }
            ids[lp] = e->CpuSet.Id;
        }
        off += e->Size;
    }
    return ids;
}
#endif

bool hpcache_reserve_compute_cpus(const std::vector<int> & cpus, std::string & msg) {
#if defined(_WIN32)
    const std::vector<ULONG> ids = cpu_set_ids();
    std::vector<bool> reserved(ids.size(), false);
    for (const int c : cpus) {
        if (c < 0 || c >= (int) ids.size() || c >= 64 || ids[c] == 0) {
            msg = "processor " + std::to_string(c) + " is not available";
            return false;
        }
        reserved[c] = true;
    }
    std::vector<ULONG> rest;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != 0 && !reserved[i]) {
            rest.push_back(ids[i]);
        }
    }
    if (rest.empty()) {
        msg = "no processor left for the other threads";
        return false;
    }
    if (!SetProcessDefaultCpuSets(GetCurrentProcess(), rest.data(), (ULONG) rest.size())) {
        msg = "SetProcessDefaultCpuSets failed";
        return false;
    }
    g_compute_cpus = cpus;
    msg = "CPU threads on processors";
    for (const int c : cpus) {
        msg += " " + std::to_string(c);
    }
    msg += "; the other threads on the remaining " + std::to_string(rest.size());
    return true;
#else
    // Linux has no process default CPU set: move every thread that exists now to the rest, new threads inherit it
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        msg = "sched_getaffinity failed";
        return false;
    }
    cpu_set_t rest = allowed;
    for (const int c : cpus) {
        if (c < 0 || c >= CPU_SETSIZE || !CPU_ISSET(c, &allowed)) {
            msg = "processor " + std::to_string(c) + " is not available";
            return false;
        }
        CPU_CLR(c, &rest);
    }
    const int n_rest = CPU_COUNT(&rest);
    if (n_rest == 0) {
        msg = "no processor left for the other threads";
        return false;
    }
    if (sched_setaffinity(0, sizeof(rest), &rest) != 0) {
        msg = "sched_setaffinity failed";
        return false;
    }
    DIR * dir = opendir("/proc/self/task");
    if (dir != nullptr) {
        while (const dirent * e = readdir(dir)) {
            const pid_t tid = (pid_t) atoi(e->d_name);
            if (tid > 0) {
                sched_setaffinity(tid, sizeof(rest), &rest);   // a thread that exits meanwhile fails, that is fine
            }
        }
        closedir(dir);
    }
    g_compute_cpus = cpus;
    msg = "CPU threads on processors";
    for (const int c : cpus) {
        msg += " " + std::to_string(c);
    }
    msg += "; the other threads on the remaining " + std::to_string(n_rest);
    return true;
#endif
}

int hpcache_pin_compute_thread(int ith) {
#if defined(_WIN32)
    if (ith < 0 || ith >= (int) g_compute_cpus.size()) {
        return -1;
    }
    const int c = g_compute_cpus[ith];
    static const std::vector<ULONG> ids = cpu_set_ids();
    if (c < (int) ids.size() && ids[c] != 0) {
        SetThreadSelectedCpuSets(GetCurrentThread(), &ids[c], 1);   // overrides the process default, which excludes c
    }
    if (SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << c) == 0) {
        return -1;
    }
    return c;
#else
    if (ith < 0 || ith >= (int) g_compute_cpus.size()) {
        return -1;
    }
    const int c = g_compute_cpus[ith];
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(c, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) {
        return -1;
    }
    return c;
#endif
}

hpcache_cpu_pool::hpcache_cpu_pool(int n) : n_threads(std::max(1, n)) {
    for (int i = 1; i < n_threads; ++i) {
        threads.emplace_back([this, i] { worker(i); });
    }
}

hpcache_cpu_pool::~hpcache_cpu_pool() {
    if (g_runs.load() > 0 && getenv("HPCACHE_PHASES")) {
        fprintf(stderr, "hpcache cpu pool: %lld runs, gate/up %.1f us, quantize %.1f us, down %.1f us per run\n",
                (long long) g_runs.load(), g_ns_b.load() / 1e3 / g_runs.load(), g_ns_c.load() / 1e3 / g_runs.load(),
                g_ns_d.load() / 1e3 / g_runs.load());
        const double k = 1e-3 / double(g_runs.load()) / n_threads;
        fprintf(stderr, "hpcache cpu pool per thread and run, us: wake %.1f | gate/up work %.1f wait %.1f | quantize %.1f wait %.1f |"
                " down work %.1f wait %.1f | reduce %.1f\n", g_ph[0] * k, g_ph[1] * k, g_ph[2] * k, g_ph[3] * k, g_ph[4] * k,
                g_ph[5] * k, g_ph[6] * k, g_ph[7] * k);
    }
    if (g_m_runs.load() > 0 && g_tm) {
        const double n = double(g_m_runs.load());
        fprintf(stderr, "hpcache cpu pool, windows (run_multi): %lld calls, %.2f distinct experts and %.2f pairs per call; per call us: total %.0f (before publish %.0f), "
                "gate/up %.0f, quantize %.0f, down %.0f, reduce %.0f; thread-mean wait at the barriers: after gate/up %.0f, after down %.0f us; %.2f GB/s over the row phases, %.1f us per expert\n",
                (long long) g_m_runs.load(), g_m_groups.load() / n, g_m_pairs.load() / n, g_m_call.load() / 1e3 / n, g_m_pre.load() / 1e3 / n,
                g_m_gu.load() / 1e3 / n, g_m_q.load() / 1e3 / n, g_m_dn.load() / 1e3 / n, g_m_red.load() / 1e3 / n,
                g_m_wait_gu.load() / 1e3 / n / n_threads, g_m_wait_dn.load() / 1e3 / n / n_threads,
                double(g_m_bytes.load()) / double(g_m_gu.load() + g_m_dn.load()), double(g_m_gu.load() + g_m_dn.load()) / 1e3 / double(g_m_groups.load()));
        hist_print("gate/up phase", g_hist_gu);
        hist_print("pool call", g_hist_call);
        hist_print("pool call per expert", g_hist_pe);
        for (int i = 0; i < std::min(n_threads, 32); ++i) {
            fprintf(stderr, "hpcache cpu pool, windows, thread %d per call: start lag %.1f us, gate/up work %.1f us (%.1f items), wait %.1f | down work %.1f wait %.1f us\n",
                    i, g_thr[i][0] / 1e3 / n, g_thr[i][1] / 1e3 / n, g_thr[i][2] / n, g_thr[i][3] / 1e3 / n, g_thr[i][4] / 1e3 / n, g_thr[i][5] / 1e3 / n);
        }
    }
    if (HPCACHE_UNLIKELY(g_cnt)) {
        int64_t n = 0, pairs = 0;
        for (int k = 1; k <= 8; ++k) {
            n += g_tok_hist[k].load();
            pairs += int64_t(k) * g_tok_hist[k].load();
        }
        if (n > 0) {
            fprintf(stderr, "hpcache cpu pool, tokens per CPU expert: %lld experts, %.3f tokens each; 1: %.1f%% 2: %.1f%% 3: %.1f%% 4: %.1f%% "
                    "5-7: %.1f%% 8+: %.1f%%; multi-token rows %lld experts (%s)\n", (long long) n, double(pairs) / double(n),
                    100.0 * g_tok_hist[1].load() / n, 100.0 * g_tok_hist[2].load() / n, 100.0 * g_tok_hist[3].load() / n,
                    100.0 * g_tok_hist[4].load() / n,
                    100.0 * (g_tok_hist[5].load() + g_tok_hist[6].load() + g_tok_hist[7].load()) / n, 100.0 * g_tok_hist[8].load() / n,
                    (long long) g_tok_multi.load(), hpcache_iq512_dot(GGML_TYPE_IQ3_XXS) != nullptr ? "AVX-512 on" :
                    hpcache_iq256_dot(GGML_TYPE_IQ3_XXS) != nullptr ? "AVX-VNNI on" : "off");
            fprintf(stderr, "hpcache cpu pool, calls by tokens:");
            for (int k = 1; k <= 32; ++k) {
                if (g_tok_calls[k].load() > 0) {
                    fprintf(stderr, " %d: %lld", k, (long long) g_tok_calls[k].load());
                }
            }
            fprintf(stderr, "\n");
        }
    }
    quit.store(true);
    wake.notify();
    for (auto & t : threads) {
        t.join();
    }
}

#if (defined(__x86_64__) || defined(_M_X64))
#if defined(__GNUC__)
#define HPCACHE_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define HPCACHE_AVX2
#endif

#if defined(__GNUC__)
#define HPCACHE_VNNI __attribute__((target("avx2,fma,f16c,avx512vnni,avx512vl,avx512f")))
#else
#define HPCACHE_VNNI
#endif

#if defined(__GNUC__)
#define HPCACHE_AVXVNNI __attribute__((target("avx2,fma,f16c,avxvnni")))
#else
#define HPCACHE_AVXVNNI
#endif

// AVX-VNNI (VEX, 256-bit): Alder Lake and later client cores, which have no AVX-512
static bool cpu_has_avxvnni() {
#if defined(__GNUC__)
    return __builtin_cpu_supports("avxvnni");
#else
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    if ((info[2] & (1 << 27)) == 0 || (_xgetbv(0) & 0x6) != 0x6) {   // OSXSAVE, XMM/YMM state
        return false;
    }
    __cpuidex(info, 7, 1);
    return (info[0] & (1 << 4)) != 0;
#endif
}

// AVX512 VNNI with 256-bit vectors, the state of ZMM registers must be enabled by the OS too
static bool cpu_has_vnni() {
#if defined(__GNUC__)
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vl");
#else
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    if ((info[2] & (1 << 27)) == 0 || (_xgetbv(0) & 0xE6) != 0xE6) {   // OSXSAVE, XMM/YMM/opmask/ZMM state
        return false;
    }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 31)) != 0 && (info[1] & (1 << 16)) != 0 && (info[2] & (1 << 11)) != 0;
#endif
}

static bool cpu_has_avx2() {
#if defined(__GNUC__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    const bool fma = (info[2] & (1 << 12)) != 0, f16c = (info[2] & (1 << 29)) != 0;
    __cpuidex(info, 7, 0);
    return fma && f16c && (info[1] & (1 << 5)) != 0;
#endif
}

// q2_0 (64 weights, values 0..3 meaning -1..2, four per byte) times q8_0, the CPU backend has only a scalar loop
HPCACHE_AVX2 static void dot_q2_0_q8_0_avx2(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    struct blk2 { uint16_t d; uint8_t qs[16]; };
    struct blk8 { uint16_t d; int8_t  qs[32]; };
    const blk2 * x = static_cast<const blk2 *>(vx);
    const blk8 * y = static_cast<const blk8 *>(vy);
    const int nb = n / 64;

    const __m256i idx  = _mm256_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3, 0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    const __m256i m0   = _mm256_setr_epi8(3,0,0,0,3,0,0,0,3,0,0,0,3,0,0,0, 3,0,0,0,3,0,0,0,3,0,0,0,3,0,0,0);
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    // byte n of an expanded half is at position n%4 of its group, so the four masks select
    // the fields 0..3 of the replicated byte
    const __m256i f0 = m0;
    const __m256i f1 = _mm256_setr_epi8(0,3,0,0,0,3,0,0,0,3,0,0,0,3,0,0, 0,3,0,0,0,3,0,0,0,3,0,0,0,3,0,0);
    const __m256i f2 = _mm256_setr_epi8(0,0,3,0,0,0,3,0,0,0,3,0,0,0,3,0, 0,0,3,0,0,0,3,0,0,0,3,0,0,0,3,0);
    const __m256i f3 = _mm256_setr_epi8(0,0,0,3,0,0,0,3,0,0,0,3,0,0,0,3, 0,0,0,3,0,0,0,3,0,0,0,3,0,0,0,3);

    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m128i bits = _mm_loadu_si128((const __m128i *) x[i].qs);
        const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x[i].d)));

        for (int k = 0; k < 2; ++k) {
            const __m128i src = k == 0 ? bits : _mm_srli_si128(bits, 8);
            const __m256i rep = _mm256_shuffle_epi8(_mm256_set_m128i(_mm_srli_si128(src, 4), src), idx);
            const __m256i q = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(rep, f0), _mm256_and_si256(_mm256_srli_epi16(rep, 2), f1)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rep, 4), f2), _mm256_and_si256(_mm256_srli_epi16(rep, 6), f3)));

            const __m256i yq = _mm256_loadu_si256((const __m256i *) y[2 * i + k].qs);
            const __m256i p  = _mm256_maddubs_epi16(q, yq);
            const __m256i ps = _mm256_maddubs_epi16(ones8, yq);
            const __m256i sum = _mm256_madd_epi16(_mm256_sub_epi16(p, ps), ones16);

            const float d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y[2 * i + k].d)));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d0 * d1), _mm256_cvtepi32_ps(sum), acc);
        }
    }

    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    *s = _mm_cvtss_f32(r);
}

// q2_0 (64 weights, values 0..3 meaning -1..2, four per byte) times q8_0, the CPU backend has only a scalar loop
HPCACHE_VNNI static void dot_q2_0_q8_0_vnni(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    struct blk2 { uint16_t d; uint8_t qs[16]; };
    struct blk8 { uint16_t d; int8_t  qs[32]; };
    const blk2 * x = static_cast<const blk2 *>(vx);
    const blk8 * y = static_cast<const blk8 *>(vy);
    const int nb = n / 64;

    const __m256i idx  = _mm256_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3, 0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    const __m256i m0   = _mm256_setr_epi8(3,0,0,0,3,0,0,0,3,0,0,0,3,0,0,0, 3,0,0,0,3,0,0,0,3,0,0,0,3,0,0,0);
    const __m256i ones8  = _mm256_set1_epi8(1);

    // byte n of an expanded half is at position n%4 of its group, so the four masks select
    // the fields 0..3 of the replicated byte
    const __m256i f0 = m0;
    const __m256i f1 = _mm256_setr_epi8(0,3,0,0,0,3,0,0,0,3,0,0,0,3,0,0, 0,3,0,0,0,3,0,0,0,3,0,0,0,3,0,0);
    const __m256i f2 = _mm256_setr_epi8(0,0,3,0,0,0,3,0,0,0,3,0,0,0,3,0, 0,0,3,0,0,0,3,0,0,0,3,0,0,0,3,0);
    const __m256i f3 = _mm256_setr_epi8(0,0,0,3,0,0,0,3,0,0,0,3,0,0,0,3, 0,0,0,3,0,0,0,3,0,0,0,3,0,0,0,3);

    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m128i bits = _mm_loadu_si128((const __m128i *) x[i].qs);
        const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x[i].d)));

        for (int k = 0; k < 2; ++k) {
            const __m128i src = k == 0 ? bits : _mm_srli_si128(bits, 8);
            const __m256i rep = _mm256_shuffle_epi8(_mm256_set_m128i(_mm_srli_si128(src, 4), src), idx);
            const __m256i q = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(rep, f0), _mm256_and_si256(_mm256_srli_epi16(rep, 2), f1)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rep, 4), f2), _mm256_and_si256(_mm256_srli_epi16(rep, 6), f3)));

            const __m256i yq = _mm256_loadu_si256((const __m256i *) y[2 * i + k].qs);
            const __m256i zero = _mm256_setzero_si256();
            const __m256i sum = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q, yq), _mm256_dpbusd_epi32(zero, ones8, yq));

            const float d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y[2 * i + k].d)));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d0 * d1), _mm256_cvtepi32_ps(sum), acc);
        }
    }

    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    *s = _mm_cvtss_f32(r);
}

// the same with the VEX encoded vpdpbusd of AVX-VNNI, for CPUs without AVX-512
HPCACHE_AVXVNNI static void dot_q2_0_q8_0_avxvnni(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    struct blk2 { uint16_t d; uint8_t qs[16]; };
    struct blk8 { uint16_t d; int8_t  qs[32]; };
    const blk2 * x = static_cast<const blk2 *>(vx);
    const blk8 * y = static_cast<const blk8 *>(vy);
    const int nb = n / 64;

    const __m256i idx  = _mm256_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3, 0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    const __m256i m0   = _mm256_setr_epi8(3,0,0,0,3,0,0,0,3,0,0,0,3,0,0,0, 3,0,0,0,3,0,0,0,3,0,0,0,3,0,0,0);
    const __m256i ones8  = _mm256_set1_epi8(1);

    // byte n of an expanded half is at position n%4 of its group, so the four masks select
    // the fields 0..3 of the replicated byte
    const __m256i f0 = m0;
    const __m256i f1 = _mm256_setr_epi8(0,3,0,0,0,3,0,0,0,3,0,0,0,3,0,0, 0,3,0,0,0,3,0,0,0,3,0,0,0,3,0,0);
    const __m256i f2 = _mm256_setr_epi8(0,0,3,0,0,0,3,0,0,0,3,0,0,0,3,0, 0,0,3,0,0,0,3,0,0,0,3,0,0,0,3,0);
    const __m256i f3 = _mm256_setr_epi8(0,0,0,3,0,0,0,3,0,0,0,3,0,0,0,3, 0,0,0,3,0,0,0,3,0,0,0,3,0,0,0,3);

    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const __m128i bits = _mm_loadu_si128((const __m128i *) x[i].qs);
        const float d0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x[i].d)));

        for (int k = 0; k < 2; ++k) {
            const __m128i src = k == 0 ? bits : _mm_srli_si128(bits, 8);
            const __m256i rep = _mm256_shuffle_epi8(_mm256_set_m128i(_mm_srli_si128(src, 4), src), idx);
            const __m256i q = _mm256_or_si256(
                    _mm256_or_si256(_mm256_and_si256(rep, f0), _mm256_and_si256(_mm256_srli_epi16(rep, 2), f1)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(rep, 4), f2), _mm256_and_si256(_mm256_srli_epi16(rep, 6), f3)));

            const __m256i yq = _mm256_loadu_si256((const __m256i *) y[2 * i + k].qs);
            const __m256i zero = _mm256_setzero_si256();
            const __m256i sum = _mm256_sub_epi32(_mm256_dpbusd_avx_epi32(zero, q, yq), _mm256_dpbusd_avx_epi32(zero, ones8, yq));

            const float d1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(y[2 * i + k].d)));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d0 * d1), _mm256_cvtepi32_ps(sum), acc);
        }
    }

    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_shuffle_ps(r, r, 1));
    *s = _mm_cvtss_f32(r);
}


#if defined(__GNUC__)
#define HPCACHE_VBMI __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")))
#else
#define HPCACHE_VBMI
#endif

static bool cpu_has_vbmi_vnni() {
#if defined(__GNUC__)
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi") &&
            __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") && cpu_has_avx2();
#else
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    if ((info[2] & (1 << 27)) == 0 || (_xgetbv(0) & 0xE6) != 0xE6) {
        return false;
    }
    __cpuidex(info, 7, 0);
    const int need_b = (1 << 16) | (1 << 30) | (1 << 31);   // F, BW, VL
    return (info[1] & need_b) == need_b && (info[2] & (1 << 11)) != 0 && (info[2] & (1 << 1)) != 0 && cpu_has_avx2();   // VNNI, VBMI
#endif
}

// q8_0 activation row followed, per 64 weights, by 16 floats (the scale of each 32-block repeated 8 times) and
// 16 int32 (the sum of every group of 4 activations, one per dpbusd lane): computed once per activation, they
// spare the q2_0 dot its scale conversions and the -1 offset sum, which it would otherwise redo for every row
static ggml_from_float_t g_q8_0_from_float = nullptr;

static void quantize_q8_0_with_sums(const float * x, void * y, int64_t k) {
    g_q8_0_from_float(x, y, k);
    const int nb64 = (int) (k / 64);
    uint8_t * base = static_cast<uint8_t *>(y);
    uint8_t * tail = base + size_t(k / 32) * 34;
    for (int i = 0; i < nb64; ++i) {
        float   scale[16];
        int32_t sum[16];
        for (int h = 0; h < 2; ++h) {
            const uint8_t * blk = base + size_t(2 * i + h) * 34;
            uint16_t d16;
            memcpy(&d16, blk, 2);
            const int8_t * q = reinterpret_cast<const int8_t *>(blk + 2);
            for (int j = 0; j < 8; ++j) {
                scale[8 * h + j] = ggml_fp16_to_fp32(d16);
                sum[8 * h + j]   = q[4 * j] + q[4 * j + 1] + q[4 * j + 2] + q[4 * j + 3];   // what dpbusd(ones, q) gives
            }
        }
        memcpy(tail + size_t(i) * 128, scale, 64);
        memcpy(tail + size_t(i) * 128 + 64, sum, 64);
    }
}

// q2_0 x q8_0 with the VNNI/VBMI instructions on 256-bit vectors. A 512-bit version measured 8-9% slower on the
// i7-11700F (down 129 vs 119 us, gate/up 414 vs 394 us per layer and thread), so it was dropped; the cause was not
// measured (this core has one 512-bit unit, and the kernel is bound by memory bandwidth).
// The activation row comes from quantize_q8_0_with_sums.
HPCACHE_VBMI static void dot_q2_0_q8_0_ymm(int n, float * s, size_t, const void * vx, size_t, const void * vy, size_t, int) {
    struct blk2 { uint16_t d; uint8_t qs[16]; };
    const blk2 *    x    = static_cast<const blk2 *>(vx);
    const uint8_t * y    = static_cast<const uint8_t *>(vy);
    const uint8_t * tail = y + size_t(n / 32) * 34;
    const int nb = n / 64;

    const __m256i ctrl = _mm256_set1_epi64x((long long) 0x0E0C0A0806040200ULL);
    const __m256i c3   = _mm256_set1_epi8(3);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t * ya = y + size_t(2 * i) * 34 + 2;
        const uint8_t * yb = ya + 34;
        const uint8_t * t  = tail + size_t(i) * 128;

        const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(x[i].qs));
        const __m256i w0 = _mm256_and_si256(_mm256_multishift_epi64_epi8(ctrl, _mm256_cvtepu16_epi64(bits)), c3);
        const __m256i w1 = _mm256_and_si256(_mm256_multishift_epi64_epi8(ctrl, _mm256_cvtepu16_epi64(_mm_srli_si128(bits, 8))), c3);
        __m256i d0v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ya)));
        __m256i d1v = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(yb)));
        d0v = _mm256_sub_epi32(d0v, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(t + 64)));
        d1v = _mm256_sub_epi32(d1v, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(t + 96)));

        uint16_t h;
        memcpy(&h, &x[i].d, 2);
        const __m256 dd = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))));
        acc = _mm256_fmadd_ps(_mm256_mul_ps(dd, _mm256_loadu_ps(reinterpret_cast<const float *>(t))), _mm256_cvtepi32_ps(d0v), acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(dd, _mm256_loadu_ps(reinterpret_cast<const float *>(t + 32))), _mm256_cvtepi32_ps(d1v), acc);
    }
    const __m128 r0 = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    const __m128 r1 = _mm_add_ps(r0, _mm_movehl_ps(r0, r0));
    *s = _mm_cvtss_f32(_mm_add_ss(r1, _mm_shuffle_ps(r1, r1, 1)));
}
#endif

bool hpcache_cpu_pool::describe(hpcache_expert_desc & d, ggml_type gate, ggml_type up, ggml_type down,
        hpcache_get_traits_fn get_traits) {
    if (get_traits == nullptr) {
        return false;
    }
    struct entry {
        ggml_type type;
        ggml_vec_dot_t * dot;
        ggml_from_float_t * quant;
        size_t * xq_bytes;
        int64_t n;
    };
    const entry entries[3] = {
        { gate, &d.gate_dot, &d.gate_quant, &d.gate_xq_bytes, d.n_embd },
        { up,   &d.up_dot,   &d.up_quant,   &d.up_xq_bytes,   d.n_embd },
        { down, &d.down_dot, &d.down_quant, &d.down_xq_bytes, d.n_ff   },
    };
    for (const entry & e : entries) {
        const ggml_type_traits_cpu * t = get_traits(e.type);
        if (t == nullptr || t->vec_dot == nullptr || t->nrows != 1) {
            return false;
        }
        const ggml_type_traits_cpu * q = get_traits(t->vec_dot_type);
        if (q == nullptr || q->from_float == nullptr || e.n % ggml_blck_size(t->vec_dot_type) != 0) {
            return false;
        }
        *e.dot   = t->vec_dot;
        *e.quant = q->from_float;
        *e.xq_bytes = ggml_row_size(t->vec_dot_type, e.n);
#if defined(__x86_64__) || defined(_M_X64)
        if (e.type == GGML_TYPE_Q2_0 && cpu_has_avx2()) {
            const bool vnni = !getenv("HPCACHE_NO_VNNI");
            *e.dot = vnni && cpu_has_vnni() ? dot_q2_0_q8_0_vnni : vnni && cpu_has_avxvnni() ? dot_q2_0_q8_0_avxvnni : dot_q2_0_q8_0_avx2;
            if (e.n % 64 == 0 && t->vec_dot_type == GGML_TYPE_Q8_0 && cpu_has_vbmi_vnni() && !getenv("HPCACHE_NO_VBMI")) {
                g_q8_0_from_float = q->from_float;
                *e.dot   = dot_q2_0_q8_0_ymm;
                *e.quant = quantize_q8_0_with_sums;
                *e.xq_bytes += size_t(e.n / 64) * 128;
            }
        }
#endif
    }
    // the multi-token rows take the q8_K activations that ggml's dot of these types takes
    if (get_traits(gate)->vec_dot_type == GGML_TYPE_Q8_K && get_traits(up)->vec_dot_type == GGML_TYPE_Q8_K) {
        const auto multi = [](ggml_type t) {
            const hpcache_multi_dot_t f = hpcache_iq512_dot(t);
            return f != nullptr ? f : hpcache_iq256_dot(t);
        };
        d.gate_multi = multi(gate);
        d.up_multi   = multi(up);
        if (d.gate_multi == nullptr || d.up_multi == nullptr) {
            d.gate_multi = d.up_multi = nullptr;
        }
        // one token, single thread, from DRAM, against ggml's AVX2 dot:
        // - AVX-512 (i7-11700F): faster for the IQ2 types (0.17-0.18 against 0.19-0.21 us a row), level for IQ3_S, slower
        //   for IQ3_XXS (0.26 against 0.22), so only when gate and up are both IQ2
        // - AVX-VNNI (i7-14700): faster for IQ3_S (0.31 against 0.37), slower for IQ3_XXS and the IQ2 types (0.84-0.89x),
        //   so only when gate and up are both IQ3_S
        const bool avx512 = hpcache_iq512_dot(gate) != nullptr;
        const auto one = [avx512](ggml_type t) {
            return avx512 ? (t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S) : t == GGML_TYPE_IQ3_S;
        };
        d.multi_one = d.gate_multi != nullptr && one(gate) && one(up) && getenv("HPCACHE_NO_IQ512_ONE") == nullptr;
    }
    return true;
}

void hpcache_cpu_pool::set_active(bool a) {
    {
        active.store(a, std::memory_order_release);
    }
    wake.notify();
}

void hpcache_cpu_pool::worker(int ith) {
    hpcache_pin_compute_thread(ith);
    uint32_t seen = 0;
    uint32_t spins = 0;

    while (!quit.load(std::memory_order_relaxed)) {
        const uint32_t gen = job_gen.load(std::memory_order_acquire);
        if (gen != seen) {
            seen = gen;
            task * t = current.load(std::memory_order_acquire);
            execute(*t, ith);
            done.fetch_add(1, std::memory_order_acq_rel);
            spins = 0;
            continue;
        }

        HPCACHE_PAUSE();
        if ((++spins & 0xfffffu) == 0 && !active.load(std::memory_order_acquire)) {
            wake.wait_until([&] { return active.load(std::memory_order_acquire) || quit.load(); });
        }
    }
}

void hpcache_cpu_pool::barrier() {
    const uint32_t gen = bar_gen.load(std::memory_order_acquire);
    if (bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == n_threads) {
        bar_count.store(0, std::memory_order_relaxed);
        bar_gen.fetch_add(1, std::memory_order_release);
    } else {
        while (bar_gen.load(std::memory_order_acquire) == gen) {
            HPCACHE_PAUSE();
        }
    }
}

static inline float silu(float v) {
    return v / (1.0f + expf(-v));
}

#if defined(__x86_64__) || defined(_M_X64)
#define HPCACHE_PREFETCH(p) _mm_prefetch((const char *) (p), _MM_HINT_T0)
#else
#define HPCACHE_PREFETCH(p) ((void) (p))
#endif

static inline void prefetch_row(const char * p, size_t bytes) {
    for (size_t o = 0; o < bytes; o += 64) {
        HPCACHE_PREFETCH(p + o);
    }
}

// rows of one expert are streamed in blocks, so that the hardware sees long sequential runs and
// the next rows are already on their way when a dot product starts
constexpr int RB_GATE = 16;
constexpr int RB_DOWN = 64;

void hpcache_cpu_pool::execute(task & t, int ith) {
    if (t.n_groups > 0) {
        execute_multi(t, ith);
        return;
    }
    const hpcache_expert_desc & d = *t.d;
    const int m = t.m;
    const int64_t n_ff  = d.n_ff;
    const int64_t n_out = d.n_embd;
    const int64_t t0 = ith == 0 ? now_ns() : 0;
    int64_t c0 = 0;
    if (g_tm) {
        c0 = now_ns();
        g_ph[0] += c0 - t.t_start;
    }

    // gate and up rows of every routed expert, with the activation applied
    const int blocks_b = (int) ((n_ff + RB_GATE - 1) / RB_GATE);
    const int items_b  = m * blocks_b;
    for (;;) {
        const int item = t.next_b.fetch_add(1, std::memory_order_relaxed);
        if (item >= items_b) {
            break;
        }
        const int     i    = item / blocks_b;
        const int64_t row0 = int64_t(item % blocks_b) * RB_GATE;
        const int64_t row1 = std::min<int64_t>(row0 + RB_GATE, n_ff);
        const size_t  e    = (size_t) t.ids[i];
        const char * gp = d.gate + e * d.gate_exp + size_t(row0) * d.gate_row;
        const char * up = d.up   + e * d.up_exp   + size_t(row0) * d.up_row;
        for (int64_t row = row0; row < row1; ++row, gp += d.gate_row, up += d.up_row) {
            prefetch_row(gp + 2 * d.gate_row, d.gate_row);
            prefetch_row(up + 2 * d.up_row, d.up_row);
            float g = 0.0f, u = 0.0f;
            if (d.multi_one) {
                const void * ag = t.xq_gate;
                const void * au = t.xq_up;
                d.gate_multi((int) d.n_embd, gp, &ag, 1, &g);
                d.up_multi((int) d.n_embd, up, &au, 1, &u);
            } else {
                d.gate_dot((int) d.n_embd, &g, 0, gp, 0, t.xq_gate, 0, 1);
                d.up_dot((int) d.n_embd, &u, 0, up, 0, t.xq_up, 0, 1);
            }
            float a;
            if (d.clamp > 1e-6f) {
                a = std::min(silu(g), d.clamp) * std::max(-d.clamp, std::min(u, d.clamp));
            } else {
                a = silu(g) * u;
            }
            t.act[int64_t(i) * n_ff + row] = a;
        }
    }
    const int64_t t1 = ith == 0 ? now_ns() : 0;
    int64_t c1 = 0, c2 = 0;
    if (g_tm) {
        c1 = now_ns();
        g_ph[1] += c1 - c0;
    }
    barrier();
    const int64_t t1b = ith == 0 ? now_ns() : 0;
    if (g_tm) {
        c2 = now_ns();
        g_ph[2] += c2 - c1;
    }

    // the activations in the vec_dot type of the down tensor
    for (int i = ith; i < m; i += n_threads) {
        d.down_quant(t.act + int64_t(i) * n_ff, t.actq + size_t(i) * d.down_xq_bytes, n_ff);
    }
    int64_t c3 = 0, c4 = 0;
    if (g_tm) {
        c3 = now_ns();
        g_ph[3] += c3 - c2;
    }
    barrier();
    const int64_t t2 = ith == 0 ? now_ns() : 0;
    if (g_tm) {
        c4 = now_ns();
        g_ph[4] += c4 - c3;
    }

    // down rows per expert, weighted by the router
    const int blocks_d = (int) ((n_out + RB_DOWN - 1) / RB_DOWN);
    const int items_d  = m * blocks_d;
    for (;;) {
        const int item = t.next_d.fetch_add(1, std::memory_order_relaxed);
        if (item >= items_d) {
            break;
        }
        const int     i    = item / blocks_d;
        const int64_t row0 = int64_t(item % blocks_d) * RB_DOWN;
        const int64_t row1 = std::min<int64_t>(row0 + RB_DOWN, n_out);
        const size_t  e    = (size_t) t.ids[i];
        const char *  dp   = d.down + e * d.down_exp + size_t(row0) * d.down_row;
        const uint8_t * aq = t.actq + size_t(i) * d.down_xq_bytes;
        const float   wi   = t.w[i];
        float * part = t.part + int64_t(i) * n_out;
        for (int64_t row = row0; row < row1; ++row, dp += d.down_row) {
            prefetch_row(dp + 4 * d.down_row, d.down_row);
            float v = 0.0f;
            d.down_dot((int) n_ff, &v, 0, dp, 0, aq, 0, 1);
            part[row] = wi * v;
        }
    }
    int64_t c5 = 0, c6 = 0;
    if (g_tm) {
        c5 = now_ns();
        g_ph[5] += c5 - c4;
    }
    barrier();
    if (g_tm) {
        c6 = now_ns();
        g_ph[6] += c6 - c5;
    }

    // sum over the experts
    for (int64_t r = ith * 64; r < n_out; r += int64_t(n_threads) * 64) {
        const int64_t r1 = std::min<int64_t>(r + 64, n_out);
        for (int64_t row = r; row < r1; ++row) {
            float acc = 0.0f;
            for (int i = 0; i < m; ++i) {
                acc += t.part[int64_t(i) * n_out + row];
            }
            t.y[row] = acc;
        }
    }
    if (g_tm) {
        g_ph[7] += now_ns() - c6;
    }

    if (ith == 0) {
        const int64_t t3 = now_ns();
        g_ns_b += t1b - t0;
        g_ns_c += t2 - t1b;
        g_ns_d += t3 - t2;
        g_runs++;
    }
    (void) t1;
}

// The same three phases as execute(), over the groups of run_multi: a row of an expert is dotted with the activation of
// every token of the group while it is in the cache, so the expert is read from memory once.
void hpcache_cpu_pool::execute_multi(task & t, int ith) {
    const hpcache_expert_desc & d = *t.d;
    const int64_t n_ff  = d.n_ff;
    const int64_t n_out = d.n_embd;
    const int64_t m0 = g_tm ? now_ns() : 0;

    const int blocks_b = (int) ((n_ff + RB_GATE - 1) / RB_GATE);
    const int items_b  = t.n_groups * blocks_b;
    int64_t my_items = 0;
    for (;;) {
        const int item = t.next_b.fetch_add(1, std::memory_order_relaxed);
        if (item >= items_b) {
            break;
        }
        ++my_items;
        const int     g    = item / blocks_b;
        const int64_t row0 = int64_t(item % blocks_b) * RB_GATE;
        const int64_t row1 = std::min<int64_t>(row0 + RB_GATE, n_ff);
        const size_t  e    = (size_t) t.ids[g];
        const int     p0   = t.g_first[g];
        const int     p1   = t.g_first[g + 1];
        const char * gp = d.gate + e * d.gate_exp + size_t(row0) * d.gate_row;
        const char * up = d.up   + e * d.up_exp   + size_t(row0) * d.up_row;
        // an expert of several tokens: its rows are decoded once for all of them (hpcache-iq512.h)
        const int np = p1 - p0;
        if (d.gate_multi != nullptr && (np >= 2 || d.multi_one)) {
            const void * ag[32];
            const void * au[32];
            for (int p = p0; p < p1; ++p) {
                ag[p - p0] = t.xq_gate + size_t(t.p_tok[p]) * d.gate_xq_bytes;
                au[p - p0] = t.xq_up   + size_t(t.p_tok[p]) * d.up_xq_bytes;
            }
            for (int64_t row = row0; row < row1; ++row, gp += d.gate_row, up += d.up_row) {
                float gv[32], uv[32];
                d.gate_multi((int) d.n_embd, gp, ag, np, gv);
                d.up_multi((int) d.n_embd, up, au, np, uv);
                for (int p = p0; p < p1; ++p) {
                    const float g = gv[p - p0], u = uv[p - p0];
                    float a;
                    if (d.clamp > 1e-6f) {
                        a = std::min(silu(g), d.clamp) * std::max(-d.clamp, std::min(u, d.clamp));
                    } else {
                        a = silu(g) * u;
                    }
                    t.act[int64_t(p) * n_ff + row] = a;
                }
            }
            continue;
        }
        for (int64_t row = row0; row < row1; ++row, gp += d.gate_row, up += d.up_row) {
            prefetch_row(gp + 2 * d.gate_row, d.gate_row);
            prefetch_row(up + 2 * d.up_row, d.up_row);
            for (int p = p0; p < p1; ++p) {
                const int tk = t.p_tok[p];
                float gv = 0.0f, uv = 0.0f;
                d.gate_dot((int) d.n_embd, &gv, 0, gp, 0, t.xq_gate + size_t(tk) * d.gate_xq_bytes, 0, 1);
                d.up_dot((int) d.n_embd, &uv, 0, up, 0, t.xq_up + size_t(tk) * d.up_xq_bytes, 0, 1);
                float a;
                if (d.clamp > 1e-6f) {
                    a = std::min(silu(gv), d.clamp) * std::max(-d.clamp, std::min(uv, d.clamp));
                } else {
                    a = silu(gv) * uv;
                }
                t.act[int64_t(p) * n_ff + row] = a;
            }
        }
    }
    const int64_t m1 = g_tm ? now_ns() : 0;
    barrier();
    const int64_t m2 = g_tm ? now_ns() : 0;

    for (int p = ith; p < t.m; p += n_threads) {
        d.down_quant(t.act + int64_t(p) * n_ff, t.actq + size_t(p) * d.down_xq_bytes, n_ff);
    }
    barrier();
    const int64_t m3 = g_tm ? now_ns() : 0;

    const int blocks_d = (int) ((n_out + RB_DOWN - 1) / RB_DOWN);
    const int items_d  = t.n_groups * blocks_d;
    for (;;) {
        const int item = t.next_d.fetch_add(1, std::memory_order_relaxed);
        if (item >= items_d) {
            break;
        }
        const int     g    = item / blocks_d;
        const int64_t row0 = int64_t(item % blocks_d) * RB_DOWN;
        const int64_t row1 = std::min<int64_t>(row0 + RB_DOWN, n_out);
        const size_t  e    = (size_t) t.ids[g];
        const int     p0   = t.g_first[g];
        const int     p1   = t.g_first[g + 1];
        const char *  dp   = d.down + e * d.down_exp + size_t(row0) * d.down_row;
        for (int64_t row = row0; row < row1; ++row, dp += d.down_row) {
            prefetch_row(dp + 4 * d.down_row, d.down_row);
            for (int p = p0; p < p1; ++p) {
                float v = 0.0f;
                d.down_dot((int) n_ff, &v, 0, dp, 0, t.actq + size_t(p) * d.down_xq_bytes, 0, 1);
                t.part[int64_t(p) * n_out + row] = t.w[p] * v;
            }
        }
    }
    const int64_t m4 = g_tm ? now_ns() : 0;
    barrier();
    const int64_t m5 = g_tm ? now_ns() : 0;
    if (g_tm) {
        g_m_wait_gu += m2 - m1;
        g_m_wait_dn += m5 - m4;
        if (ith < 32) {
            g_thr[ith][0] += m0 - t.t_start;
            g_thr[ith][1] += m1 - m0;
            g_thr[ith][2] += my_items;
            g_thr[ith][3] += m2 - m1;
            g_thr[ith][4] += m4 - m3;
            g_thr[ith][5] += m5 - m4;
        }
    }

    for (int64_t r = ith * 64; r < n_out; r += int64_t(n_threads) * 64) {
        const int64_t r1 = std::min<int64_t>(r + 64, n_out);
        for (int64_t row = r; row < r1; ++row) {
            float acc[32] = {};
            for (int p = 0; p < t.m; ++p) {
                acc[t.p_tok[p]] += t.part[int64_t(p) * n_out + row];
            }
            for (int tk = 0; tk < t.n_tok; ++tk) {
                t.y[int64_t(tk) * n_out + row] = acc[tk];
            }
        }
    }
    if (g_tm && ith == 0) {
        const int64_t m6 = now_ns();
        if (t.n_tok <= 4) {   // decode windows only (prompt calls have tens of experts)
            hist_add(g_hist_gu, m2 - m0);
            hist_add(g_hist_call, m6 - m0);
            hist_add(g_hist_pe, (m6 - m0) / std::max(1, t.n_groups));
        }
        g_m_gu += m2 - m0;
        g_m_q += m3 - m2;
        g_m_dn += m5 - m3;
        g_m_red += m6 - m5;
        g_m_runs++;
        g_m_groups += t.n_groups;
        g_m_pairs += t.m;
        g_m_bytes += int64_t(t.n_groups) * int64_t(d.gate_exp + d.up_exp + d.down_exp);
    }
}

void hpcache_cpu_pool::run_multi(const hpcache_expert_desc & d, const float * x, int n_tok, const int32_t * ids,
        const int32_t * g_first, int n_groups, const int32_t * p_tok, const float * p_w, float * y) {
    const int n_pairs = n_groups > 0 ? g_first[n_groups] : 0;
    if (n_pairs == 0) {
        memset(y, 0, size_t(n_tok) * d.n_embd * sizeof(float));
        return;
    }
    const int64_t c0 = g_tm ? now_ns() : 0;
    if (xq_gate.size() < d.gate_xq_bytes * n_tok) {
        xq_gate.resize(d.gate_xq_bytes * n_tok);
    }
    if (xq_up.size() < d.up_xq_bytes * n_tok) {
        xq_up.resize(d.up_xq_bytes * n_tok);
    }
    if (actq.size() < d.down_xq_bytes * n_pairs) {
        actq.resize(d.down_xq_bytes * n_pairs);
    }
    if (act.size() < size_t(n_pairs) * d.n_ff) {
        act.resize(size_t(n_pairs) * d.n_ff);
    }
    if (part.size() < size_t(n_pairs) * d.n_embd) {
        part.resize(size_t(n_pairs) * d.n_embd);
    }
    for (int tk = 0; tk < n_tok; ++tk) {
        d.gate_quant(x + int64_t(tk) * d.n_embd, xq_gate.data() + size_t(tk) * d.gate_xq_bytes, d.n_embd);
        d.up_quant(x + int64_t(tk) * d.n_embd, xq_up.data() + size_t(tk) * d.up_xq_bytes, d.n_embd);
    }

    if (HPCACHE_UNLIKELY(g_cnt)) {
        g_tok_calls[std::min(n_tok, 32)]++;
        for (int g = 0; g < n_groups; ++g) {
            const int k = g_first[g + 1] - g_first[g];
            g_tok_hist[std::min(k, 8)]++;
            if (d.gate_multi != nullptr && (k >= 2 || d.multi_one)) {
                g_tok_multi++;
            }
        }
    }

    task t;
    t.d        = &d;
    t.ids      = ids;
    t.w        = p_w;
    t.m        = n_pairs;
    t.y        = y;
    t.n_groups = n_groups;
    t.n_tok    = n_tok;
    t.g_first  = g_first;
    t.p_tok    = p_tok;
    t.xq_gate  = xq_gate.data();
    t.xq_up    = xq_up.data();
    t.act      = act.data();
    t.actq     = actq.data();
    t.part     = part.data();

    if (!active.load(std::memory_order_acquire)) {
        set_active(true);
    }

    done.store(0, std::memory_order_relaxed);
    bar_count.store(0, std::memory_order_relaxed);
    t.t_start = g_tm ? now_ns() : 0;
    current.store(&t, std::memory_order_release);
    job_gen.fetch_add(1, std::memory_order_acq_rel);

    if (g_tm) {
        g_m_pre += now_ns() - c0;
    }
    execute(t, 0);

    const int others = n_threads - 1;
    while (done.load(std::memory_order_acquire) < others) {
        HPCACHE_PAUSE();
    }
    if (g_tm) {
        g_m_call += now_ns() - c0;
    }
}

void hpcache_cpu_pool::run(const hpcache_expert_desc & d, const float * x, const int32_t * ids, const float * w,
        int m, float * y) {
    if (xq_gate.size() < d.gate_xq_bytes) {
        xq_gate.resize(d.gate_xq_bytes);
    }
    if (xq_up.size() < d.up_xq_bytes) {
        xq_up.resize(d.up_xq_bytes);
    }
    if (actq.size() < d.down_xq_bytes * 32) {
        actq.resize(d.down_xq_bytes * 32);
    }
    if (act.size() < size_t(32) * d.n_ff) {
        act.resize(size_t(32) * d.n_ff);
    }
    if (part.size() < size_t(32) * d.n_embd) {
        part.resize(size_t(32) * d.n_embd);
    }

    d.gate_quant(x, xq_gate.data(), d.n_embd);
    d.up_quant(x, xq_up.data(), d.n_embd);
    if (HPCACHE_UNLIKELY(g_cnt)) {
        g_tok_calls[1]++;
        g_tok_hist[1] += m;
        if (d.multi_one) {
            g_tok_multi += m;
        }
    }

    task t;
    t.d   = &d;
    t.ids = ids;
    t.w   = w;
    t.m   = m;
    t.y   = y;
    t.xq_gate = xq_gate.data();
    t.xq_up   = xq_up.data();
    t.act  = act.data();
    t.actq = actq.data();
    t.part = part.data();

    // wake workers that are parked, a job is only joined by running threads
    if (!active.load(std::memory_order_acquire)) {
        set_active(true);
    }

    done.store(0, std::memory_order_relaxed);
    bar_count.store(0, std::memory_order_relaxed);
    t.t_start = g_tm ? now_ns() : 0;
    current.store(&t, std::memory_order_release);
    job_gen.fetch_add(1, std::memory_order_acq_rel);

    execute(t, 0);

    const int others = n_threads - 1;
    while (done.load(std::memory_order_acquire) < others) {
        HPCACHE_PAUSE();
    }
}
