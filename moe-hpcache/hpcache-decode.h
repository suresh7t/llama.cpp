#pragma once

// branch hint for cold paths (diagnostics, logging, the event log)
#if defined(__GNUC__) || defined(__clang__)
#define HPCACHE_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define HPCACHE_UNLIKELY(x) (x)
#endif

#include "hpcache-cpu.h"
#include "hpcache-arena.h"
#include "hpcache-cuda.h"
#ifdef HPCACHE_EVENT_LOG
#include "hpcache-metrics.h"
// a host thread logs into its own ring; without HPCACHE_EVENT_LOG the call is not compiled
#define HPCACHE_LOG(ring, ...) do { if (HPCACHE_UNLIKELY((ring) != nullptr)) { hpcache_metrics::host_log(*(ring), __VA_ARGS__); } } while (0)
#else
#define HPCACHE_LOG(...) do { } while (0)
#endif
#include "llama-moe-provider.h"

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct hpcache_pool_options {
    bool        enabled       = true;
    size_t      pool_bytes    = 0;                 // 0: free device memory minus reserve_bytes, capped by plan_bytes
    size_t      reserve_bytes = size_t(1280) << 20; // left free for compute buffers and the desktop
    size_t      headroom_bytes = SIZE_MAX;          // left free on top of that so that the OS does not page idle weights out; SIZE_MAX: min(1.5 GiB, a tenth of the card)
    size_t      plan_bytes    = 0;                 // plan budget, the pool may exceed it by 10%
    int         n_layers      = 0;                 // MoE layers, to split an unranked pool evenly
    int         max_tokens    = 32;                // most tokens of one call: decode windows and short prompt batches (the CPU
                                                   // pool decodes an expert once for its tokens, hpcache-iq512.h); larger batches go to ggml
    std::string profile;                           // Strata expert profile, ranked (layer, expert) pairs
    bool        cpu_kernel    = true;              // own expert kernel, false: a ggml graph per layer
    bool        prefault      = true;              // read all expert pages once at load, so decode never waits on the disk
    int         swap_every    = 1;                 // decode steps between admission rounds
    int         max_swaps     = 48;                // experts replaced per round (one per layer at most: 48 layers; 24 left ~0.4 CPU experts per window unserved)
    int         fill_swaps    = 64;                // experts loaded per round into empty slots
    int         tail_skip     = 7;               // CHANGES THE OUTPUT. R > 0: a missed expert that every token of the window routes at rank >= R
                                                   // (R of the top-k, 0 based) and that the CPU would compute is skipped, its weight is not renormalised (as Strata's STRATA_ROUTE_TAIL_SKIP). 0 = off
    float       decay         = 0.9f;              // score decay per round
    bool        async_swaps   = true;              // copy replaced experts during the next step, publish them one step later
    bool        swap_kernel   = true;              // a kernel copies the swaps from the page-locked arena (the copy engine stays free for
                                                   // the inputs of the next decode, +1.6 t/s with MTP); experts outside the page-locked part
                                                   // still use the copier. swap_kernel=0 or HPCACHE_SWAP_KERNEL=0: the copier takes all
    bool        pcie          = true;              // the GPU computes a share of the missed experts from the arena, over PCIe
    int         pcie_max      = 3;                 // most experts per layer on that path
    int         pcie_win_max  = 6;                 // most experts per layer on that path for a window of several tokens
    bool        pcie_multi    = true;              // the PCIe path serves windows of several tokens too (HPCACHE_PCIE_MULTI=0 turns it off)
    float       pcie_frac     = 0.55f;             // start share of the missed experts of a layer
    float       lane_pcie_us  = 0.0f;              // GPU lane cost of a PCIe expert from the calibration, 0: built-in model
    bool        pcie_adapt    = true;              // move the share toward balance from the measured GPU wait
    bool        arena         = true;              // read the expert tensors from the GGUF into one page-locked region
    size_t      pin_bytes     = 0;                 // most that is page-locked, 0 = all of it
    size_t      arena_bytes   = 0;                 // cap of that region, 0 = the size of the expert weights
    bool        ple_ram       = true;              // read the per-layer embedding table once into a region of our own,
                                                   // instead of the model mapping reading its rows from disk on demand
    bool        spare_slot    = false;             // one unmapped slot per layer receives the copy, the victim stays mapped until it lands
    bool        stage_admit   = true;              // the stage kernels also write their first expert into an unmapped slot of the layer
                                                   // (its admit slot); the next admission round maps it when it beats the weakest
                                                   // resident expert, without a copy from the arena. stage_admit=0 or HPCACHE_STAGE_ADMIT=0: off
    int         admit_slots   = 2;                 // admit slots per layer (1 to 8): the first staged experts that are kept (HPCACHE_ADMIT_SLOTS)
    bool        fetch_admit   = false;             // Strata's way: every staged expert is kept, written by the stage kernel over the coldest
                                                   // slot that the step does not route (no reserved admit slots, no score test), admission
                                                   // runs every step, and the swaps are cut to fetch_swaps a round (fetch_admit=1 or
                                                   // HPCACHE_FETCH_ADMIT=1)
    int         fetch_swaps   = 2;                 // with fetch_admit: experts replaced per round by the swap kernel (HPCACHE_FETCH_SWAPS)
    bool        fetch_score   = false;             // with fetch_admit: a staged expert only replaces a victim it beats by the admission gain
                                                   // (the score test of the admit slots), and the swaps keep max_swaps (HPCACHE_FETCH_SCORE=1)
    bool        stage_hot     = true;              // the PCIe path stages the misses that the pool wants first (score above the weakest
                                                   // resident expert), so that admission takes them (HPCACHE_STAGE_HOT=0: the last misses in routing order)
    bool        grow          = true;              // at the first decode, add slots from the device memory that is still free
    size_t      grow_margin_bytes = size_t(400) << 20;   // left free after growing (below the WDDM budget on Windows)
    int         grow_after    = 16;                // decode steps before growing, so that every buffer and graph of the run exists
                                                   // (draft context, windows); 0: at the first step, keeping the headroom free
    bool        gpu2          = false;             // a second CUDA card holds a static pool of the top-ranked experts
    std::string gpu2_name;                         // device name such as CUDA1, empty: the first CUDA card besides the pool's
    size_t      gpu2_pool_bytes    = 0;            // cap of that pool, 0 = free memory minus the reserve
    size_t      gpu2_reserve_bytes = size_t(800) << 20;   // left free on it for the display, the driver and scratch
    bool        gpu2_keepalive     = true;         // run a spinner on it so the driver keeps its clocks up, see hpcache_cuda_keepalive_start
};

// Single-token decode of the routed experts through a doorbell: the GPU publishes the router
// output to pinned memory, a CPU thread computes the experts, and the GPU merges the result.
class hpcache_decoder {
public:
    hpcache_decoder(const llama_moe_host * host, int n_threads, const hpcache_pool_options & options);
    ~hpcache_decoder();

    hpcache_decoder(const hpcache_decoder &) = delete;
    hpcache_decoder & operator=(const hpcache_decoder &) = delete;

    bool ok() const { return cpu != nullptr; }
    // number of MoE layers of the model, when the options did not say; splits an unranked pool evenly
    void set_moe_layers(int n) { if (opts.n_layers <= 0) { opts.n_layers = n; } }

    // returns NULL when the layer is not supported, so that the core builds the stock path
    ggml_tensor * build_layer(const llama_moe_layer_request & req);

    void begin(const llama_moe_decode_info & info);
    void end();

    // run from the graph, on the stream of the CUDA backend
    void publish(void * stream, int il, const ggml_tensor * x, const ggml_tensor * ids, const ggml_tensor * w);
    void wait_merge(void * stream, int il, ggml_tensor * dst);
    // the stage arguments of layer il for a capture: the layer's own, with the pool tensors and the admit slot when admission is on
    hpcache_stage_args stage_args(int il, const hpcache_stage_args & base);

    // userdata of the graph ops
    struct op_ctx {
        hpcache_decoder * decoder;
        int il;
        const int32_t * table;   // device slot table of the layer, NULL without a pool
        int n_expert = 0;
        int pcie_m = 0;          // experts on the PCIe path, 0 = none
        const volatile int32_t * pcie_frac = nullptr;   // device address of the share, read by the kernels
        const hpcache_stage_args * stage = nullptr;
        int32_t * stage_table = nullptr;   // window path: expert -> staging slot, -1 when not staged
        int32_t * stage_sel = nullptr;     // window path: the selection (hpcache_stage_sel_n entries), select kernel -> copy kernel
        int win_cap = 0;        // window path: most staged experts
        int32_t miss_id = 0;     // id of a missed expert in the pool ops: 0, or -1 when the matvec skips it
        int stamp_event = 0;     // event log: the event a stamp op records
        const ggml_tensor * g2_in = nullptr;   // second card: its input block, holds the sequence number
    };

private:
    struct layer;

    void log(enum ggml_log_level level, const std::string & message) const;
    bool ensure_doorbell(int n_embd, int k);
    void arm();
    std::unique_ptr<layer> make_layer(const llama_moe_layer_request & req);
    struct cpu_graph;
    cpu_graph * cpu_graph_for(layer & l, int n_miss);
    void init_pool(const llama_moe_layer_request & req);
    void alloc_pool(layer & l, int il);
    void grow_pool();
    void init_gpu2(size_t slot_bytes, bool real_model);
    void alloc_gpu2(layer & l, int il);
    bool gpu2_active() const { return gpu2_backend != nullptr && gpu2_placed > 0; }
    cpu_graph * gpu2_graph_for(layer & l, int m);
    void follower2();
    void serve2(uint32_t seq);
    void warm_gpu2();
public:
    void g2_finish(void * stream, const ggml_tensor * dst, const op_ctx * c);   // from the last op of the second card's graph
    const int8_t * gtab_dev = nullptr;   // the split table in the memory of the first card, NULL when the share is used
private:
    // the graph of the second card ends with an op that writes the result and the flag, HPCACHE_G2_HOST_DONE=1 turns it off
    bool g2_device_done = true;
#ifdef HPCACHE_EVENT_LOG
    // event log for benchmarks, see hpcache-metrics.h: built with HPCACHE_EVENT_LOG, HPCACHE_STEPS=<csv path> turns it on
    void steps_calibrate();
    void steps_start();
    bool steps_on = false;
    bool steps_calibrated = false;
    // host clock minus the globaltimer of the first and the second card, at the first calibration and at the latest one; the
    // clocks drift against each other by some ppm, which is 100 us over a 10 s run
    long long steps_off_lead = 0, steps_off_g2 = 0;
    long long steps_off_lead_0 = 0, steps_off_g2_0 = 0, steps_host_0 = 0, steps_host_1 = 0;
    std::deque<op_ctx> steps_ctxs;
    hpcache_metrics metrics;
    // one ring per producer: the stream of each card, the CPU follower, the worker of the second card, the graph thread
    hpcache_metric_ring * ring_lead = nullptr, * ring_g2 = nullptr, * ring_cpu = nullptr, * ring_w2 = nullptr, * ring_main = nullptr;
public:
    void stamp(void * stream, int event, int il);         // from a stamp op of the first card's graph
    void stamp_g2(void * stream, const op_ctx * c);       // from a stamp op of the second card's graph
private:
#endif
    bool device_free_bytes(size_t & free_bytes, size_t & total_bytes) const;   // true when read from NVML
    bool device_free_bytes(ggml_backend_dev_t dev, size_t & free_bytes, size_t & total_bytes) const;
    bool copy_slot(layer & l, int slot, int e);
    bool load_slot(layer & l, int slot, int e);
    void publish_pending();
    void init_arena();
    void init_ple();
    void attach_ple(ggml_tensor * root);
    // slot tables: copy a layer's table to the pinned mirror, and upload everything that changed in one copy
    void stage_table(layer & l);
    void flush_tables();
    hpcache_table_block tables;
    int      tables_dirty_upto = 0;
    bool attach_arena(layer & l);
    bool init_pcie(layer & l);
    ggml_backend_buffer_t pcie_buf = nullptr;   // device staging slots shared by all layers, pcie_max per tensor kind
    size_t   pcie_slot_bytes = 0;               // size of one staging slot
    int      pcie_alias = -1;                   // 1 when the device address of the arena is its host address
    int64_t  n_pcie_experts = 0;
    int64_t  n_tail_skipped = 0;   // missed experts the CPU did not compute (tail_skip)
    int32_t * d_stage_table = nullptr;          // device table of the staged experts of a window, shared by all layers,
                                                // followed by the window's selection (stage_sel)
    int      stage_table_n = 0;
    int64_t  n_pcie_win_experts = 0;            // experts staged for windows of several tokens
    int64_t  n_pcie_win_windows = 0;
    // copier timing: how long a batch of swaps takes to land, and how long the next round waits for it
    int64_t  copy_batches = 0, copy_us_sum = 0, copy_us_max = 0;
    int64_t  pub_waits = 0, pub_blocked = 0, pub_wait_us_sum = 0, pub_wait_us_max = 0;
    // balance of the two expert paths: the share moves so that the GPU waits a little for the CPU
    void     adapt_share();
    // the split of the missed experts of a layer between the CPU and the PCIe path, from a model of the three lanes
    // (HPCACHE_GTAB=0 uses the share instead, HPCACHE_LANE_MODEL=c3_0,c3_h,c3_g,cc_0,cc_e,c2_0,c2_e sets the model)
    void fill_gtab();
    void build_gtab();
    bool gtab_on = false;
    // the lane model, in us: first card (fixed, per pool hit, per PCIe expert), CPU (fixed, per expert), second card
    double lane_c3[3] = { 74.0, 9.0, 81.0 };
    double lane_cc[2] = { 17.0, 83.0 };
    double lane_c2[2] = { 132.0, 22.0 };
    // the CPU lane is fitted to this machine: least squares of serve() time against CPU experts, single-token layers only
    // (HPCACHE_LANE_FIT=0 or HPCACHE_LANE_MODEL keeps the model fixed)
    bool lane_fit = false;
    std::atomic<int64_t> lane_n{0}, lane_x{0}, lane_y{0}, lane_xx{0}, lane_xy{0};
    int64_t lane_last_decode = 0;
    void refit_cpu_lane();
    float    share_now = 0.55f;
    int64_t  adapt_last_decode = 0, adapt_last_serve = 0;
    unsigned long long adapt_last_wait_ns = 0;
    double   last_wait_us_per_layer = 0.0;
    void prefault_layer(layer & l, int il);
    std::vector<int32_t> grp_of;         // expert -> group of the window being served, -1 outside serve()
    int64_t n_dedup_pairs = 0, n_dedup_groups = 0;   // CPU (token, expert) pairs of the windows, and the distinct experts among them
    int64_t verify_n = 0;
    double  verify_sum = 0.0, verify_max = 0.0;
    int64_t prefault_bytes = 0;
    int64_t prefault_us = 0;
    void admit();

    void follower();
    void serve(uint32_t seq);

    const llama_moe_host * host;
    hpcache_pool_options   opts;

    // GPU expert pool, sized once at the first layer
    ggml_backend_dev_t pool_dev = nullptr;
    int      pool_device_index = -1;
    bool     pool_init = false;
    bool     pool_grown = false;                  // grow_pool() has run for this pool
    bool     any_plain_pool = false;              // a layer's pool is a plain buffer (no virtual memory): grow at the first step
    bool     vmm_warned = false;
    size_t   pool_budget = 0;
    size_t   pool_headroom = 0;                   // left free at sizing, kept by grow_pool()
    size_t   pool_used = 0;
    int64_t  pool_slots = 0;
    int64_t  pool_rank_limit = 0;                 // end of the profile ranks that the pool takes (first rank: rank_base)
    int64_t  rank_base = 0;                       // profile ranks before this one live on the second card

    // second CUDA card: static pool, filled once
    ggml_backend_dev_t gpu2_dev = nullptr;
    int      gpu2_index = -1;
    size_t   gpu2_budget = 0;
    size_t   gpu2_used = 0;
    int64_t  gpu2_slots = 0;                      // slots that fit the budget
    int64_t  gpu2_placed = 0;                     // slots filled so far
    int      gpu2_layers = 0;
    int64_t  gpu2_load_us = 0;
    bool     gpu2_logged = false;
    ggml_backend_t gpu2_backend = nullptr;
    ggml_backend_buffer_t gpu2_stage_buf = nullptr;   // page-locked copy of the input block, the source of its one upload
    char *   gpu2_stage = nullptr;
    bool     gpu2_warm = false;                   // the graphs and the staging block of the second card exist, see warm_gpu2
    void *   gpu2_keepalive = nullptr;            // spinner that holds the clocks of the second card up
    std::atomic<int64_t> n_gpu2{0};               // routed experts served by the second card
    std::thread          thread2;                 // worker of the second card, answers each ring like the follower
    hpcache_sync::signal follower2_sig;
    std::atomic<bool>    idle2{true};
    int64_t  g2_n = 0, g2_empty = 0, g2_m = 0, g2_graph_us = 0, g2_set_us = 0, g2_compute_us = 0, g2_get_us = 0;   // worker timing
    std::vector<std::pair<int, int>> profile;     // (layer, expert), ranked
    std::unique_ptr<hpcache_arena> arena;
    std::unique_ptr<hpcache_arena> ple_arena;       // the per-layer embedding table (ple_ram)
    bool     ple_attached = false;
    bool     arena_checked = false;
    int64_t  n_arena_tensors = 0;
    int      steps = 0;
    std::atomic<int64_t> n_routed{0};
    std::atomic<int64_t> n_hit{0};
    // pool hits by position in the window: [window size 1..8][position][0 routed, 1 pool hit, 2 staged over PCIe]
    int64_t pos_stat[9][8][3] = {};
    int64_t  n_swapped = 0;
    int64_t  swap_us = 0;

    // copies queued by the previous admission round, mapped once the data has landed
    struct pending_swap {
        layer * l;
        int     slot;
        int     expert;
        int     victim = -1;   // slot unmapped when the copy is published, becomes the layer's spare
    };
    std::vector<pending_swap> pending;

    // copies of the queued swaps run here: the source is pageable memory, so each copy blocks its caller
    void copier_main();
    void copier_submit(const std::vector<pending_swap> & jobs);
    void copier_wait();
    // swap_kernel: the copies of the layers whose arena the GPU can read go to one kernel, the rest to the copier
    void submit_swaps(const std::vector<pending_swap> & jobs);
    bool swap_sources(layer & l);
    bool    swap_kernel_busy = false;
    bool    swap_reserved    = false;   // the swap kernel's chunk list is allocated at its worst-case size (submit_swaps)
    int64_t n_swap_kernel = 0, n_swap_copier = 0, n_swap_launches = 0;
    // publish_pending's wait for the previous round's swap kernel: rounds with one in flight, still running, wait time
    int64_t swk_waits = 0, swk_blocked = 0, swk_wait_us_sum = 0, swk_wait_us_max = 0;
    // stage_admit: per layer index il, [il * A, il * A + A) the admit slots the stage kernels write (-1 off), and
    // [adm_layers * A + il * A, ...) the experts they wrote (-1 none), A = hpcache_admit_max; mapped page-locked memory, written by
    // the host only between steps
    static constexpr int adm_layers = 256;
    void    mark_hot();
    int32_t * adm_host = nullptr;
    int32_t * adm_dev  = nullptr;
    // a device copy of the admit slots ([0, adm_layers * A) of adm_host): a stage block read them over PCIe before its copy
    // (~7 us), flush_tables uploads them when arm_admit changed them. NULL: the kernels read the mapped ones.
    // Layout: adm_host (mapped) [0, LA) admit slots, [LA, 2 LA) admitted experts, [2 LA, 3 LA) their slots (fetch_admit);
    // adm_slot_dev (device) and its host shadow adm_up [0, LA) admit slots or candidate victim slots, [LA, 2 LA) the candidates'
    // experts (fetch_admit); LA = adm_layers * hpcache_admit_max
    int32_t * adm_slot_dev = nullptr;
    std::vector<int32_t> adm_up;
    bool      adm_dirty    = false;
    // fetch_score: per layer index, adm_beat_stride entries, the beat[] of hpcache_stage_args (device and host shadow)
    static constexpr int adm_beat_stride = 1024;
    uint8_t * adm_beat_dev = nullptr;
    std::vector<uint8_t> adm_beat;
    int       adm_beat_upto = 0;   // layer indices below this one are uploaded
    void    arm_admit(layer & l);
    void    check_slots();
    void    admit_staged(std::vector<layer *> & touched);
    int64_t n_stage_seen = 0, n_stage_admitted = 0, n_stage_refused = 0;
    std::thread             copier;
    hpcache_sync::spinlock  copier_lock;     // copier_jobs and the copy statistics
    hpcache_sync::signal    copier_work;     // jobs queued or quit
    hpcache_sync::signal    copier_done;     // the queued jobs have landed
    std::vector<pending_swap> copier_jobs;
    std::atomic<bool>       copier_has_jobs{false};
    std::atomic<bool>       copier_busy{false};
    std::atomic<bool>       copier_quit{false};

    ggml_backend_t cpu = nullptr;
    hpcache_get_traits_fn get_traits = nullptr;
    int n_cpu_threads = 1;
    std::unique_ptr<hpcache_cpu_pool> cpu_pool;

    hpcache_doorbell db;

    hpcache_sync::spinlock layers_lock;
    std::map<int, std::unique_ptr<layer>> layers;
    std::deque<op_ctx> op_ctxs;

    std::atomic<void *> stream{nullptr};
    std::atomic<int>    device{-1};

    // routing histogram per layer, written at exit when HPCACHE_ROUTING_DUMP is set
    int n_expert = 0;
    std::vector<std::vector<uint32_t>> routing;

    // timing, in microseconds
    std::atomic<int64_t> n_serve{0};
    std::atomic<int64_t> serve_us{0};
    std::atomic<int64_t> n_decode{0};
    std::atomic<int64_t> decode_us{0};
    std::atomic<int64_t> decode_start_us{0};

    std::thread             thread;
    hpcache_sync::signal    follower_sig;    // armed, idle or quit changed
    std::atomic<bool>       armed{false};
    std::atomic<bool>       idle{true};
    std::atomic<bool>       quit{false};
};
