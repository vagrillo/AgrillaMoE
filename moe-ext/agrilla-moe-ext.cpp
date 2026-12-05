// AgrillaMoE — MoE routing extensions (see agrilla-moe-ext.h).
//
// Environment (set by src/main.cpp; the fork itself never reads these):
//   LLAMA_MOE_LIQUID=1                enable the liquid expansion
//   LLAMA_MOE_LIQUID_INDEX=NAME       tail_rel | tail | entropy | kept_entropy | eff
//   LLAMA_MOE_LIQUID_BANDS=S-E:T0:Tn:topE[,S-E:T0:Tn:topE...]
//   LLAMA_MOE_LIQUID_DECAY_END=D      0.99..D linear influence of the extra ranks
//   LLAMA_MOE_LIQUID_NO_DECAY=1       extra ranks at full influence
//   LLAMA_MOE_LIQUID_RENORM=auto|always|never
//   LLAMA_MOE_LOOP=N                  max repetitions of the expert block (layer looping)
//   LLAMA_MOE_LOOP_LAYERS=S-E[,S-E..] looped layers (default 0--1 = all)
//   LLAMA_MOE_LOOP_INDEX=NAME         router perplexity index deciding the turns
//   LLAMA_MOE_LOOP_T0=T               repeat the layer while perplexity > T (first turn)
//   LLAMA_MOE_LOOP_TNEXT=T            threshold of the following turns (default T0)
//   LLAMA_MOE_LOOP_DECAY_END=D        repetitions at linear influence 0.99..D (default full weight)
//   LLAMA_MOE_ATTN_FILTER=all|full|linear  restrict the expansion to the layers with
//                                     full or linear (recurrent) attention; hybrid
//                                     models only (e.g. Qwen4 35B-A3B: 10 full + 30 linear)

#include "agrilla-moe-ext.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>

namespace agrilla {

// near-zero guard for divisions/log on router probabilities (same as AgrimlxO)
static constexpr float kAgrillaEps = 1e-12f;

thread_local agrilla_moe_router_note t_agrilla_moe_router_note;
static thread_local bool t_agrilla_loop_listen = false;
static thread_local int  t_agrilla_loop_depth = 0;

// ---------------------------------------------------------------- env util

static bool agrilla_eqi(const char * a, const char * b) {
    while (*a && *b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

static bool agrilla_env_on(const char * name) {
    const char * v = getenv(name);
    if (!v || !*v) return false;
    return !agrilla_eqi(v, "0") && !agrilla_eqi(v, "off") && !agrilla_eqi(v, "false") && !agrilla_eqi(v, "no");
}

static bool agrilla_env_float(const char * name, float & out) {
    const char * v = getenv(name);
    if (!v || !*v) return false;
    char * end = nullptr;
    const float r = strtof(v, &end);
    if (end == v) return false;
    out = r;
    return true;
}

static bool agrilla_env_int(const char * name, int & out) {
    const char * v = getenv(name);
    if (!v || !*v) return false;
    char * end = nullptr;
    const long r = strtol(v, &end, 10);
    if (end == v) return false;
    out = (int) r;
    return true;
}

// --------------------------------------------------- attention-type filter
//
// --moe-attn-filter full|linear|all (env LLAMA_MOE_ATTN_FILTER): hybrid models
// only (Qwen4/Qwen3.6/Qwen3-Next style: most layers carry linear attention, a
// periodic subset keeps full attention). The per-layer flags come from the fork
// hparams (is_recr_impl) through agrilla_moe_ext_setup(); when the architecture
// carries no such info the filter stays inert.

enum agrilla_attn_filter { AGRILLA_ATTN_ALL = 0, AGRILLA_ATTN_FULL, AGRILLA_ATTN_LINEAR };

namespace {

struct agrilla_attn_filter_state {
    int                      mode  = AGRILLA_ATTN_ALL;
    std::vector<uint8_t>     recr;      // 1 = linear-attention layer, 0 = full attention
    bool                     valid = false;   // a non-all mode was requested
    mutable bool             warned_missing = false;   // warn-once from the const accessor
};

agrilla_attn_filter_state & agrilla_attn_filter_state_mutable() {
    static agrilla_attn_filter_state s = [] {
        agrilla_attn_filter_state s;
        const char * v = getenv("LLAMA_MOE_ATTN_FILTER");
        if (!v || !*v || agrilla_eqi(v, "all")) {
            return s;
        }
        if (agrilla_eqi(v, "full")) {
            s.mode = AGRILLA_ATTN_FULL;
        } else if (agrilla_eqi(v, "linear")) {
            s.mode = AGRILLA_ATTN_LINEAR;
        } else {
            fprintf(stderr, "moe: attention filter: invalid LLAMA_MOE_ATTN_FILTER '%s' (expected all, full or linear) -> all\n", v);
            return s;
        }
        s.valid = true;   // mode requested; the flags arrive at setup time
        return s;
    }();
    return s;
}

} // namespace

const agrilla_attn_filter_state & agrilla_attn_filter_cfg() {
    return agrilla_attn_filter_state_mutable();
}

bool agrilla_moe_expansion_layer_ok(int il) {
    const agrilla_attn_filter_state & s = agrilla_attn_filter_cfg();
    if (s.mode == AGRILLA_ATTN_ALL) {
        return true;
    }
    if (!s.valid || s.recr.empty()) {
        if (!s.warned_missing) {
            s.warned_missing = true;
            fprintf(stderr, "moe: attention filter: model carries no per-layer attention types -> filter ignored\n");
        }
        return true;
    }
    if (il < 0 || il >= (int) s.recr.size()) {
        return true;
    }
    const bool linear = s.recr[(size_t) il] != 0;
    return s.mode == AGRILLA_ATTN_LINEAR ? linear : !linear;
}

static std::vector<std::string> agrilla_split(const std::string & s, char sep) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (true) {
        const size_t nxt = s.find(sep, pos);
        if (nxt == std::string::npos) {
            out.push_back(s.substr(pos));
            break;
        }
        out.push_back(s.substr(pos, nxt - pos));
        pos = nxt + 1;
    }
    return out;
}

static std::string agrilla_trim(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

// "S-E[,S-E...]" -> inclusive 0-based ranges (E = -1 means "last layer")
static bool agrilla_parse_layers(const std::string & spec, std::vector<std::pair<int, int>> & out) {
    for (const auto & item : agrilla_split(spec, ',')) {
        const std::string t = agrilla_trim(item);
        if (t.empty()) continue;
        int s = 0, e = -1;
        if (sscanf(t.c_str(), "%d-%d", &s, &e) != 2 || s < 0 || (e < s && e != -1)) {
            return false;
        }
        out.emplace_back(s, e);
    }
    return !out.empty();
}

// "S-E:T0:Tn:topE[, ...]" -> liquid bands
static bool agrilla_parse_bands(const std::string & spec, std::vector<agrilla_liquid_band> & out) {
    for (const auto & item : agrilla_split(spec, ',')) {
        // fields: layers, T0, [Tn], topE   (Tn defaults to T0)
        const std::vector<std::string> f = agrilla_split(agrilla_trim(item), ':');
        if (f.size() != 3 && f.size() != 4) return false;
        agrilla_liquid_band b;
        if (sscanf(agrilla_trim(f[0]).c_str(), "%d-%d", &b.start, &b.end) != 2) return false;
        b.perp_t    = strtof(agrilla_trim(f[1]).c_str(), nullptr);
        if (f.size() == 3) {
            b.top_e     = atoi(agrilla_trim(f[2]).c_str());
            b.perp_next = b.perp_t;
        } else {
            b.perp_next = strtof(agrilla_trim(f[2]).c_str(), nullptr);
            b.top_e     = atoi(agrilla_trim(f[3]).c_str());
        }
        if (b.start < 0 || b.end < b.start) return false;
        out.push_back(b);
    }
    return !out.empty();
}

// ---------------------------------------------------------------- config

// startup configuration from the environment (parsed once)
static const agrilla_liquid_config & agrilla_moe_liquid_startup_cfg() {
    static const agrilla_liquid_config c = [] {
        agrilla_liquid_config c;
        if (!agrilla_env_on("LLAMA_MOE_LIQUID")) {
            return c;
        }
        c.enabled = true;

        const char * idx_env = getenv("LLAMA_MOE_LIQUID_INDEX");
        const std::string idx_name = idx_env ? agrilla_trim(idx_env) : "tail_rel";
        if (!agrilla_moe_liquid_parse_index(idx_name, c.index)) {
            fprintf(stderr, "moe: liquid expansion: unknown index '%s' (expected tail_rel, tail, entropy, kept_entropy, eff) -> tail_rel\n",
                    idx_name.c_str());
            c.index = AGRILLA_LIQUID_TAIL_REL;
        }

        const char * bands_env = getenv("LLAMA_MOE_LIQUID_BANDS");
        if (!bands_env || !agrilla_parse_bands(bands_env, c.bands) || c.bands.empty()) {
            fprintf(stderr, "moe: liquid expansion: no valid LLAMA_MOE_LIQUID_BANDS (S-E:T0:Tn:topE,...) -> feature off\n");
            c = agrilla_liquid_config();
            return c;
        }

        float d = 0.0f;
        if (agrilla_env_float("LLAMA_MOE_LIQUID_DECAY_END", d)) {
            if (d > 0.0f && d < 0.99f) {
                c.decay_end = d;
            } else {
                fprintf(stderr, "moe: liquid expansion: LLAMA_MOE_LIQUID_DECAY_END must be in (0, 0.99) -> %.2f\n", c.decay_end);
            }
        }
        c.no_decay = agrilla_env_on("LLAMA_MOE_LIQUID_NO_DECAY");

        const char * rn = getenv("LLAMA_MOE_LIQUID_RENORM");
        if (rn && *rn) {
            if      (agrilla_eqi(rn, "auto"))   c.renorm = 0;
            else if (agrilla_eqi(rn, "always")) c.renorm = 1;
            else if (agrilla_eqi(rn, "never"))  c.renorm = 2;
            else fprintf(stderr, "moe: liquid expansion: LLAMA_MOE_LIQUID_RENORM must be auto, always or never -> auto\n");
        }
        return c;
    }();
    return c;
}

// active liquid configuration: address-stable copy of the startup config that
// a per-request override can swap under the mutex (see agrilla_moe_ext_apply_request)
namespace {
struct agrilla_liquid_active {
    std::mutex           mtx;
    agrilla_liquid_config cfg;
    bool                 overridden = false;
    agrilla_liquid_active() : cfg(agrilla_moe_liquid_startup_cfg()) {}
};
agrilla_liquid_active & agrilla_liquid_active_state() {
    static agrilla_liquid_active s;
    return s;
}
} // namespace

const agrilla_liquid_config & agrilla_moe_liquid_cfg() {
    return agrilla_liquid_active_state().cfg;
}

// ------------------------------------------------------- per-request override

namespace {

std::mutex & agrilla_req_mtx() {
    static std::mutex m;
    return m;
}

agrilla_moe_request     t_req;
std::atomic<uint64_t>   t_req_version{0};
std::atomic<uint64_t>   t_req_applied{0};
std::atomic<int32_t>    t_last_experts{0};

// startup values of the static expansion + attention filter, for moe_reset
struct agrilla_static_startup {
    int32_t     experts    = 0;
    float       threshold  = 0.0f;
    int32_t     ls         = 0;
    int32_t     le         = 0;
    std::string filter     = "all";
};
agrilla_static_startup & agrilla_static_startup_state() {
    static agrilla_static_startup s;
    return s;
}

bool agrilla_filter_from_name(const std::string & name, int & mode) {
    if (agrilla_eqi(name.c_str(), "all"))    { mode = AGRILLA_ATTN_ALL;    return true; }
    if (agrilla_eqi(name.c_str(), "full"))   { mode = AGRILLA_ATTN_FULL;   return true; }
    if (agrilla_eqi(name.c_str(), "linear")) { mode = AGRILLA_ATTN_LINEAR; return true; }
    return false;
}

} // namespace

uint64_t agrilla_moe_ext_set_request(const agrilla_moe_request & req) {
    std::lock_guard<std::mutex> lk(agrilla_req_mtx());
    t_req = req;
    return t_req_version.fetch_add(1, std::memory_order_acq_rel) + 1;
}

void agrilla_moe_ext_note_startup_static(int32_t experts, float threshold,
        int32_t layer_start, int32_t layer_end) {
    auto & s = agrilla_static_startup_state();
    std::lock_guard<std::mutex> lk(agrilla_req_mtx());
    s.experts   = experts;
    s.threshold = threshold;
    s.ls        = layer_start;
    s.le        = layer_end;
    t_last_experts.store(experts, std::memory_order_relaxed);
}

static void agrilla_moe_ext_set_filter(const std::string & name) {
    int mode = -1;
    if (!agrilla_filter_from_name(name, mode)) {
        fprintf(stderr, "moe: attention filter: invalid filter '%s' (expected all, full or linear) -> ignored\n",
                name.c_str());
        return;
    }
    agrilla_attn_filter_state & s = agrilla_attn_filter_state_mutable();
    s.mode  = mode;
    s.valid = mode != AGRILLA_ATTN_ALL && !s.recr.empty();
    if (s.valid) {
        int n_linear = 0;
        for (uint8_t f : s.recr) {
            n_linear += f ? 1 : 0;
        }
        fprintf(stderr, "moe: attention filter: %s-attention layers only (%d full, %d linear of %d) [request]\n",
                mode == AGRILLA_ATTN_FULL ? "full" : "linear",
                (int) s.recr.size() - n_linear, n_linear, (int) s.recr.size());
    }
}

uint64_t agrilla_moe_ext_apply_request(int n_layer,
        int32_t & experts, float & threshold, int32_t & layer_start, int32_t & layer_end) {
    const uint64_t v = t_req_version.load(std::memory_order_acquire);
    if (v == 0 || v == t_req_applied.load(std::memory_order_relaxed)) {
        return v;
    }

    agrilla_moe_request r;
    {
        std::lock_guard<std::mutex> lk(agrilla_req_mtx());
        r = t_req;
    }
    if (!r.present) {
        t_req_applied.store(v, std::memory_order_release);
        return v;
    }

    auto & la = agrilla_liquid_active_state();
    std::lock_guard<std::mutex> lk2(la.mtx);

    if (r.reset) {
        const auto & s = agrilla_static_startup_state();
        {
            std::lock_guard<std::mutex> lk3(agrilla_req_mtx());
            experts     = s.experts;
            threshold   = s.threshold;
            layer_start = s.ls;
            layer_end   = s.le;
        }
        la.cfg        = agrilla_moe_liquid_startup_cfg();
        la.overridden = false;
        agrilla_moe_ext_set_filter(s.filter);
        t_last_experts.store(experts, std::memory_order_relaxed);
        if (s.experts > 0) {
            fprintf(stderr, "moe: request override: reset to the startup configuration (N=%d, thr %.2f, layers %d..%d)\n",
                    experts, threshold, layer_start, layer_end);
        } else {
            fprintf(stderr, "moe: request override: reset to the startup configuration (liquid-only startup, no static expansion)\n");
        }
    } else if (r.off) {
        experts = 0;
        la.cfg.enabled = false;
        t_last_experts.store(0, std::memory_order_relaxed);
        agrilla_moe_ext_note_ept(0.0);
        fprintf(stderr, "moe: request override: expansion off (stock top-K routing)\n");
    } else {
        const bool want_static  = r.experts >= 2;
        const bool liquid_field = r.liquid != -1 || !r.liquid_rules.empty() || !r.liquid_index.empty();
        const bool want_liquid  = r.liquid == 1 || (r.liquid == -1 && liquid_field && !want_static);

        if (want_liquid) {
            agrilla_liquid_config c = la.overridden ? la.cfg : agrilla_moe_liquid_startup_cfg();
            if (!r.liquid_rules.empty()) {
                std::vector<agrilla_liquid_band> bands;
                if (agrilla_parse_bands(r.liquid_rules, bands) && !bands.empty()) {
                    c.bands = bands;
                } else {
                    fprintf(stderr, "moe: request override: invalid moe_liquid_rules '%s' -> bands kept\n",
                            r.liquid_rules.c_str());
                }
            }
            if (!r.liquid_index.empty()) {
                agrilla_liquid_index idx;
                if (agrilla_moe_liquid_parse_index(r.liquid_index, idx)) {
                    c.index = idx;
                } else {
                    fprintf(stderr, "moe: request override: unknown moe_liquid_index '%s' -> kept\n",
                            r.liquid_index.c_str());
                }
            }
            c.enabled      = true;
            la.cfg         = c;
            la.overridden  = true;
            int maxe = 0;
            for (const auto & b : c.bands) {
                maxe = std::max(maxe, b.top_e);
            }
            if (experts < maxe) {
                experts = maxe;   // mask-slot budget must cover the widest band
            }
            t_last_experts.store(experts, std::memory_order_relaxed);
            fprintf(stderr, "moe: request override: liquid mode (index %s, %d band(s), topE up to %d)\n",
                    agrilla_moe_liquid_index_name(c.index), (int) c.bands.size(), maxe);
        } else if (want_static) {
            la.cfg.enabled = false;
            la.overridden  = true;
            // when the startup was liquid-only (no static expansion) the cparams
            // carry inert defaults (N=0, range 0..0, thr 0): fall back to the
            // documented defaults instead of inheriting them
            const bool startup_static_absent = agrilla_static_startup_state().experts <= 0;
            experts = r.experts;
            if (r.threshold >= 0.0f) {
                threshold = r.threshold;
            } else if (startup_static_absent && threshold <= 0.0f) {
                threshold = 0.8f;
            }
            if (r.layer_start >= 0) {
                layer_start = std::min(r.layer_start, n_layer - 1);
            } else if (startup_static_absent) {
                layer_start = 0;
            }
            if (r.layer_end >= 0) {
                layer_end = std::min(std::max(r.layer_end, layer_start), n_layer - 1);
            } else if (startup_static_absent) {
                layer_end = n_layer - 1;
            }
            t_last_experts.store(experts, std::memory_order_relaxed);
            fprintf(stderr, "moe: request override: static mode (N=%d, thr %.2f, layers %d..%d)\n",
                    experts, threshold, layer_start, layer_end);
        } else if (r.liquid == 0) {
            la.cfg.enabled = false;
            la.overridden  = true;
            fprintf(stderr, "moe: request override: liquid off\n");
        }
        if (!r.attn_filter.empty()) {
            agrilla_moe_ext_set_filter(r.attn_filter);
        }
    }

    if (r.reset || r.no_prefill >= 0) {
        agrilla_moe_ext_set_no_prefill(r.reset ? -1 : r.no_prefill);
    }

    t_req_applied.store(v, std::memory_order_release);
    return v;
}

const char * agrilla_moe_ext_mode_string() {
    auto & la = agrilla_liquid_active_state();
    std::lock_guard<std::mutex> lk(la.mtx);
    if (la.cfg.enabled) {
        return "liquid";
    }
    return t_last_experts.load(std::memory_order_relaxed) > 0 ? "static" : "off";
}

// --------------------------------------------------- prefill pause

namespace {
std::atomic<uint32_t> t_prefill_phase{0};    // 0 unknown, 1 prefill, 2 generation
std::atomic<int32_t>  t_no_prefill_env{0};   // env LLAMA_MOE_NO_PREFILL
std::atomic<int32_t>  t_no_prefill_req{-1};  // per-request: -1 keep, 0 off, 1 on
}

void agrilla_moe_ext_note_prefill(bool prefill) {
    t_prefill_phase.store(prefill ? 1 : 2, std::memory_order_release);
}

void agrilla_moe_ext_set_no_prefill(int state) {
    t_no_prefill_req.store(state, std::memory_order_relaxed);
}

bool agrilla_moe_ext_no_prefill() {
    const int req = t_no_prefill_req.load(std::memory_order_relaxed);
    if (req >= 0) {
        return req == 1;
    }
    return t_no_prefill_env.load(std::memory_order_relaxed) != 0;
}

bool agrilla_moe_expansion_paused() {
    if (!agrilla_moe_ext_no_prefill()) {
        return false;
    }
    // unknown phase (plain llama-cli, no server note): treat as generation
    return t_prefill_phase.load(std::memory_order_acquire) == 1;
}

const agrilla_loop_config & agrilla_moe_loop_cfg() {
    static const agrilla_loop_config c = [] {
        agrilla_loop_config c;
        if (!agrilla_env_on("LLAMA_MOE_LOOP")) {
            return c;
        }
        int n = 0;
        if (!agrilla_env_int("LLAMA_MOE_LOOP", n) || n < 1) {
            fprintf(stderr, "moe: layer looping: LLAMA_MOE_LOOP must be >= 1 -> feature off\n");
            return c;
        }
        c.enabled = true;
        c.max_rep = n;

        const char * layers_env = getenv("LLAMA_MOE_LOOP_LAYERS");
        const std::string layers = layers_env && *layers_env ? layers_env : "0--1";
        if (!agrilla_parse_layers(layers, c.layers)) {
            fprintf(stderr, "moe: layer looping: invalid LLAMA_MOE_LOOP_LAYERS '%s' -> all layers\n", layers.c_str());
            c.layers = { { 0, -1 } };
        }

        float t = 0.0f;
        if (agrilla_env_float("LLAMA_MOE_LOOP_T0", t) && t >= 0.0f && t <= 1.0f) {
            c.t0 = t;
        }
        if (agrilla_env_float("LLAMA_MOE_LOOP_TNEXT", t) && t >= 0.0f && t <= 1.0f) {
            c.t_next = t;
        } else {
            c.t_next = c.t0;
        }

        const char * idx_env = getenv("LLAMA_MOE_LOOP_INDEX");
        const std::string idx_name = idx_env ? agrilla_trim(idx_env) : "tail_rel";
        if (!agrilla_moe_liquid_parse_index(idx_name, c.index)) {
            fprintf(stderr, "moe: layer looping: unknown index '%s' -> tail_rel\n", idx_name.c_str());
            c.index = AGRILLA_LIQUID_TAIL_REL;
        }

        if (agrilla_env_float("LLAMA_MOE_LOOP_DECAY_END", t)) {
            if (t > 0.0f && t < 0.99f) {
                c.decay_end = t;
            } else {
                fprintf(stderr, "moe: layer looping: LLAMA_MOE_LOOP_DECAY_END must be in (0, 0.99) -> repetitions at full weight\n");
            }
        }
        return c;
    }();
    return c;
}

// ------------------------------------------------------------ liquid: bands

const agrilla_liquid_band * agrilla_moe_liquid_band_for(int il, int64_t k_native, int64_t n_expert) {
    const agrilla_liquid_config & c = agrilla_moe_liquid_cfg();
    if (!c.enabled || k_native < 1 || !agrilla_moe_expansion_layer_ok(il)) {
        return nullptr;
    }
    if (agrilla_moe_expansion_paused()) {
        return nullptr;   // prefill pause: native routing for this decode
    }
    const agrilla_liquid_band * hit = nullptr;
    for (const auto & b : c.bands) {
        if (il >= b.start && il <= b.end) {
            hit = &b;
            break;
        }
    }
    if (!hit) {
        return nullptr;
    }
    if (hit->top_e <= (int) k_native) {
        return nullptr;   // inert band: native routing
    }
    if (hit->top_e > (int) n_expert) {
        static thread_local bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "moe: liquid expansion: top_e %d above expert_count %lld (band %d..%d) -> clamped\n",
                    hit->top_e, (long long) n_expert, hit->start, hit->end);
        }
        static thread_local agrilla_liquid_band clamped;
        clamped = *hit;
        clamped.top_e = (int) n_expert;
        return &clamped;
    }
    return hit;
}

// ------------------------------------------------------------ liquid: graph

// ggml lays [1, n_max, n_tokens] out with the ranks of one token adjacent
// ([rank, token] matrix). The ranks first.. of every token are therefore a
// strided view [n, n_tokens] at no cost - get_rows would not do, it indexes the
// second axis
static ggml_tensor * agrilla_rank_rows(ggml_context * ctx0, ggml_tensor * m, int64_t n, int64_t n_tokens, int64_t first) {
    return ggml_view_2d(ctx0, m, n, n_tokens, m->nb[1], first * m->nb[0]);   // [n, n_tokens]: m[first + i, t]
}

// constant 1 with the shape of `like` (which may be a strided view: ggml_fill wants a contiguous tensor)
static ggml_tensor * agrilla_ones_like(ggml_context * ctx0, ggml_tensor * like) {
    return ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, like->ne[0], like->ne[1]), 1.0f);
}

// perplexity index at every candidate budget n = K .. n_max-1: [n_max-K, n_tokens]
// (row i = the check at budget K+i, for every token)
ggml_tensor * agrilla_moe_liquid_index_series(
        ggml_context * ctx0, ggml_tensor * weights, ggml_tensor * probs_full,
        int64_t k_native, int64_t n_max, agrilla_liquid_index index) {
    const int64_t n_tokens = weights->ne[2];
    const int64_t n_checks = n_max - k_native;   // checks at budgets K .. n_max-1
    GGML_ASSERT(n_checks >= 1);

    if ((index == AGRILLA_LIQUID_ENTROPY || index == AGRILLA_LIQUID_EFF) && probs_full == nullptr) {
        index = AGRILLA_LIQUID_TAIL_REL;   // no full distribution available
    }

    // [rank, token]; the selection may be shorter than n_max (the layer looping asks
    // the single check at budget K with the native top-K weights): the checks only
    // need the ranks up to K - 1 + n_checks
    const int64_t n_rows = weights->ne[1];
    GGML_ASSERT(k_native >= 1 && k_native - 1 + n_checks <= n_rows);
    ggml_tensor * w2 = ggml_reshape_2d(ctx0, weights, n_rows, n_tokens);

    if (index == AGRILLA_LIQUID_TAIL_REL || index == AGRILLA_LIQUID_TAIL) {
        // cum[j] = mass of ranks 0..j; at budget n the mass kept is cum[n-1] and the
        // last kept probability is w[n-1] (0-based), so the tail beyond the cut is 1 - cum[n-1]
        ggml_tensor * kept = agrilla_rank_rows(ctx0, ggml_cumsum(ctx0, w2), n_checks, n_tokens, k_native - 1);
        ggml_tensor * tail = ggml_sub(ctx0, agrilla_ones_like(ctx0, kept), kept);
        if (index == AGRILLA_LIQUID_TAIL) {
            return tail;
        }
        ggml_tensor * p_last = ggml_clamp(ctx0, agrilla_rank_rows(ctx0, w2, n_checks, n_tokens, k_native - 1),
                kAgrillaEps, INFINITY);
        return ggml_clamp(ctx0, ggml_div(ctx0, tail, p_last), 0.0f, 1.0f);
    }

    if (index == AGRILLA_LIQUID_KEPT_ENTROPY) {
        // entropy of the renormalized kept prefix divided by ln(n)
        ggml_tensor * pc  = ggml_clamp(ctx0, w2, kAgrillaEps, 1.0f);
        ggml_tensor * cln = agrilla_rank_rows(ctx0, ggml_cumsum(ctx0, ggml_mul(ctx0, pc, ggml_log(ctx0, pc))),
                n_checks, n_tokens, k_native - 1);
        ggml_tensor * s   = ggml_clamp(ctx0, agrilla_rank_rows(ctx0, ggml_cumsum(ctx0, w2), n_checks, n_tokens, k_native - 1),
                kAgrillaEps, INFINITY);
        ggml_tensor * h = ggml_sub(ctx0, ggml_log(ctx0, s), ggml_div(ctx0, cln, s));        // [checks, tokens]
        ggml_tensor * ln_n = ggml_reshape_2d(ctx0,                                         // [checks, 1] = ln(K .. n_max-1)
                ggml_log(ctx0, ggml_arange(ctx0, (float) k_native, (float) n_max, 1.0f)), n_checks, 1);
        return ggml_div(ctx0, h, ln_n);
    }

    // entropy / eff: functions of the FULL distribution, one value per token
    const int64_t n_expert = probs_full->ne[1];
    ggml_tensor * p2  = ggml_reshape_2d(ctx0, probs_full, n_expert, n_tokens);
    ggml_tensor * p   = ggml_clamp(ctx0, p2, kAgrillaEps, 1.0f);
    ggml_tensor * plp = ggml_sum_rows(ctx0, ggml_mul(ctx0, p, ggml_log(ctx0, p)));          // [1, tokens] = -H
    ggml_tensor * v   = ggml_scale(ctx0, plp, (float) (-1.0 / std::log((double) n_expert))); // [1, tokens] = H / ln(E)
    // the same value for every check: [checks, tokens]
    ggml_tensor * vr = ggml_reshape_2d(ctx0, ggml_repeat(ctx0, ggml_reshape_3d(ctx0, v, 1, 1, n_tokens),
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_checks, n_tokens)), n_checks, n_tokens);

    if (index == AGRILLA_LIQUID_ENTROPY) {
        return vr;
    }

    // eff: clip((exp(H) - n) / (E - n), 0, 1) with H = ln(E) * v  (v is already H / ln(E))
    ggml_tensor * perp = ggml_exp(ctx0, ggml_scale(ctx0, vr, (float) std::log((double) n_expert)));
    ggml_tensor * n_col = ggml_reshape_2d(ctx0, ggml_arange(ctx0, (float) k_native, (float) n_max, 1.0f), n_checks, 1);
    // E - n >= 1 always (n_max <= E), i.e. the max(1, E - n) of the reference is E - n
    ggml_tensor * denom = ggml_sub(ctx0, ggml_fill(ctx0, n_col, (float) n_expert), n_col);
    return ggml_clamp(ctx0, ggml_div(ctx0, ggml_sub(ctx0, perp, n_col), denom), 0.0f, 1.0f);
}

// kept experts per token [1, n_tokens] from the index series [n_max-K, n_tokens]:
// pass(i) = idx(i) > (perp_t if i == 0 else perp_next), kept = K + leading run of passes
ggml_tensor * agrilla_moe_liquid_ladder(
        ggml_context * ctx0, ggml_tensor * idx, float perp_t, float perp_next, int64_t k_native) {
    const int64_t n_checks = idx->ne[0];

    // i = 0 .. n_checks-1 as [checks, 1]; thresholds per check on the same shape
    ggml_tensor * i_col    = ggml_reshape_2d(ctx0, ggml_arange(ctx0, 0.0f, (float) n_checks, 1.0f), n_checks, 1);
    ggml_tensor * is_first = ggml_step(ctx0, ggml_sub(ctx0, ggml_fill(ctx0, i_col, 1.0f), i_col));   // step(1 - i): only i == 0
    ggml_tensor * thr = ggml_add(ctx0, ggml_fill(ctx0, i_col, perp_next),
            ggml_scale(ctx0, is_first, perp_t - perp_next));
    ggml_tensor * passed = ggml_step(ctx0, ggml_sub(ctx0, idx, thr));                            // [checks, tokens]

    // leading run of passes: active(i) = step(sum_{j<=i} pass(j) - i)
    ggml_tensor * cps    = ggml_cumsum(ctx0, passed);
    ggml_tensor * active = ggml_step(ctx0, ggml_sub(ctx0, cps, i_col));

    ggml_tensor * extra = ggml_sum_rows(ctx0, active);                                           // [1, tokens]
    return ggml_add(ctx0, extra, ggml_fill(ctx0, extra, (float) k_native));
}

ggml_tensor * agrilla_build_moe_liquid_weights(
        ggml_context * ctx0, ggml_tensor * weights, int64_t n_max, int64_t k_native,
        ggml_tensor * probs_full, int64_t n_expert, const agrilla_liquid_band & band,
        agrilla_liquid_index index, float decay_end, bool no_decay, bool renormalize,
        ggml_tensor ** sel_count) {
    const int64_t n_tokens = weights->ne[2];

    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(n_max > k_native);
    if (probs_full != nullptr) {
        GGML_ASSERT(probs_full->ne[1] == n_expert && probs_full->ne[2] == n_tokens);
    }

    // perplexity index at every candidate budget, then the ladder
    ggml_tensor * idx  = agrilla_moe_liquid_index_series(ctx0, weights, probs_full, k_native, n_max, index);
    ggml_tensor * kept = agrilla_moe_liquid_ladder(ctx0, idx, band.perp_t, band.perp_next, k_native);   // [1, tok]

    // rank indices j = 0..n_max-1 as [1, n_max, 1]
    ggml_tensor * ranks = ggml_reshape_3d(ctx0, ggml_arange(ctx0, 0.0f, (float) n_max, 1.0f), 1, n_max, 1);
    ggml_tensor * ones  = ggml_fill(ctx0, ranks, 1.0f);

    // fixed-N mask: keep = step(kept - j)  (ranks below the per-token kept count)
    // (ggml broadcasts the second operand over the first: materialize the per-token
    // count on the weights shape first, like the static post-pass does for its reference)
    ggml_tensor * kept3 = ggml_repeat(ctx0, ggml_reshape_3d(ctx0, kept, 1, 1, n_tokens), weights);   // [1, n_max, tok]
    ggml_tensor * keep  = ggml_step(ctx0, ggml_sub(ctx0, kept3, ranks));

    if (sel_count) {
        // sum of kept expert counts over all tokens: [N, T] -> [1, T] -> [1]
        ggml_tensor * cnt = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, keep, n_max, n_tokens));
        *sel_count = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, cnt, n_tokens, 1));
    }

    ggml_tensor * w = ggml_mul(ctx0, weights, keep);

    // expansion decay on the extra ranks (>= K): linear 0.99..D computed against the
    // band topE so a rank's factor does not jump when the adaptive cut moves
    if (!no_decay) {
        ggml_tensor * sel_k = ggml_step(ctx0, ggml_sub(ctx0,
                    ggml_add(ctx0, ranks, ggml_fill(ctx0, ranks, 0.5f)),
                    ggml_fill(ctx0, ranks, (float) k_native)));                            // [1, N, 1] step(j - K + 0.5)

        ggml_tensor * t = ggml_clamp(ctx0, ggml_scale(ctx0,
                    ggml_sub(ctx0, ranks, ggml_fill(ctx0, ranks, (float) k_native)),
                    n_max - k_native > 1 ? 1.0f / (float) (n_max - k_native - 1) : 0.0f),
                0.0f, 1.0f);                                                                // ramp position 0..1
        if (n_max - k_native == 1) {
            t = ggml_add(ctx0, t, ggml_scale(ctx0, sel_k, 0.5f));                           // single extra -> midpoint
        }

        ggml_tensor * fac = ggml_add(ctx0,
                ggml_mul(ctx0, sel_k, ggml_add(ctx0,
                        ggml_scale(ctx0, t, decay_end - 0.99f),
                        ggml_fill(ctx0, ranks, 0.99f))),
                ggml_sub(ctx0, ones, sel_k));                                               // sel_k*lerp + (1 - sel_k)

        w = ggml_mul(ctx0, w, ggml_repeat(ctx0, fac, weights));
    }

    // renormalize the kept weights to sum 1 per token (sum > 0 guaranteed: at
    // least the native K ranks are kept and the scores are positive)
    if (renormalize) {
        ggml_tensor * wsum = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, w, n_max, n_tokens));   // [1, tok]
        wsum = ggml_clamp(ctx0, wsum, 6.103515625e-5f, INFINITY);
        w = ggml_div(ctx0, w, ggml_repeat(ctx0, ggml_reshape_3d(ctx0, wsum, 1, 1, n_tokens), w));
    }

    return w;
}

// ---------------------------------------------------- looping: plumbing

bool agrilla_moe_loop_in_pass() {
    return t_agrilla_loop_depth > 0;
}

bool agrilla_moe_loop_listening() {
    return t_agrilla_loop_listen;
}

void agrilla_moe_ext_note_router(ggml_tensor * weights, ggml_tensor * probs, int64_t n_used, int il) {
    if (!t_agrilla_loop_listen) {
        return;
    }
    t_agrilla_moe_router_note = { weights, probs, n_used, il };
}

bool agrilla_moe_loop_layer(int il) {
    const agrilla_loop_config & c = agrilla_moe_loop_cfg();
    if (!c.enabled || !agrilla_moe_expansion_layer_ok(il)) {
        return false;
    }
    for (const auto & r : c.layers) {
        if (il >= r.first && (r.second < 0 || il <= r.second)) {
            return true;
        }
    }
    return false;
}

void agrilla_moe_loop_exit() {
    t_agrilla_loop_depth = 0;
    t_agrilla_loop_listen = false;
}

bool agrilla_moe_loop_unwrap_norm(ggml_tensor * cur, agrilla_moe_loop_input & out) {
    ggml_tensor * t = cur;
    const int64_t n_embd = cur->ne[0];

    if (t->op == GGML_OP_ADD && t->src[1] && t->src[1]->op == GGML_OP_NONE &&
            t->src[1]->ne[0] == n_embd && t->src[1]->ne[1] == 1 && t->src[0]) {
        out.mb = t->src[1];
        t = t->src[0];
    }
    if (t->op == GGML_OP_MUL && t->src[1] && t->src[1]->op == GGML_OP_NONE &&
            t->src[1]->ne[0] == n_embd && t->src[1]->ne[1] == 1 && t->src[0]) {
        out.mw = t->src[1];
        t = t->src[0];
    }
    if (t->op != GGML_OP_RMS_NORM || !t->src[0]) {
        return false;
    }
    if (t->src[0]->ne[0] != n_embd || t->src[0]->ne[1] != cur->ne[1]) {
        return false;
    }
    out.raw = t->src[0];
    return true;
}

bool agrilla_moe_loop_enter(
        int il, bool warmup, bool draft, bool weight_before_ffn, int n_expert_groups,
        const void * selected_experts_in, const void * probs_in, bool router_softmax,
        ggml_tensor * cur, agrilla_moe_loop_input & out) {
    if (t_agrilla_loop_depth > 0 || !agrilla_moe_loop_layer(il)) {
        return false;
    }
    if (agrilla_moe_expansion_paused()) {
        return false;   // prefill pause: no looping for this decode
    }
    if (warmup || !cur) {
        return false;
    }
    static bool warned_block = false;
    if (draft || weight_before_ffn || n_expert_groups > 1 || selected_experts_in != nullptr ||
            probs_in != nullptr || !router_softmax) {
        if (!warned_block) {
            warned_block = true;
            fprintf(stderr, "moe: layer looping: layer %d not looped (unsupported block: precomputed/custom router, grouped routing or draft graph)\n", il);
        }
        return false;
    }
    out = agrilla_moe_loop_input();
    if (!agrilla_moe_loop_unwrap_norm(cur, out)) {
        static bool warned_norm = false;
        if (!warned_norm) {
            warned_norm = true;
            fprintf(stderr, "moe: layer looping: layer %d not looped (the expert-block input is not norm(residual))\n", il);
        }
        return false;
    }
    t_agrilla_loop_depth   = 1;
    t_agrilla_loop_listen  = true;
    t_agrilla_moe_router_note = agrilla_moe_router_note();
    return true;
}

float agrilla_moe_loop_alpha(const agrilla_loop_config & lc, int rep) {
    if (lc.decay_end <= 0.0f) {
        return 1.0f;
    }
    if (lc.max_rep <= 1) {
        return 0.99f + 0.5f * (lc.decay_end - 0.99f);
    }
    const float t = (float) (rep - 1) / (float) (lc.max_rep - 1);
    return 0.99f + t * (lc.decay_end - 0.99f);
}

ggml_tensor * agrilla_moe_loop_pass_flag(ggml_context * ctx0, ggml_tensor * like, float threshold, agrilla_liquid_index index) {
    const int64_t n_tokens = like->ne[1];
    const agrilla_moe_router_note & n = t_agrilla_moe_router_note;

    ggml_tensor * shape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_tokens);           // [1, tok]
    if (!n.weights || n.weights->ne[2] != n_tokens || n.weights->ne[1] < 1) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            fprintf(stderr, "moe: layer looping: router distribution not available -> every token takes all the turns\n");
        }
        return ggml_fill(ctx0, shape, 1.0f);
    }

    const int64_t k = n.weights->ne[1];
    // single check (budget = native K): the series is already [1, n_tokens]
    ggml_tensor * idx = agrilla_moe_liquid_index_series(ctx0, n.weights, n.probs, k, k + 1, index);
    return ggml_step(ctx0, ggml_sub(ctx0, idx, ggml_fill(ctx0, idx, threshold)));   // perplexity > threshold
}

// ------------------------------------------------- stats: loop turns/token

namespace {

struct agrilla_loop_stat {
    ggml_tensor * turns    = nullptr;   // scalar [1]: sum of the active turns over the tokens
    int64_t      n_tokens  = 0;
    const void * owner     = nullptr;   // graph result that built the tensor
};

std::map<int, agrilla_loop_stat> g_agrilla_loop_stats;
std::vector<double>               g_agrilla_loop_acc;
std::vector<double>               g_agrilla_loop_tok;
uint64_t                          g_agrilla_loop_tokens = 0;

} // namespace

void agrilla_moe_loop_note_turns(int il, ggml_tensor * turns, int64_t n_tokens, const void * owner) {
    g_agrilla_loop_stats[il] = { turns, n_tokens, owner };
}

ggml_tensor * agrilla_moe_loop_turns_tensor(int il) {
    const auto it = g_agrilla_loop_stats.find(il);
    return it == g_agrilla_loop_stats.end() ? nullptr : it->second.turns;
}

void agrilla_moe_loop_listen_for_test(bool on) {
    t_agrilla_loop_listen = on;
}

void agrilla_moe_loop_readback(int64_t n_tokens, uint32_t stats_every, const void * owner) {
    if (stats_every == 0 || g_agrilla_loop_stats.empty()) {
        return;
    }
    const agrilla_loop_config & lc = agrilla_moe_loop_cfg();

    size_t n_layers = 0;
    for (const auto & kv : g_agrilla_loop_stats) {
        n_layers = std::max<size_t>(n_layers, (size_t) kv.first + 1);
    }
    if (g_agrilla_loop_acc.size() < n_layers) {
        g_agrilla_loop_acc.resize(n_layers, 0.0);
        g_agrilla_loop_tok.resize(n_layers, 0.0);
    }

    // only the tensors of the graph result that has just been computed are read
    int n_valid = 0;
    for (const auto & kv : g_agrilla_loop_stats) {
        const int il = kv.first;
        const agrilla_loop_stat & st = kv.second;
        if (st.owner != owner || !st.turns || !st.turns->buffer) {
            continue;
        }
        float cnt = 0.0f;
        ggml_backend_tensor_get(st.turns, &cnt, 0, sizeof(cnt));
        if (!(cnt >= 0.0f && cnt <= (float) st.n_tokens * (float) lc.max_rep + 0.5f)) {
            continue;   // not computed in this graph topology
        }
        g_agrilla_loop_acc[il] += cnt;
        g_agrilla_loop_tok[il] += st.n_tokens;
        n_valid++;
    }
    if (n_valid == 0) {
        return;
    }

    g_agrilla_loop_tokens += (uint64_t) n_tokens;
    if (g_agrilla_loop_tokens < stats_every) {
        return;
    }

    char buf[64];
    std::string line = "moe: loop turns/token avg over " + std::to_string(g_agrilla_loop_tokens) + " tokens:";
    double sum = 0.0;
    int nl = 0;
    for (size_t il = 0; il < g_agrilla_loop_acc.size(); ++il) {
        if (g_agrilla_loop_tok[il] == 0.0) {
            continue;
        }
        const double avg = g_agrilla_loop_acc[il] / g_agrilla_loop_tok[il];
        sum += avg;
        nl++;
        snprintf(buf, sizeof buf, " L%zu:%.2f", il, avg);
        line += buf;
    }
    if (nl == 0) {
        g_agrilla_loop_tokens = 0;
        return;
    }
    snprintf(buf, sizeof buf, " | mean %.2f\n", sum / nl);
    line += buf;
    // stderr, like the fork's own moe: lines (the common log system hides them)
    fputs(line.c_str(), stderr);

    std::fill(g_agrilla_loop_acc.begin(), g_agrilla_loop_acc.end(), 0.0);
    std::fill(g_agrilla_loop_tok.begin(), g_agrilla_loop_tok.end(), 0.0);
    g_agrilla_loop_tokens = 0;
}

// ------------------------------------------------- setup / stats / reserve

static int agrilla_stats_interval() {
    const char * env = getenv("LLAMA_MOE_EXPERT_STATS_EVERY");
    if (env && *env) {
        const long v = strtol(env, nullptr, 10);
        return v > 0 ? (int) v : 0;
    }
    return 128;
}

namespace {
double  g_agrilla_ept_mean   = 0.0;
double  g_agrilla_ept_sum    = 0.0;   // sum of per-layer kept-expert averages
int     g_agrilla_ept_nl     = 0;     // expanded layers that reported
double  g_agrilla_ppe_b      = 0.0;   // routed-expert weights per expert per layer, billions
int32_t g_agrilla_k_native   = 0;
}

void agrilla_moe_ext_note_ept(double ept) {
    g_agrilla_ept_mean = ept;
}

double agrilla_moe_ext_current_ept() {
    return g_agrilla_ept_mean;
}

void agrilla_moe_ext_note_model_dims(int n_embd, int n_ff_exp) {
    g_agrilla_ppe_b = 3.0 * n_embd * n_ff_exp / 1e9;
}

void agrilla_moe_ext_note_ept_detail(double sum_kept, int nl_layers) {
    g_agrilla_ept_sum = sum_kept;
    g_agrilla_ept_nl  = nl_layers;
}

double agrilla_moe_ext_params_per_token_billions() {
    if (g_agrilla_ept_nl <= 0 || g_agrilla_ppe_b <= 0.0) {
        return 0.0;
    }
    double base = 3.0;
    if (const char * env = getenv("AGRILLA_BASE_PARAMS_B")) {
        const double v = strtod(env, nullptr);
        if (v > 0.0) {
            base = v;
        }
    }
    const double extra = g_agrilla_ept_sum - (double) g_agrilla_ept_nl * g_agrilla_k_native;
    return base + extra * g_agrilla_ppe_b;
}

int agrilla_moe_ext_setup(int n_layer, int n_expert, int k_native,
        const uint32_t * recr_flags, int recr_n) {
    int stats = -1;

    g_agrilla_k_native = k_native;
    if (const char * env = getenv("LLAMA_MOE_NO_PREFILL")) {
        const bool on = *env && !agrilla_eqi(env, "0") && !agrilla_eqi(env, "false") && !agrilla_eqi(env, "off");
        t_no_prefill_env.store(on ? 1 : 0, std::memory_order_relaxed);
    }

    // attention-type filter (--moe-attn-filter): take the per-layer flags of the
    // fork hparams (hybrid architectures only; nullptr = not available/inert).
    // the flags are stored even when the startup filter is "all", so a
    // per-request filter change can still be honored
    {
        agrilla_attn_filter_state & s = agrilla_attn_filter_state_mutable();
        if (recr_flags && recr_n > 0) {
            s.recr.assign(recr_flags, recr_flags + std::min(recr_n, n_layer));
        }
        if (s.mode != AGRILLA_ATTN_ALL) {
            if (!s.recr.empty()) {
                s.valid = true;
                int n_linear = 0;
                for (uint8_t f : s.recr) {
                    n_linear += f ? 1 : 0;
                }
                fprintf(stderr, "moe: attention filter: %s-attention layers only (%d full, %d linear of %d)\n",
                        s.mode == AGRILLA_ATTN_FULL ? "full" : "linear",
                        (int) s.recr.size() - n_linear, n_linear, (int) s.recr.size());
            } else {
                fprintf(stderr, "moe: attention filter: model without per-layer attention types (non-hybrid) -> filter ignored\n");
            }
        }
        // startup filter spec, for the per-request moe_reset
        {
            auto & st = agrilla_static_startup_state();
            std::lock_guard<std::mutex> lk(agrilla_req_mtx());
            st.filter = s.mode == AGRILLA_ATTN_FULL ? "full" :
                        s.mode == AGRILLA_ATTN_LINEAR ? "linear" : "all";
        }
    }

    const agrilla_liquid_config & lc = agrilla_moe_liquid_cfg();
    if (lc.enabled) {
        stats = agrilla_stats_interval();
        fprintf(stderr, "moe: liquid expansion: perplexity-driven expert budget per token (index %s; native top-%d of %d experts)\n",
                agrilla_moe_liquid_index_name(lc.index), k_native, n_expert);
        for (const auto & b : lc.bands) {
            if (b.end >= n_layer) {
                fprintf(stderr, "moe: liquid expansion: band %d..%d beyond the last layer (%d): layers outside are ignored\n",
                        b.start, b.end, n_layer - 1);
            }
            fprintf(stderr, "moe: liquid band %d..%d: first check %.2f -> next %.2f, topE %d%s\n",
                    b.start, std::min(b.end, n_layer - 1), b.perp_t, b.perp_next, b.top_e,
                    b.top_e <= k_native ? " (inert: topE <= native K)" : (b.top_e > n_expert ? " (clamped to expert_count)" : ""));
        }
        if (lc.no_decay) {
            fprintf(stderr, "moe: liquid expansion: extra experts at full influence, decay disabled\n");
        } else {
            fprintf(stderr, "moe: liquid expansion: extra ranks get linear influence decay 0.99..%.2f against the band topE\n",
                    lc.decay_end);
        }
        if (lc.renorm == 1) {
            fprintf(stderr, "moe: liquid expansion: kept-weight renormalization: always\n");
        } else if (lc.renorm == 2) {
            fprintf(stderr, "moe: liquid expansion: kept-weight renormalization: never (raw decayed score scale kept)\n");
        }
    }

    const agrilla_loop_config & oc = agrilla_moe_loop_cfg();
    if (oc.enabled) {
        if (stats < 0) {
            stats = agrilla_stats_interval();
        }
        std::string layers;
        for (const auto & r : oc.layers) {
            if (!layers.empty()) {
                layers += ",";
            }
            if (r.second < 0 || r.second >= n_layer) {
                layers += std::to_string(r.first) + ".." + std::to_string(n_layer - 1);
                if (r.second >= n_layer) {
                    fprintf(stderr, "moe: layer looping: layer range up to %d beyond the last layer (%d): clamped\n",
                            r.second, n_layer - 1);
                }
            } else {
                layers += std::to_string(r.first) + ".." + std::to_string(r.second);
            }
        }
        fprintf(stderr, "moe: layer looping: layers %s, up to %d repetition(s) of the expert block (native routing)\n",
                layers.c_str(), oc.max_rep);
        fprintf(stderr, "moe: layer looping: turns from the router perplexity (%s): repeat while > %.2f (first turn), > %.2f (next turns)\n",
                agrilla_moe_liquid_index_name(oc.index), oc.t0, oc.t_next);
        if (oc.decay_end > 0.0f) {
            fprintf(stderr, "moe: layer looping: repetitions at linear influence decay 0.99..%.2f\n", oc.decay_end);
        } else {
            fprintf(stderr, "moe: layer looping: repetitions at full weight\n");
        }
    }

    return stats;
}

void agrilla_moe_liquid_stats_bounds(int il, int k_native, float & min_k, float & max_n) {
    const agrilla_liquid_config & c = agrilla_moe_liquid_cfg();
    if (!c.enabled) {
        return;
    }
    for (const auto & b : c.bands) {
        if (il >= b.start && il <= b.end) {
            if (b.top_e > (int) k_native) {
                min_k = (float) k_native;
                max_n = (float) b.top_e;
            }
            return;
        }
    }
}

uint32_t agrilla_moe_extra_nodes(int n_layer) {
    uint32_t res = 0;
    if (agrilla_moe_liquid_cfg().enabled) {
        // index series + ladder + mask/decay/renorm chain
        res += 80u * (uint32_t) n_layer;
    }
    const agrilla_loop_config & oc = agrilla_moe_loop_cfg();
    if (oc.enabled) {
        int n_loop = 0;
        for (int il = 0; il < n_layer; ++il) {
            if (agrilla_moe_loop_layer(il)) {
                n_loop++;
            }
        }
        // each repetition is a whole expert-block pass plus its perplexity/turn plumbing
        res += (uint32_t) n_loop * (uint32_t) oc.max_rep * 260u;
    }
    return res;
}

} // namespace agrilla
