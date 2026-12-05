#pragma once

// AgrillaMoE — MoE routing extensions for the llama.cpp "moe-expansion" fork.
//
//   * liquid expansion : perplexity-driven dynamic expert budget (port of the
//                       AgrimlxO docs/moe-liquid-expansion.md semantics)
//   * layer looping    : re-run the expert block of a layer; the number of turns
//                       is decided by the perplexity of the router (same index
//                       and ladder as the liquid expansion, up to N max)
//
// The fork is not modified in place: cmake/AgrillaForkOverlay.cmake copies it
// into the build tree and applies anchored edits that call into this module
// (src/llama-graph.cpp build_moe_ffn, src/llama-context.cpp setup/stats/
// graph reserve). Configuration travels through environment variables set by
// agrillamoe (src/main.cpp), like the fork's own LLAMA_MOE_* switches.

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace agrilla {

// ------------------------------------------------------------ perplexity index
//
// All indices are functions of the candidate budget n and live in [0, 1]:
// 0 = "the selected experts are clearly the best ones", higher = indecision.

enum agrilla_liquid_index {
    AGRILLA_LIQUID_TAIL_REL = 0,     // clip(tail(n) / p(rank n), 0, 1)   (default)
    AGRILLA_LIQUID_TAIL,             // tail(n)
    AGRILLA_LIQUID_ENTROPY,          // H(full router) / ln(E)           (cut-independent)
    AGRILLA_LIQUID_KEPT_ENTROPY,     // H(renorm top-n) / ln(n)
    AGRILLA_LIQUID_EFF,              // clip((exp(H) - n) / (E - n), 0, 1)
};

inline constexpr int AGRILLA_LIQUID_N_INDEX = 5;

inline const char * agrilla_moe_liquid_index_name(agrilla_liquid_index idx) {
    switch (idx) {
        case AGRILLA_LIQUID_TAIL_REL:     return "tail_rel";
        case AGRILLA_LIQUID_TAIL:         return "tail";
        case AGRILLA_LIQUID_ENTROPY:      return "entropy";
        case AGRILLA_LIQUID_KEPT_ENTROPY: return "kept_entropy";
        case AGRILLA_LIQUID_EFF:          return "eff";
    }
    return "?";
}

inline bool agrilla_moe_liquid_parse_index(const std::string & name, agrilla_liquid_index & out) {
    for (int i = 0; i < AGRILLA_LIQUID_N_INDEX; ++i) {
        if (name == agrilla_moe_liquid_index_name((agrilla_liquid_index) i)) {
            out = (agrilla_liquid_index) i;
            return true;
        }
    }
    return false;
}

// ------------------------------------------------------------------ config

// one layer band of the liquid rules (inclusive 0-based layer range)
struct agrilla_liquid_band {
    int   start     = 0;
    int   end       = 0;
    float perp_t    = 0.8f;   // threshold of the FIRST check (budget = native K)
    float perp_next = 0.7f;   // threshold of the subsequent checks
    int   top_e     = 0;      // max routed experts of the band (fixed-N mask slots)
};

struct agrilla_liquid_config {
    bool                 enabled = false;
    agrilla_liquid_index index   = AGRILLA_LIQUID_TAIL_REL;
    std::vector<agrilla_liquid_band> bands;
    float  decay_end  = 0.5f;   // influence of the last extra rank (linear 0.99..D)
    bool   no_decay   = false;  // extra ranks at full influence
    int    renorm     = 0;      // kept-weight renormalization: 0 auto, 1 always, 2 never
};

struct agrilla_loop_config {
    bool  enabled     = false;
    int   max_rep     = 0;      // N: max repetitions of the expert block per looped layer
    std::vector<std::pair<int, int>> layers;   // inclusive 0-based layer ranges
    float t0          = 0.5f;   // router perplexity above which the layer is repeated (first turn)
    float t_next      = 0.5f;   // threshold of the following turns
    agrilla_liquid_index index = AGRILLA_LIQUID_TAIL_REL;
    float decay_end   = 0.0f;   // 0 = repetitions at full weight; else linear 0.99..D
};

// startup configuration, parsed once from the environment (LLAMA_MOE_LIQUID*,
// LLAMA_MOE_LOOP*); a per-request override (see below) swaps the active copy
const agrilla_liquid_config & agrilla_moe_liquid_cfg();
const agrilla_loop_config   & agrilla_moe_loop_cfg();

// ------------------------------------------------ per-request override (API)
//
// The server can switch the expansion configuration per request with the
// "moe_*" body fields of /v1/chat/completions (see the fork edit in
// server-common.cpp). The override is process-wide: the request installs it
// and llama_context::decode applies it to the cparams / liquid config before
// the next graph build. With concurrent slots the last installed override
// wins (the fields are meant for interactive single-client use).

struct agrilla_moe_request {
    bool   present = false;   // any moe_* field seen in the request body
    bool   reset   = false;   // true -> revert everything to the startup config
    bool   off     = false;   // true -> expansion off entirely (stock top-K)
    int    experts        = -1;    // static budget N (>= 2; also the liquid mask floor)
    float  threshold      = -1.0f; // static keep threshold (< 0 = keep startup)
    int    layer_start    = -1;    // static layer range, absolute 0-based index
    int    layer_end      = -1;
    int    liquid         = -1;    // 1 = liquid mode, 0 = static mode, -1 = keep/decide
    std::string liquid_rules;      // "S-E:T0:Tn:topE,..." ("" = keep startup bands)
    std::string liquid_index;      // tail_rel | tail | entropy | kept_entropy | eff
    std::string attn_filter;       // all | full | linear ("" = keep startup filter)
    int    no_prefill     = -1;    // 1 = pause expansion during prefill, 0 = on, -1 keep
};

// install the request override; thread-safe, returns the new version
uint64_t agrilla_moe_ext_set_request(const agrilla_moe_request & req);

// startup values of the static expansion and of the attention filter, noted
// by the fork at context init (used by moe_reset)
void agrilla_moe_ext_note_startup_static(int32_t experts, float threshold,
        int32_t layer_start, int32_t layer_end);

// called at the top of llama_context::decode (fork edit): when a new override
// is pending, resolve it against the model (layer clamps, mask budget), swap
// the liquid config / attention filter and rewrite the cparams fields in place
uint64_t agrilla_moe_ext_apply_request(int n_layer,
        int32_t & experts, float & threshold, int32_t & layer_start, int32_t & layer_end);

// current expansion mode for the timings payload: "off", "static" or "liquid"
const char * agrilla_moe_ext_mode_string();

// ------------------------------------------------ prefill pause (--moe-no-prefill)
//
// When enabled (env LLAMA_MOE_NO_PREFILL, or the per-request moe_no_prefill
// field) the expansion pauses while a decode batch processes only prompt
// tokens: the prefill runs with the native top-K routing and the expansion
// applies to generation only. The phase note comes from the patched server
// (batch made only of prompt-processing slots); batches it cannot classify
// fall back to generation.

// phase note for the current decode: true = prompt-only batch (prefill)
void agrilla_moe_ext_note_prefill(bool prefill);

// effective option: env LLAMA_MOE_NO_PREFILL or the per-request override
void agrilla_moe_ext_set_no_prefill(int state);   // -1 keep, 0 off, 1 on
bool agrilla_moe_ext_no_prefill();

// true when the expansion has to pause for the decode in progress
bool agrilla_moe_expansion_paused();

// ------------------------------------------------------------ liquid: bands

// band of a layer, or nullptr when the liquid path does not apply to it
// (feature off, layer outside every band, inert band top_e == K)
const agrilla_liquid_band * agrilla_moe_liquid_band_for(int il, int64_t k_native, int64_t n_expert);

// ------------------------------------------------------------ liquid: graph
//
//   weights     [1, n_max, n_tokens] router probabilities in rank order (top-n_max)
//   probs_full  [1, n_expert, n_tokens] full softmax distribution (entropy/eff only)
//   sel_count   out: scalar [1] sum over the tokens of the kept-expert counts
//
// index series: [n_max-K, n_tokens] (row i = the check at the candidate budget
// K+i, for every token)

ggml_tensor * agrilla_moe_liquid_index_series(
        ggml_context * ctx0, ggml_tensor * weights, ggml_tensor * probs_full,
        int64_t k_native, int64_t n_max, agrilla_liquid_index index);

ggml_tensor * agrilla_moe_liquid_ladder(
        ggml_context * ctx0, ggml_tensor * idx, float perp_t, float perp_next,
        int64_t k_native);                                                      // [1, n_tokens] kept experts

ggml_tensor * agrilla_build_moe_liquid_weights(
        ggml_context * ctx0, ggml_tensor * weights, int64_t n_max, int64_t k_native,
        ggml_tensor * probs_full, int64_t n_expert, const agrilla_liquid_band & band,
        agrilla_liquid_index index, float decay_end, bool no_decay, bool renormalize,
        ggml_tensor ** sel_count);                                              // [1, n_max, n_tokens]

// ------------------------------------------------- looping: in-pass plumbing

struct agrilla_moe_loop_input {
    ggml_tensor * raw = nullptr;   // residual state entering the block (pre-norm)
    ggml_tensor * mw  = nullptr;   // norm weight (optional)
    ggml_tensor * mb  = nullptr;   // norm bias (optional)
};

// router distribution of the expert-block pass that was just built: set by the
// edited fork right after the top-K gather, read by the loop wrapper
struct agrilla_moe_router_note {
    ggml_tensor * weights = nullptr;   // [1, n_used, n_tokens] rank-ordered router probabilities
    ggml_tensor * probs   = nullptr;   // [1, n_expert, n_tokens] full softmax
    int64_t      n_used   = 0;
    int          il       = -1;
};

extern thread_local agrilla_moe_router_note t_agrilla_moe_router_note;

bool     agrilla_moe_loop_in_pass();     // inside a repetition of a looped layer
bool     agrilla_moe_loop_listening();   // the loop wrapper is waiting for the router note
void     agrilla_moe_ext_note_router(ggml_tensor * weights, ggml_tensor * probs, int64_t n_used, int il);
bool     agrilla_moe_loop_layer(int il);
void     agrilla_moe_loop_exit();

// true when the block of layer `il` has to be looped (and marks the pass as "in loop")
bool agrilla_moe_loop_enter(
        int il, bool warmup, bool draft, bool weight_before_ffn, int n_expert_groups,
        const void * selected_experts_in, const void * probs_in, bool router_softmax,
        ggml_tensor * cur, agrilla_moe_loop_input & out);

// the block input is build_norm(raw) [* weight] [+ bias]: recover the residual state
bool agrilla_moe_loop_unwrap_norm(ggml_tensor * cur, agrilla_moe_loop_input & out);

// stats tensor of a looped layer (scalar sum of the active turns), or nullptr
ggml_tensor * agrilla_moe_loop_turns_tensor(int il);

// tests only: take the router notes without going through agrilla_moe_loop_enter
void agrilla_moe_loop_listen_for_test(bool on);

// per-token flag [1, n_tokens]: router perplexity of the last built pass > threshold
ggml_tensor * agrilla_moe_loop_pass_flag(ggml_context * ctx0, ggml_tensor * like, float threshold, agrilla_liquid_index index);

// influence factor of the i-th repetition (1-based)
float agrilla_moe_loop_alpha(const agrilla_loop_config & lc, int rep);

// stats: scalar "sum of active turns over the tokens" of a layer, read back after the compute
void agrilla_moe_loop_note_turns(int il, ggml_tensor * turns, int64_t n_tokens, const void * owner);

// ------------------------------------------------- setup / stats / reserve

// banner on stderr; returns the experts/token stats interval to use when one of
// the two features is active (env LLAMA_MOE_EXPERT_STATS_EVERY, default 128), -1 otherwise
// recr_flags: per-layer recurrent/linear-attention flags (1 = linear, 0 = full
// attention), fork hparams.is_recr_impl; nullptr when the architecture carries no
// such info (non-hybrid models: the attention-type filter is inert)
int agrilla_moe_ext_setup(int n_layer, int n_expert, int k_native,
        const uint32_t * recr_flags, int recr_n);

// attention-type filter of the expansion (--moe-attn-filter full|linear|all,
// env LLAMA_MOE_ATTN_FILTER): false when layer `il` is excluded by the filter.
// Applies to the static expansion, the liquid bands and the looping layers.
bool agrilla_moe_expansion_layer_ok(int il);

// experts/token stats bounds of a liquid layer (min/max kept experts per token)
void agrilla_moe_liquid_stats_bounds(int il, int k_native, float & min_k, float & max_n);

// extra graph nodes to reserve for the features (looping adds whole block passes)
uint32_t agrilla_moe_extra_nodes(int n_layer);

// running mean of active experts per token over all expanded layers (expansion
// stats enabled): updated each stats window, 0 before the first window
void  agrilla_moe_ext_note_ept(double ept);
double agrilla_moe_ext_current_ept();

// model dims for the params/token estimate: the routed-expert FFN is
// gate+up+down = 3 * n_embd * n_ff_exp weights per expert and layer
void   agrilla_moe_ext_note_model_dims(int n_embd, int n_ff_exp);

// detailed note from the fork stats window: sum of the per-layer kept-expert
// averages over the expanded layers and how many layers reported
void   agrilla_moe_ext_note_ept_detail(double sum_kept, int nl_layers);

// active parameters per token in billions over the WHOLE model:
//   base (env AGRILLA_BASE_PARAMS_B, default 3.0 = Qwen4-35B-A3B)
//   + (sum_kept - nl_layers * k_native) * (3 * n_embd * n_ff_exp) / 1e9
// i.e. the stock top-K accounts for the base figure and only the extra kept
// experts of the expanded layers add parameters. 0.0 without stats.
double agrilla_moe_ext_params_per_token_billions();

// after the compute: accumulate and print the loop turns/token line
void agrilla_moe_loop_readback(int64_t n_tokens, uint32_t stats_every, const void * owner);

} // namespace agrilla
