#pragma once

// AgrillaMoE — layer looping wrapper (configuration and plumbing live in
// agrilla-moe-ext.h/.cpp).
//
// The expert block of a layer is re-run up to N times:
//
//   y0     = block(x)                     stock pass, untouched
//   flag0  = perplexity(router of y0) > T0            per token
//   x_i    = norm(raw + y0 + ... + contrib_{i-1})     residual state left so far
//   y_i    = block(x_i)
//   contrib_i = alpha_i * y_i * flag_{i-1}
//   flag_i = flag_{i-1} * (perplexity(router of y_i) > Tn)   leading run of turns
//   return   y0 + sum_i contrib_i          the caller adds it to the residual
//
// The graph is static, so every repetition is always computed (compute scales
// with N, like the liquid expansion scales with the band topE); the per-token
// flag only gates the contribution.

#include "agrilla-moe-ext.h"

namespace agrilla {

template <class F_ONCE, class F_NORM>
ggml_tensor * agrilla_moe_loop_run_cfg(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        int            il,
        ggml_tensor  * cur,
        const agrilla_moe_loop_input & in,
        const agrilla_loop_config   & lc,
        const void   * owner,
        F_ONCE      && once,
        F_NORM      && renorm) {
    // pass 0: the untouched stock block
    ggml_tensor * total = once(cur);
    if (lc.max_rep <= 0) {
        return total;
    }

    const int64_t n_embd   = total->ne[0];
    const int64_t n_tokens = total->ne[1];

    // first turn: repeat the layer where the router of the stock pass is undecided
    ggml_tensor * active = agrilla_moe_loop_pass_flag(ctx0, cur, lc.t0, lc.index);   // [1, tok]
    ggml_tensor * turns  = nullptr;

    for (int rep = 1; rep <= lc.max_rep; ++rep) {
        // the repetition sees the residual state left by the previous passes
        ggml_tensor * x  = renorm(ggml_add(ctx0, in.raw, total));
        ggml_tensor * yi = once(x);

        // next turn from the router of this pass (the note describes the pass just built)
        ggml_tensor * next = rep < lc.max_rep ? agrilla_moe_loop_pass_flag(ctx0, cur, lc.t_next, lc.index) : nullptr;

        ggml_tensor * contrib = yi;
        const float alpha = agrilla_moe_loop_alpha(lc, rep);
        if (alpha != 1.0f) {
            contrib = ggml_scale(ctx0, contrib, alpha);
        }
        // per-token gate: tokens whose router was decided keep the stock output
        contrib = ggml_reshape_2d(ctx0, ggml_mul(ctx0,
                ggml_reshape_3d(ctx0, contrib, n_embd, 1, n_tokens),
                ggml_reshape_3d(ctx0, active, 1, 1, n_tokens)), n_embd, n_tokens);

        total = ggml_add(ctx0, total, contrib);
        turns = turns ? ggml_add(ctx0, turns, active) : active;
        active = next;
    }

    if (gf && turns) {
        // stats: sum over the tokens of the active turns (read back by llama-context)
        // [1, n_tokens] -> [n_tokens, 1] -> [1]: sum_rows reduces the first axis
        ggml_tensor * tsum = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, turns, n_tokens, 1));
        ggml_set_output(tsum);
        ggml_build_forward_expand(gf, tsum);
        agrilla_moe_loop_note_turns(il, tsum, n_tokens, owner);
    }

    return total;
}

// same, with the configuration coming from the environment
template <class F_ONCE, class F_NORM>
ggml_tensor * agrilla_moe_loop_run(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        int            il,
        const void   * owner,
        ggml_tensor  * cur,
        const agrilla_moe_loop_input & in,
        F_ONCE      && once,
        F_NORM      && renorm) {
    return agrilla_moe_loop_run_cfg(ctx0, gf, il, cur, in, agrilla_moe_loop_cfg(), owner, once, renorm);
}

} // namespace agrilla
