// AgrillaMoE — unit test of moe-ext/ (CPU backend, no model needed).
//
//  * golden cases of the liquid ladder / post-pass (the hand-derived values of
//    AgrimlxO tests/test_moe_liquid.py)
//  * all five perplexity indices against a scalar (double) reference
//  * the layer-loop wrapper with driven routers: 0, 1 and 2 turns on three tokens
//  * configuration parsing (bands / layers) from the environment
//
// Exit code 0 = all passed.

#include "agrilla-moe-ext.h"
#include "agrilla-moe-loop.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace agrilla;

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, ...) do {                                                   \
        if (cond) {                                                             \
            ++g_pass;                                                           \
        } else {                                                                \
            ++g_fail;                                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                \
            fprintf(stderr, __VA_ARGS__);                                       \
            fprintf(stderr, "\n");                                              \
        }                                                                       \
    } while (0)

static ggml_context * g_ctx = nullptr;

static ggml_tensor * t3(const std::vector<float> & data, int64_t ne0, int64_t ne1, int64_t ne2) {
    ggml_tensor * t = ggml_new_tensor_3d(g_ctx, GGML_TYPE_F32, ne0, ne1, ne2);
    memcpy(t->data, data.data(), data.size() * sizeof(float));
    return t;
}

static ggml_tensor * t2(const std::vector<float> & data, int64_t ne0, int64_t ne1) {
    ggml_tensor * t = ggml_new_tensor_2d(g_ctx, GGML_TYPE_F32, ne0, ne1);
    memcpy(t->data, data.data(), data.size() * sizeof(float));
    return t;
}

// compute `t` (CPU) and return its elements (row-major, as ggml lays them out)
static std::vector<float> run(ggml_tensor * t, ggml_cgraph * gf = nullptr) {
    ggml_cgraph * own = nullptr;
    if (!gf) {
        own = ggml_new_graph_custom(g_ctx, 8192, false);
        gf = own;
    }
    ggml_build_forward_expand(gf, t);
    ggml_graph_compute_with_ctx(g_ctx, gf, 2);
    const size_t n = (size_t) ggml_nelements(t);
    std::vector<float> out(n);
    memcpy(out.data(), t->data, n * sizeof(float));
    return out;
}

static bool close(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

// ------------------------------------------------------- scalar reference

static constexpr double kEps = 1e-12;

// w: rank-ordered prefix of a distribution summing to 1; p: the full distribution
static double ref_index(int index, const std::vector<double> & w, const std::vector<double> & p, int64_t n) {
    double kept = 0.0;
    for (int64_t j = 0; j < n; ++j) kept += w[j];
    const double tail = 1.0 - kept;
    switch (index) {
        case AGRILLA_LIQUID_TAIL_REL: {
            const double r = tail / std::max(w[n - 1], kEps);
            return std::min(1.0, std::max(0.0, r));
        }
        case AGRILLA_LIQUID_TAIL:
            return tail;
        case AGRILLA_LIQUID_ENTROPY: {
            double h = 0.0;
            for (double v : p) { const double q = std::min(1.0, std::max(v, kEps)); h -= q * std::log(q); }
            return h / std::log((double) p.size());
        }
        case AGRILLA_LIQUID_KEPT_ENTROPY: {
            double cl = 0.0;
            for (int64_t j = 0; j < n; ++j) { const double q = std::min(1.0, std::max(w[j], kEps)); cl += q * std::log(q); }
            const double s = std::max(kept, kEps);
            return (std::log(s) - cl / s) / std::log((double) n);
        }
        case AGRILLA_LIQUID_EFF: {
            double h = 0.0;
            for (double v : p) { const double q = std::min(1.0, std::max(v, kEps)); h -= q * std::log(q); }
            const double perp = std::exp(h);
            const double r = (perp - n) / (double) std::max<int64_t>(1, (int64_t) p.size() - n);
            return std::min(1.0, std::max(0.0, r));
        }
    }
    return 0.0;
}

// ------------------------------------------------------------ liquid tests

static void test_ladder_golden() {
    // AgrimlxO test_ladder_golden_case: w = [0.5 0.2 0.15 0.1 0.05], K=2, T0=0.8 / T'=0.7
    // budgets 2 -> 1.5 (clipped 1) pass; 3 -> 1.0 pass; 4 -> 0.5 stop  => kept 4
    ggml_tensor * w   = t3({0.5f, 0.2f, 0.15f, 0.1f, 0.05f}, 1, 5, 1);
    ggml_tensor * idx = agrilla_moe_liquid_index_series(g_ctx, w, nullptr, 2, 5, AGRILLA_LIQUID_TAIL_REL);
    std::vector<float> iv = run(idx);
    CHECK(iv.size() == 3, "index series: %zu checks (expected 3)", iv.size());
    CHECK(close(iv[0], 1.0f, 1e-6f) && close(iv[1], 1.0f, 1e-6f) && close(iv[2], 0.5f, 1e-6f),
          "index series: %g %g %g (expected 1 1 0.5)", iv[0], iv[1], iv[2]);
    ggml_tensor * kept = agrilla_moe_liquid_ladder(g_ctx, idx, 0.8f, 0.7f, 2);
    CHECK(close(run(kept)[0], 4.0f, 1e-6f), "ladder golden: kept %g (expected 4)", run(kept)[0]);
}

static void test_ladder_leading_run() {
    // AgrimlxO test_ladder_stops_at_first_failure_leading_run_only:
    // budgets 2,3,4 pass (1.0, 0.75, 0.71), budget 5 fails (0.1), budget 6 would pass (0.9)
    ggml_tensor * idx = t2({1.0f, 0.75f, 0.71f, 0.1f, 0.9f}, 5, 1);   // [checks, tokens]
    ggml_tensor * kept = agrilla_moe_liquid_ladder(g_ctx, idx, 0.8f, 0.7f, 2);
    CHECK(close(run(kept)[0], 5.0f, 1e-6f), "ladder leading run: kept %g (expected 5)", run(kept)[0]);

    // AgrimlxO test_ladder_certain_token_stays_at_native_k: every check below -> kept == K
    idx = t2({0.1f, 0.05f}, 2, 1);
    kept = agrilla_moe_liquid_ladder(g_ctx, idx, 0.8f, 0.7f, 8);
    CHECK(close(run(kept)[0], 8.0f, 1e-6f), "ladder certain token: kept %g (expected 8)", run(kept)[0]);
}

static void test_post_pass_golden() {
    // AgrimlxO test_liquid_post_pass_weights_decay_and_renorm
    ggml_tensor * w = t3({0.5f, 0.2f, 0.15f, 0.1f, 0.05f}, 1, 5, 1);
    agrilla_liquid_band band;
    band.start = 0; band.end = 0; band.perp_t = 0.8f; band.perp_next = 0.7f; band.top_e = 5;

    ggml_tensor * cnt = nullptr;
    ggml_tensor * out = agrilla_build_moe_liquid_weights(g_ctx, w, 5, 2, nullptr, 16, band,
            AGRILLA_LIQUID_TAIL_REL, 0.5f, false, false, &cnt);
    std::vector<float> ov = run(out);
    // kept=4; decay ramp against topE=5: ranks 2,3 extra -> 0.99, 0.745
    const float exp[5] = { 0.5f, 0.2f, 0.15f * 0.99f, 0.1f * 0.745f, 0.0f };
    for (int i = 0; i < 5; ++i) {
        CHECK(close(ov[i], exp[i], 1e-6f), "post-pass weight[%d] = %g (expected %g)", i, ov[i], exp[i]);
    }
    ggml_tensor * cnt_plain = cnt;
    std::vector<float> cv = run(cnt_plain);
    CHECK(close(cv[0], 4.0f, 1e-5f), "post-pass sel_count = %g (expected 4)", cv[0]);

    // renormalized variant sums to 1 over the kept prefix
    out = agrilla_build_moe_liquid_weights(g_ctx, w, 5, 2, nullptr, 16, band,
            AGRILLA_LIQUID_TAIL_REL, 0.5f, false, true, nullptr);
    ov = run(out);
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) sum += ov[i];
    CHECK(close(sum, 1.0f, 1e-5f), "post-pass renorm: sum %g (expected 1)", sum);
    CHECK(ov[4] == 0.0f, "post-pass renorm: dropped rank weight %g (expected 0)", ov[4]);
}

static void test_indices_vs_reference() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> u(0.001f, 1.0f);

    const int64_t n_tokens = 6, n_expert = 32, k = 8, n_max = 16;
    std::vector<double> w(n_tokens * n_max), p(n_tokens * n_expert);
    std::vector<float> wf(w.size()), pf(p.size());
    for (int64_t t = 0; t < n_tokens; ++t) {
        double s = 0.0;
        std::vector<double> d(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) { d[e] = u(rng); s += d[e]; }
        // make a few experts clearly dominant so the "certain" case shows up too
        if (t % 3 == 0) { for (int64_t e = 0; e < k; ++e) d[e] += 20.0; s = 0.0; for (double v : d) s += v; }
        for (int64_t e = 0; e < n_expert; ++e) { d[e] /= s; p[t * n_expert + e] = d[e]; }
        std::vector<double> sd(d);
        std::sort(sd.rbegin(), sd.rend());
        for (int64_t j = 0; j < n_max; ++j) w[t * n_max + j] = sd[j];
    }
    // ggml layouts: weights [1, rank, token], probs [1, expert, token]
    for (int64_t t = 0; t < n_tokens; ++t) {
        // ggml [1, rank/expert, n_tokens]: axis 0 is the innermost, so the ranks of a token are adjacent
        for (int64_t j = 0; j < n_max; ++j)    wf[t * n_max + j]      = (float) w[t * n_max + j];
        for (int64_t e = 0; e < n_expert; ++e) pf[t * n_expert + e]   = (float) p[t * n_expert + e];
    }
    ggml_tensor * wt = t3(wf, 1, n_max, n_tokens);
    ggml_tensor * pt = t3(pf, 1, n_expert, n_tokens);

    const char * names[] = { "tail_rel", "tail", "entropy", "kept_entropy", "eff" };
    for (int index = 0; index < 5; ++index) {
        ggml_tensor * idx = agrilla_moe_liquid_index_series(g_ctx, wt, pt, k, n_max, (agrilla::agrilla_liquid_index) index);
        CHECK(idx->ne[0] == n_max - k && idx->ne[1] == n_tokens, "%s: shape [%lld, %lld]", names[index], (long long) idx->ne[0], (long long) idx->ne[1]);
        std::vector<float> iv = run(idx);
        float max_err = 0.0f;
        bool in_range = true;
        for (int64_t t = 0; t < n_tokens; ++t) {
            std::vector<double> wr(w.begin() + t * n_max, w.begin() + (t + 1) * n_max);
            std::vector<double> pr(p.begin() + t * n_expert, p.begin() + (t + 1) * n_expert);
            for (int64_t i = 0; i < n_max - k; ++i) {
                const double ref = ref_index(index, wr, pr, k + i);
                const float got = iv[t * (n_max - k) + i];   // [checks, tokens], axis 0 (check) innermost
                max_err = std::max(max_err, std::fabs(got - (float) ref));
                if (got < -1e-6f || got > 1.0f + 1e-6f) in_range = false;
            }
        }
        CHECK(in_range, "%s: index outside [0, 1]", names[index]);
        CHECK(max_err < 3e-5f, "%s: max error vs reference %g", names[index], max_err);
        printf("index %-13s max |err| vs reference = %.2e\n", names[index], max_err);
    }
}

// ------------------------------------------------------------- loop tests

// driven block: y = c * x ; the router note of the pass is a fixed distribution
struct driven_block {
    std::vector<float> scale;                                 // per pass
    std::vector<std::vector<float>> router;                   // per pass: [K, n_tokens] rank-ordered probabilities
    int64_t k = 4, n_tokens = 3;
    int calls = 0;
};

static ggml_tensor * rms_mul(ggml_tensor * x, ggml_tensor * mw) {
    return ggml_mul(g_ctx, ggml_rms_norm(g_ctx, x, 1e-5f), mw);
}

static void test_loop_wrapper() {
    const int64_t n_embd = 4, n_tokens = 3, k = 4;

    std::vector<float> rawf(n_embd * n_tokens);
    std::vector<float> mwf(n_embd);
    for (int64_t i = 0; i < n_embd * n_tokens; ++i) rawf[i] = 0.5f + 0.25f * (float) (i % 5);
    for (int64_t i = 0; i < n_embd; ++i) mwf[i] = 1.0f + 0.1f * (float) i;
    ggml_tensor * raw = t2(rawf, n_embd, n_tokens);
    ggml_tensor * mw  = ggml_new_tensor_1d(g_ctx, GGML_TYPE_F32, n_embd);
    memcpy(mw->data, mwf.data(), mwf.size() * sizeof(float));
    ggml_tensor * cur = rms_mul(raw, mw);

    // routers: token 0 -> idx0 high, idx1 low (1 turn); token 1 -> high, high (2 turns); token 2 -> low (0 turns)
    const float hi[4]  = { 0.2f, 0.2f, 0.2f, 0.2f };          // tail 0.2 / p_last 0.2 = 1.0
    const float lo[4]  = { 0.5f, 0.2f, 0.15f, 0.14f };        // tail 0.01 / 0.14 = 0.07
    // [1, K, n_tokens]: element (j, t) at t * K + j (axis 0 innermost)
    std::vector<float> r0, r1, r2;
    for (int t = 0; t < 3; ++t) {
        const float * a = (t == 2) ? lo : hi;
        const float * b = (t == 0 || t == 2) ? lo : hi;
        for (int j = 0; j < 4; ++j) {
            r0.push_back(a[j]);
            r1.push_back(b[j]);
            r2.push_back(lo[j]);
        }
    }
    driven_block blk;
    blk.scale = { 1.0f, 0.5f, -0.25f };
    blk.router = { r0, r1, r2 };
    blk.k = k; blk.n_tokens = n_tokens;

    agrilla_loop_config lc;
    lc.enabled = true;
    lc.max_rep = 2;
    lc.t0 = 0.5f;
    lc.t_next = 0.5f;
    lc.index = AGRILLA_LIQUID_TAIL_REL;
    lc.decay_end = 0.0f;

    agrilla_moe_loop_input in;
    CHECK(agrilla_moe_loop_unwrap_norm(cur, in), "unwrap: block input is norm(residual)");
    CHECK(in.raw == raw && in.mw == mw && in.mb == nullptr, "unwrap: raw/weight recovered");

    auto once = [&](ggml_tensor * x) -> ggml_tensor * {
        const int rep = blk.calls++;
        ggml_tensor * y = ggml_scale(g_ctx, x, blk.scale[rep]);
        ggml_tensor * w = t3(blk.router[rep], 1, k, n_tokens);
        agrilla_moe_ext_note_router(w, nullptr, k, 3);
        return y;
    };
    auto renorm = [&](ggml_tensor * acc) -> ggml_tensor * { return rms_mul(acc, mw); };

    // the wrapper only takes the router note while it is "listening" (set by agrilla_moe_loop_enter)
    agrilla_moe_loop_listen_for_test(true);
    ggml_cgraph * gf = ggml_new_graph_custom(g_ctx, 8192, false);
    ggml_tensor * total = agrilla_moe_loop_run_cfg(g_ctx, gf, 3, cur, in, lc, (const void *) 0x1234, once, renorm);
    std::vector<float> tv = run(total, gf);
    agrilla_moe_loop_listen_for_test(false);
    CHECK(blk.calls == 3, "loop: %d block passes built (expected 3 = stock + 2)", blk.calls);

    // turns: token0 1, token1 2, token2 0 -> sum 3
    ggml_tensor * tsum = agrilla_moe_loop_turns_tensor(3);
    CHECK(tsum != nullptr, "loop: stats tensor registered for layer 3");
    float turns_sum = tsum ? run(tsum)[0] : -1.0f;
    CHECK(close(turns_sum, 3.0f, 1e-5f), "loop: sum of turns %g (expected 3)", turns_sum);

    // scalar reference
    auto norm_row = [&](const std::vector<float> & x, int t, std::vector<float> & out) {
        double s = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) s += (double) x[t * n_embd + i] * x[t * n_embd + i];
        const float rms = (float) std::sqrt(s / n_embd + 1e-5);
        for (int64_t i = 0; i < n_embd; ++i) out[t * n_embd + i] = x[t * n_embd + i] / rms * mwf[i];
    };
    std::vector<float> x0(n_embd * 3), acc(n_embd * 3), tot(n_embd * 3), xi(n_embd * 3), yi(n_embd * 3);
    norm_row(rawf, 0, x0); norm_row(rawf, 1, x0); norm_row(rawf, 2, x0);
    for (int64_t i = 0; i < n_embd * 3; ++i) { tot[i] = x0[i] * 1.0f; acc[i] = rawf[i] + tot[i]; }
    const bool flag[3][2] = { { true, false }, { true, true }, { false, false } };
    for (int rep = 1; rep <= 2; ++rep) {
        norm_row(acc, 0, xi); norm_row(acc, 1, xi); norm_row(acc, 2, xi);
        for (int64_t i = 0; i < n_embd * 3; ++i) yi[i] = xi[i] * blk.scale[rep];
        for (int t = 0; t < 3; ++t) {
            if (!flag[t][rep - 1]) continue;
            for (int64_t i = 0; i < n_embd; ++i) tot[t * n_embd + i] += yi[t * n_embd + i];
        }
        for (int64_t i = 0; i < n_embd * 3; ++i) acc[i] = rawf[i] + tot[i];
    }
    float max_err = 0.0f;
    for (int64_t i = 0; i < n_embd * 3; ++i) max_err = std::max(max_err, std::fabs(tv[i] - tot[i]));
    CHECK(max_err < 2e-5f, "loop wrapper: max error vs reference %g", max_err);

    // no repetition -> exactly the stock output, one pass
    blk.calls = 0;
    agrilla_loop_config off;   // max_rep = 0
    ggml_tensor * stock = agrilla_moe_loop_run_cfg(g_ctx, nullptr, 3, cur, in, off, nullptr, once, renorm);
    std::vector<float> sv = run(stock);
    CHECK(blk.calls == 1, "loop off: %d block passes built (expected 1)", blk.calls);
    max_err = 0.0f;
    for (int64_t i = 0; i < n_embd * 3; ++i) max_err = std::max(max_err, std::fabs(sv[i] - x0[i]));
    CHECK(max_err < 2e-5f, "loop off: stock output changed (max error %g)", max_err);

    // decay: repetitions at 0.99 and 0.5 with N = 2 (the router notes were off since the first run)
    agrilla_moe_loop_listen_for_test(true);
    blk.calls = 0;
    agrilla_loop_config dec = lc;
    dec.decay_end = 0.5f;
    gf = ggml_new_graph_custom(g_ctx, 8192, false);
    ggml_tensor * dtotal = agrilla_moe_loop_run_cfg(g_ctx, gf, 3, cur, in, dec, (const void *) 0x1234, once, renorm);
    std::vector<float> dv = run(dtotal, gf);
    CHECK(close(agrilla_moe_loop_alpha(dec, 1), 0.99f, 1e-6f) && close(agrilla_moe_loop_alpha(dec, 2), 0.5f, 1e-6f),
          "loop alpha ramp %g %g (expected 0.99 0.5)", agrilla_moe_loop_alpha(dec, 1), agrilla_moe_loop_alpha(dec, 2));
    for (int64_t i = 0; i < n_embd * 3; ++i) { tot[i] = x0[i]; acc[i] = rawf[i] + tot[i]; }
    for (int rep = 1; rep <= 2; ++rep) {
        const float alpha = agrilla_moe_loop_alpha(dec, rep);
        norm_row(acc, 0, xi); norm_row(acc, 1, xi); norm_row(acc, 2, xi);
        for (int64_t i = 0; i < n_embd * 3; ++i) yi[i] = xi[i] * blk.scale[rep] * alpha;
        for (int t = 0; t < 3; ++t) {
            if (!flag[t][rep - 1]) continue;
            for (int64_t i = 0; i < n_embd; ++i) tot[t * n_embd + i] += yi[t * n_embd + i];
        }
        for (int64_t i = 0; i < n_embd * 3; ++i) acc[i] = rawf[i] + tot[i];
    }
    max_err = 0.0f;
    for (int64_t i = 0; i < n_embd * 3; ++i) max_err = std::max(max_err, std::fabs(dv[i] - tot[i]));
    CHECK(max_err < 2e-5f, "loop decay: max error vs reference %g", max_err);
}

// --------------------------------------------------------- config parsing

static void test_config_parsing() {
    const agrilla_liquid_config & lc = agrilla_moe_liquid_cfg();
    if (!lc.enabled) {
        fprintf(stderr, "note: LLAMA_MOE_LIQUID not set in the environment: config test skipped\n");
        return;
    }
    CHECK(lc.bands.size() == 3, "liquid bands: %zu (expected 3)", lc.bands.size());
    if (lc.bands.size() == 3) {
        const auto & b = lc.bands;
        CHECK(b[0].start == 2 && b[0].end == 13 && close(b[0].perp_t, 0.8f, 1e-6f) && close(b[0].perp_next, 0.7f, 1e-6f) && b[0].top_e == 10, "liquid band 0");
        CHECK(b[1].start == 14 && b[1].end == 27 && b[1].top_e == 12, "liquid band 1");
        CHECK(b[2].start == 28 && b[2].end == 39 && close(b[2].perp_t, 0.5f, 1e-6f) && b[2].top_e == 20, "liquid band 2");
    }
    CHECK(lc.index == AGRILLA_LIQUID_TAIL_REL, "liquid index");
    CHECK(agrilla_moe_liquid_band_for(0, 8, 256) == nullptr, "layer 0 outside every band");
    CHECK(agrilla_moe_liquid_band_for(1, 8, 256) == nullptr, "layer 1 outside every band");
    const agrilla_liquid_band * b2 = agrilla_moe_liquid_band_for(2, 8, 256);
    CHECK(b2 && b2->top_e == 10, "layer 2 -> topE 10");
    const agrilla_liquid_band * b13 = agrilla_moe_liquid_band_for(13, 8, 256);
    CHECK(b13 && b13->top_e == 10, "layer 13 -> topE 10");
    const agrilla_liquid_band * b14 = agrilla_moe_liquid_band_for(14, 8, 256);
    CHECK(b14 && b14->top_e == 12, "layer 14 -> topE 12");
    const agrilla_liquid_band * b39 = agrilla_moe_liquid_band_for(39, 8, 256);
    CHECK(b39 && b39->top_e == 20, "layer 39 -> topE 20");
    CHECK(agrilla_moe_liquid_band_for(40, 8, 256) == nullptr, "layer 40 outside the model");

    const agrilla_loop_config & oc = agrilla_moe_loop_cfg();
    CHECK(oc.enabled && oc.max_rep == 2, "loop: enabled with N = 2");
    CHECK(agrilla_moe_loop_layer(1) == false && agrilla_moe_loop_layer(2) == true && agrilla_moe_loop_layer(5) == true, "loop layers: 1 no, 2 yes, 5 yes");
    CHECK(agrilla_moe_loop_layer(6) == false && agrilla_moe_loop_layer(35) == true && agrilla_moe_loop_layer(45) == false, "loop layers: 6 no, 35 yes, 45 no");
    CHECK(close(oc.t0, 0.6f, 1e-6f) && close(oc.t_next, 0.4f, 1e-6f), "loop thresholds %g %g (expected 0.6 0.4)", oc.t0, oc.t_next);
    CHECK(close(oc.decay_end, 0.5f, 1e-6f), "loop decay %g (expected 0.5)", oc.decay_end);
    CHECK(agrilla_moe_loop_alpha(oc, 1) >= 0.99f - 1e-6f && agrilla_moe_loop_alpha(oc, 2) <= 0.5f + 1e-6f, "loop alpha with decay");
}

int main() {
    // configuration under test (parsed once, at the first use)
#ifdef _WIN32
    #define SETENV(n, v) _putenv_s(n, v)
#else
    #define SETENV(n, v) setenv(n, v, 1)
#endif
    SETENV("LLAMA_MOE_LIQUID", "1");
    SETENV("LLAMA_MOE_LIQUID_BANDS", "2-13:0.8:0.7:10,14-27:0.6:0.6:12,28-39:0.5:0.5:20");
    SETENV("LLAMA_MOE_LOOP", "2");
    SETENV("LLAMA_MOE_LOOP_LAYERS", "2-5,30-39");
    SETENV("LLAMA_MOE_LOOP_T0", "0.6");
    SETENV("LLAMA_MOE_LOOP_TNEXT", "0.4");
    SETENV("LLAMA_MOE_LOOP_DECAY_END", "0.5");

    ggml_init_params params = { 256 * 1024 * 1024, nullptr, false };
    g_ctx = ggml_init(params);

    test_ladder_golden();
    test_ladder_leading_run();
    test_post_pass_golden();
    test_indices_vs_reference();
    test_loop_wrapper();
    test_config_parsing();

    ggml_free(g_ctx);

    printf("%s: %d checks passed, %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
