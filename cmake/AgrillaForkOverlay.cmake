# AgrillaMoE — overlay of the llama.cpp fork (branch moe-expansion).
#
# The fork checkout is never modified: its source tree is copied into the build
# directory and the AgrillaMoE hooks (moe-ext/) are applied there as anchored
# text edits. Every anchor must be found exactly once in the original source;
# if the fork changed, the configure step fails with the edit name instead of
# building a binary that silently lacks the feature.
#
# Edits (the fork side of moe-ext/agrilla-moe-ext.h):
#   llama-graph.cpp  include; layer-loop wrapper at the top of build_moe_ffn;
#                    liquid band in the expansion condition; per-band budget;
#                    router note after the top-K gather; liquid post-pass
#   llama-context.cpp include; setup/banner/stats interval; loop turns readback;
#                    MSVC portability of the moe-bracket allocation (a fix of the fork);
#                    experts/token bounds for liquid layers; graph node reserve
#   llama-vocab.cpp  "qwen4" pre-tokenizer = QWEN35 regexes + ignore_merges
#                    (ggml-org PR #33626; a fix of the fork)

function(agrilla_edit content_var label anchor replacement)
    set(content "${${content_var}}")

    string(FIND "${content}" "${anchor}" agrilla_first)
    string(FIND "${content}" "${anchor}" agrilla_last REVERSE)
    string(FIND "${content}" "${replacement}" agrilla_done)

    if (NOT agrilla_done EQUAL -1)
        # the fork already carries this change
        return()
    endif()
    if (agrilla_first EQUAL -1)
        message(FATAL_ERROR
            "AgrillaMoE overlay: edit '${label}' does not apply: anchor not found. "
            "The llama.cpp fork (branch moe-expansion) changed: update cmake/AgrillaForkOverlay.cmake "
            "(or point AGRILLA_LLAMA_DIR to a checkout of the moe-expansion branch)")
    endif()
    if (NOT agrilla_first EQUAL agrilla_last)
        message(FATAL_ERROR "AgrillaMoE overlay: edit '${label}': the anchor is not unique in the fork source")
    endif()

    string(REPLACE "${anchor}" "${replacement}" content "${content}")
    set(${content_var} "${content}" PARENT_SCOPE)
endfunction()

function(agrilla_fork_overlay fork_dir overlay_dir out_var)

    # ---- 1) copy of the fork. Preferred path: the git-tracked files only, moved
    #         by one tar pipeline (a per-file copy of ~3.5k files takes minutes on
    #         a network/9p mount and would drag untracked build trees along).
    #         The two patched files are left out on purpose: they are generated
    #         below, so their timestamps only change when their content changes.
    # the tracked-file list lives in the build tree (script mode has no CMAKE_BINARY_DIR:
    # fall back to the parent of the overlay so nothing lands in the source tree)
    if (NOT CMAKE_BINARY_DIR)
        set(CMAKE_BINARY_DIR "${overlay_dir}/..")
    endif()
    file(REMOVE_RECURSE "${overlay_dir}")
    file(MAKE_DIRECTORY "${overlay_dir}")
    set(agrilla_copied FALSE)
    if (EXISTS "${fork_dir}/.git")
        execute_process(
            COMMAND git -C "${fork_dir}" ls-files --cached -- .
                    ":(exclude)src/llama-graph.cpp" ":(exclude)src/llama-context.cpp"
                    ":(exclude)src/llama-vocab.cpp" ":(exclude)src/llama-arch.h"
                    ":(exclude)src/llama-arch.cpp" ":(exclude)src/llama-model.h"
                    ":(exclude)src/models/qwen4exp.cpp" ":(exclude)src/models/models.h"
                    ":(exclude)tools/server/server-common.cpp"
            OUTPUT_VARIABLE agrilla_files
            ERROR_VARIABLE  agrilla_git_err
            RESULT_VARIABLE agrilla_git_rc
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (agrilla_git_rc EQUAL 0 AND NOT agrilla_files STREQUAL "")
            file(WRITE "${CMAKE_BINARY_DIR}/.agrilla-overlay-files.txt" "${agrilla_files}\n")
            execute_process(
                COMMAND tar -cf - -C "${fork_dir}" "--files-from=${CMAKE_BINARY_DIR}/.agrilla-overlay-files.txt"
                COMMAND tar -xf - -C "${overlay_dir}"
                RESULT_VARIABLE agrilla_tar_rc
                ERROR_VARIABLE  agrilla_tar_err)
            if (agrilla_tar_rc EQUAL 0)
                set(agrilla_copied TRUE)
            else()
                message(STATUS "AgrillaMoE overlay: tar copy failed (${agrilla_tar_err}), falling back to the per-file copy")
            endif()
        else()
            message(STATUS "AgrillaMoE overlay: git ls-files failed (${agrilla_git_err}), falling back to the per-file copy")
        endif()
    endif()
    if (NOT agrilla_copied)
        # no usable git: recursive listing with explicit filters (untracked build
        # trees, VCS/metadata folders, model files, the two patched sources).
        # Only DIRECTORIES named build* are dropped: common/build-info.cpp.in is not.
        file(GLOB_RECURSE agrilla_all_files RELATIVE "${fork_dir}" LIST_DIRECTORIES false "${fork_dir}/*")
        set(agrilla_files "")
        foreach (agrilla_f IN LISTS agrilla_all_files)
            if (agrilla_f MATCHES "(^|/)\\.git/" OR
                agrilla_f MATCHES "(^|/)\\.vast/" OR
                agrilla_f MATCHES "(^|/)\\.github/" OR
                agrilla_f MATCHES "(^|/)media/" OR
                agrilla_f MATCHES "(^|/)build[^/]*/" OR
                agrilla_f MATCHES "\\.gguf$" OR
                agrilla_f MATCHES "^src/llama-graph\\.cpp$" OR
                agrilla_f MATCHES "^src/llama-context\\.cpp$" OR
                agrilla_f MATCHES "^src/llama-vocab\\.cpp$" OR
                agrilla_f MATCHES "^src/llama-arch\\.h$" OR
                agrilla_f MATCHES "^src/llama-arch\\.cpp$" OR
                agrilla_f MATCHES "^src/llama-model\\.h$" OR
                agrilla_f MATCHES "^src/models/qwen4exp\\.cpp$" OR
                agrilla_f MATCHES "^src/models/models\\.h$")
                continue()
            endif()
            string(APPEND agrilla_files "${agrilla_f}\n")
        endforeach()
        file(WRITE "${CMAKE_BINARY_DIR}/.agrilla-overlay-files.txt" "${agrilla_files}")
        execute_process(
            COMMAND tar -cf - -C "${fork_dir}" "--files-from=${CMAKE_BINARY_DIR}/.agrilla-overlay-files.txt"
            COMMAND tar -xf - -C "${overlay_dir}"
            RESULT_VARIABLE agrilla_tar_rc
            ERROR_VARIABLE  agrilla_tar_err)
        if (NOT agrilla_tar_rc EQUAL 0)
            message(FATAL_ERROR "AgrillaMoE overlay: copy of the fork failed (${agrilla_tar_err}); "
                                "a working git or tar is required")
        endif()
        message(STATUS "AgrillaMoE overlay: fork copied without git (filtered recursive listing)")
    endif()

    # ---- 1b) pre-built web UI assets: ui-assets.cmake uses tools/ui/dist in the
    #          source dir as priority 1 (no network needed at build time). The
    #          folder is untracked, so the copies above miss it; carry it over
    #          when the fork checkout has one (pre-seeded from the HF bucket
    #          b<N> matching the fork revision, see README)
    if (EXISTS "${fork_dir}/tools/ui/dist/index.html")
        file(COPY "${fork_dir}/tools/ui/dist" DESTINATION "${overlay_dir}/tools/ui"
                PATTERN "_gzip" EXCLUDE)
        message(STATUS "AgrillaMoE overlay: pre-built UI assets carried over from the fork checkout")
    endif()

    # ---- 1c) NEW UI provisioning script (ggml-org master): generates ui.cpp/ui.h
    # natively (llama_ui_get_assets, already consumed by server-http.cpp) instead of
    # the fork's old llama-ui-embed host tool, which rejects the standard Llama Chat
    # asset layout. Templates live at LLAMA_SOURCE_DIR/ui/apps/chat (script default).
    file(COPY "${CMAKE_SOURCE_DIR}/cmake/vendor/ui-assets.cmake"
         DESTINATION "${overlay_dir}/scripts/")
    file(MAKE_DIRECTORY "${overlay_dir}/ui/apps/chat")
    file(COPY "${CMAKE_SOURCE_DIR}/cmake/vendor/ui-templates/ui.h.in"
              "${CMAKE_SOURCE_DIR}/cmake/vendor/ui-templates/ui.cpp.in"
         DESTINATION "${overlay_dir}/ui/apps/chat/")

    # ---- 2) src/llama-graph.cpp
    file(READ "${fork_dir}/src/llama-graph.cpp" graph)

    set(ag_anchor [==[#include "llama-moe-expansion.h"]==])
    set(ag_repl   [==[#include "llama-moe-expansion.h"
#include "agrilla-moe-ext.h"
#include "agrilla-moe-loop.h"]==])
    agrilla_edit(graph "graph/include" "${ag_anchor}" "${ag_repl}")

    set(ag_anchor [==[    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN
]==])
    set(ag_repl   [==[    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    // AgrillaMoE layer looping (--moe-loop): the expert block of the layer is
    // re-run up to N times, each repetition fed with the residual state left by
    // the previous passes; the turns are decided per token by the perplexity of
    // the router (moe-ext/agrilla-moe-loop.h). The stock pass stays untouched.
    agrilla::agrilla_moe_loop_input agrilla_loop_in;
    if (agrilla::agrilla_moe_loop_enter(il, cparams.warmup, gtype == LLM_GRAPH_TYPE_DECODER_MTP, weight_before_ffn,
            (int) hparams.n_expert_groups, selected_experts_in, probs_in,
            gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, cur, agrilla_loop_in)) {
        struct agrilla_loop_exit_guard {
            ~agrilla_loop_exit_guard() { agrilla::agrilla_moe_loop_exit(); }
        } agrilla_loop_exit_guard_;
        auto agrilla_once = [&](ggml_tensor * agrilla_in) -> ggml_tensor * {
            return build_moe_ffn(agrilla_in,
                gate_inp, gate_inp_b, up_exps, up_exps_b, gate_exps, gate_exps_b, down_exps, down_exps_b, exp_probs_b,
                n_expert, n_expert_used, type_op, norm_w, w_scale, gating_op, il, probs_in,
                gate_up_exps, gate_up_exps_b, up_exps_s, gate_exps_s, down_exps_s, selected_experts_in,
                gate_up_exps_pools, gate_exps_pools, up_exps_pools, down_exps_pools, local_tables, mask_tables, n_pools);
        };
        auto agrilla_renorm = [&](ggml_tensor * agrilla_acc) -> ggml_tensor * {
            return build_norm(agrilla_acc, agrilla_loop_in.mw, agrilla_loop_in.mb, LLM_NORM_RMS, il);
        };
        return agrilla::agrilla_moe_loop_run(ctx0, gf, il, (const void *) res, cur, agrilla_loop_in, agrilla_once, agrilla_renorm);
    }
]==])
    agrilla_edit(graph "graph/loop-wrapper" "${ag_anchor}" "${ag_repl}")

    set(ag_anchor [==[    const bool moe_expand =
        !cparams.warmup &&
        cparams.moe_experts > 0 &&
        il >= cparams.moe_layer_start && il <= cparams.moe_layer_end &&
]==])
    set(ag_repl   [==[    // AgrillaMoE: the liquid expansion (--moe-liquid) replaces the static budget on
    // the layers of its bands; inside a layer-loop repetition the routing is native;
    // --moe-attn-filter restricts both to the full or linear-attention layers
    const agrilla::agrilla_liquid_band * agrilla_liquid = nullptr;
    if (!cparams.warmup && gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX) {
        agrilla_liquid = agrilla::agrilla_moe_liquid_band_for(il, n_expert_used, n_expert);
    }
    const bool agrilla_moe_static = cparams.moe_experts > 0 && !agrilla::agrilla_moe_liquid_cfg().enabled;
    const bool moe_expand =
        !cparams.warmup &&
        !agrilla::agrilla_moe_loop_in_pass() &&
        !agrilla::agrilla_moe_expansion_paused() &&
        (agrilla_moe_static || agrilla_liquid != nullptr) &&
        agrilla::agrilla_moe_expansion_layer_ok(il) &&
        (agrilla_liquid != nullptr || (agrilla_moe_static && il >= cparams.moe_layer_start && il <= cparams.moe_layer_end)) &&
]==])
    agrilla_edit(graph "graph/liquid-condition" "${ag_anchor}" "${ag_repl}")

    set(ag_anchor [==[    const int64_t n_used = moe_expand ? (int64_t) cparams.moe_experts : n_expert_used;]==])
    set(ag_repl   [==[    const int64_t n_used = moe_expand ? (agrilla_liquid ? (int64_t) agrilla_liquid->top_e : (int64_t) cparams.moe_experts) : n_expert_used;]==])
    agrilla_edit(graph "graph/liquid-budget" "${ag_anchor}" "${ag_repl}")

    set(ag_anchor [==[    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);
]==])
    set(ag_repl   [==[    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);
    agrilla::agrilla_moe_ext_note_router(weights, probs, n_used, il);
]==])
    agrilla_edit(graph "loop/router-note" "${ag_anchor}" "${ag_repl}")

    set(ag_anchor [==[        weights = build_moe_expansion_weights(ctx0, weights, n_used, n_expert_used,
                cparams.moe_expert_threshold, cparams.moe_expert_decay_end,
                cparams.moe_no_expert_decay, moe_renorm,
                cparams.moe_stats_every > 0 ? &sel_count_out : nullptr);
]==])
    set(ag_repl   [==[        if (agrilla_liquid) {
            const agrilla::agrilla_liquid_config & agrilla_lc = agrilla::agrilla_moe_liquid_cfg();
            weights = agrilla::agrilla_build_moe_liquid_weights(ctx0, weights, n_used, n_expert_used, probs, n_expert,
                    *agrilla_liquid, agrilla_lc.index, agrilla_lc.decay_end, agrilla_lc.no_decay,
                    agrilla_lc.renorm == 1 || (agrilla_lc.renorm == 0 && norm_w),
                    cparams.moe_stats_every > 0 ? &sel_count_out : nullptr);
        } else {
        weights = build_moe_expansion_weights(ctx0, weights, n_used, n_expert_used,
                cparams.moe_expert_threshold, cparams.moe_expert_decay_end,
                cparams.moe_no_expert_decay, moe_renorm,
                cparams.moe_stats_every > 0 ? &sel_count_out : nullptr);
        }
]==])
    agrilla_edit(graph "liquid/post-pass" "${ag_anchor}" "${ag_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/llama-graph.cpp" "${graph}")

    # ---- 3) src/llama-context.cpp
    file(READ "${fork_dir}/src/llama-context.cpp" context)

    set(cx_anchor [==[#include "llama-impl.h"]==])
    set(cx_repl   [==[#include "llama-impl.h"
#include "agrilla-moe-ext.h"]==])
    agrilla_edit(context "context/include" "${cx_anchor}" "${cx_repl}")

    set(cx_anchor [==[        // auto: segue la normalizzazione stock del modello (renorm solo se expert_weights_norm=true)
    }

    // TODO: more generic
]==])
    set(cx_repl   [==[        // auto: segue la normalizzazione stock del modello (renorm solo se expert_weights_norm=true)
    }

    // AgrillaMoE: liquid expansion (--moe-liquid) and layer looping (--moe-loop);
    // the routing change itself happens in llm_graph_context::build_moe_ffn
    {
        // per-layer attention types for the --moe-attn-filter expansion filter:
        // only the hybrid architectures populate hparams.is_recr_impl (1 = linear,
        // 0 = full attention); on the others the filter is inert
        const bool agrilla_hybrid = model.arch == LLM_ARCH_QWEN4EXP ||
                                    model.arch == LLM_ARCH_QWEN35MOE ||
                                    model.arch == LLM_ARCH_QWEN35 ||
                                    model.arch == LLM_ARCH_QWEN3NEXT;
        const int agrilla_stats = agrilla::agrilla_moe_ext_setup((int) hparams.n_layer(), (int) hparams.n_expert,
                (int) hparams.n_expert_used_max(),
                agrilla_hybrid ? hparams.is_recr_impl.data() : nullptr,
                agrilla_hybrid ? (int) hparams.n_layer() : 0);
        if (agrilla_stats >= 0) {
            cparams.moe_stats_every = (uint32_t) agrilla_stats;
        }
        // AgrillaMoE: note the startup static expansion (per-request moe_reset)
        agrilla::agrilla_moe_ext_note_startup_static(cparams.moe_experts, cparams.moe_expert_threshold,
                cparams.moe_layer_start, cparams.moe_layer_end);
        // AgrillaMoE: routed-expert dims for the params/token estimate
        agrilla::agrilla_moe_ext_note_model_dims((int) hparams.n_embd, (int) hparams.n_ff_exp());
    }

    // TODO: more generic
]==])
    agrilla_edit(context "context/setup" "${cx_anchor}" "${cx_repl}")

    set(cx_anchor [==[int llama_context::decode(const llama_batch & batch_inp) {
    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
]==])
    set(cx_repl   [==[int llama_context::decode(const llama_batch & batch_inp) {
    // AgrillaMoE: per-request MoE expansion override (chat API moe_* fields):
    // apply a pending override to the cparams in place before the graph build
    agrilla::agrilla_moe_ext_apply_request((int) model.hparams.n_layer(),
            cparams.moe_experts, cparams.moe_expert_threshold,
            cparams.moe_layer_start, cparams.moe_layer_end);

    // MTP hook batches carry both token (next-token id) and embd (h_nextn row),
    // so accept either present rather than requiring exactly one.
]==])
    agrilla_edit(context "context/request-override" "${cx_anchor}" "${cx_repl}")

    set(cx_anchor [==[            const float min_cnt = (float) st.n_tokens * std::max(1, cparams.moe_experts / 4);
            const float max_cnt = (float) st.n_tokens * cparams.moe_experts;
]==])
    set(cx_repl   [==[            float agrilla_min_k = (float) std::max(1, cparams.moe_experts / 4);
            float agrilla_max_n = (float) cparams.moe_experts;
            agrilla::agrilla_moe_liquid_stats_bounds(il, (int64_t) model.hparams.n_expert_used_max(), agrilla_min_k, agrilla_max_n);
            const float min_cnt = (float) st.n_tokens * agrilla_min_k;
            const float max_cnt = (float) st.n_tokens * agrilla_max_n;
]==])
    agrilla_edit(context "liquid/stats-bounds" "${cx_anchor}" "${cx_repl}")

    set(cx_anchor [==[    if (cparams.moe_stats_every > 0 && !cparams.warmup && !res->moe_expert_counts.empty()) {]==])
    set(cx_repl   [==[    agrilla::agrilla_moe_loop_readback((int64_t) ubatch.n_tokens, cparams.moe_stats_every, (const void *) res);
    if (cparams.moe_stats_every > 0 && !cparams.warmup && !res->moe_expert_counts.empty()) {]==])
    agrilla_edit(context "loop/turns-readback" "${cx_anchor}" "${cx_repl}")

    set(cx_anchor [==[            snprintf(buf, sizeof(buf), " | mean %.1f\n", sum / nl);
            line += buf;
            // stderr, see the startup banner comment above
            fputs(line.c_str(), stderr);]==])
    set(cx_repl   [==[            snprintf(buf, sizeof(buf), " | mean %.1f\n", sum / nl);
            line += buf;
            // stderr, see the startup banner comment above
            fputs(line.c_str(), stderr);

            // AgrillaMoE: expose the running mean to the server (timings.moe_experts_per_token)
            agrilla::agrilla_moe_ext_note_ept(sum / nl);
            // and the per-layer detail for the params/token estimate
            agrilla::agrilla_moe_ext_note_ept_detail(sum, nl);]==])
    agrilla_edit(context "context/note-ept" "${cx_anchor}" "${cx_repl}")

    set(cx_anchor [==[    if (cparams.moe_experts > 0) {
        res += model.hparams.n_layer() * 50;
    }
]==])
    set(cx_repl   [==[    if (cparams.moe_experts > 0) {
        res += model.hparams.n_layer() * 50;
    }
    // AgrillaMoE: the liquid expansion and the layer looping add their own nodes
    res += agrilla::agrilla_moe_extra_nodes((int) model.hparams.n_layer());
]==])
    agrilla_edit(context "graph-reserve" "${cx_anchor}" "${cx_repl}")

    # portability fix of the fork itself (not an AgrillaMoE feature): the moe-bracket
    # step tensors use posix_memalign, which does not exist on MSVC, so since that
    # commit the fork no longer builds with Visual Studio. Same allocation, 64-byte
    # aligned, through _aligned_malloc on Windows. To be carried into the fork.
    set(cx_anchor [==[                    void * bs_data = nullptr;
                    if (posix_memalign(&bs_data, 64, ggml_nbytes(bten)) != 0) { all_ok = false; break; }
]==])
    set(cx_repl   [==[                    void * bs_data = nullptr;
#if defined(_WIN32)
                    bs_data = _aligned_malloc(ggml_nbytes(bten), 64);
                    if (!bs_data) { all_ok = false; break; }
#else
                    if (posix_memalign(&bs_data, 64, ggml_nbytes(bten)) != 0) { all_ok = false; break; }
#endif
]==])
    agrilla_edit(context "portability/bracket-aligned-alloc" "${cx_anchor}" "${cx_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/llama-context.cpp" "${context}")

    # ---- 4) src/llama-vocab.cpp
    # Qwen4 pre-tokenizer (ggml-org PR #33626): "qwen4" = the QWEN35 regex set with
    # ignore_merges enabled. Without it the Qwen4 GGUFs (tokenizer.ggml.pre = "qwen4")
    # fail to load ("unknown pre-tokenizer type"). To be carried into the fork.
    file(READ "${fork_dir}/src/llama-vocab.cpp" vocab)

    set(vc_anchor [==[            } else if (
                    tokenizer_pre == "qwen35") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                clean_spaces = false;
            } else if (]==])
    set(vc_repl   [==[            } else if (
                    tokenizer_pre == "qwen35") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                clean_spaces = false;
            } else if (
                    tokenizer_pre == "qwen4") {
                pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
                ignore_merges = true;
                clean_spaces = false;
            } else if (]==])
    agrilla_edit(vocab "vocab/qwen4-pre" "${vc_anchor}" "${vc_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/llama-vocab.cpp" "${vocab}")

    # ---- 5) src/llama-arch.h — qwen4exp merged tensors (standard HF GGUFs)
    # The ggml-org converter writes the hyper-connection down|inject weights and the
    # linear-attention qkv|z / beta|alpha weights as ONE merged matrix per module;
    # the fork only knows the separate legacy ones.
    file(READ "${fork_dir}/src/llama-arch.h" archh)

    set(ah_anchor [==[    LLM_TENSOR_HC_ATTN_INJECT, // qwen4exp]==])
    set(ah_repl   [==[    LLM_TENSOR_HC_ATTN_INJECT, // qwen4exp
    LLM_TENSOR_HC_ATTN_DOWN_INJECT, // qwen4exp (standard HF GGUFs: merged down|inject)]==])
    agrilla_edit(archh "archh/hc-attn-down-inject" "${ah_anchor}" "${ah_repl}")

    set(ah_anchor [==[    LLM_TENSOR_HC_FFN_INJECT,  // qwen4exp]==])
    set(ah_repl   [==[    LLM_TENSOR_HC_FFN_INJECT,  // qwen4exp
    LLM_TENSOR_HC_FFN_DOWN_INJECT, // qwen4exp (standard HF GGUFs: merged down|inject)]==])
    agrilla_edit(archh "archh/hc-ffn-down-inject" "${ah_anchor}" "${ah_repl}")

    set(ah_anchor [==[    LLM_TENSOR_ATTN_GATE,]==])
    set(ah_repl   [==[    LLM_TENSOR_ATTN_GATE,
    LLM_TENSOR_ATTN_QKV_GATE, // qwen4exp (standard HF GGUFs: merged qkv|z)]==])
    agrilla_edit(archh "archh/attn-qkv-gate" "${ah_anchor}" "${ah_repl}")

    set(ah_anchor [==[    LLM_TENSOR_SSM_ALPHA,           // qwen3.5]==])
    set(ah_repl   [==[    LLM_TENSOR_SSM_ALPHA,           // qwen3.5
    LLM_TENSOR_SSM_BETA_ALPHA_CAT, // qwen4exp (standard HF GGUFs: merged beta|alpha)]==])
    agrilla_edit(archh "archh/ssm-beta-alpha-cat" "${ah_anchor}" "${ah_repl}")

    set(ah_anchor [==[    LLM_TENSOR_NEXTN_HNORM,]==])
    set(ah_repl   [==[    LLM_TENSOR_NEXTN_HNORM,
    LLM_TENSOR_NEXTN_HC_HEAD_NORM, // qwen4exp (MTP block, standard HF GGUFs)
    LLM_TENSOR_NEXTN_HC_HEAD_DOWN, // qwen4exp
    LLM_TENSOR_NEXTN_HC_HEAD_UP,   // qwen4exp]==])
    agrilla_edit(archh "archh/nextn-hc-head" "${ah_anchor}" "${ah_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/llama-arch.h" "${archh}")


    # ---- 6) src/llama-arch.cpp — names + tensor traits for the merged weights
    file(READ "${fork_dir}/src/llama-arch.cpp" archcpp)

    set(ac_anchor [==[    { LLM_TENSOR_HC_ATTN_INJECT,                         "blk.%d.hc_attn_inject" },]==])
    set(ac_repl   [==[    { LLM_TENSOR_HC_ATTN_INJECT,                         "blk.%d.hc_attn_inject" },
    { LLM_TENSOR_HC_ATTN_DOWN_INJECT,                    "blk.%d.hc_attn_down_inject" },]==])
    agrilla_edit(archcpp "archcpp/hc-attn-down-inject-name" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    { LLM_TENSOR_HC_FFN_INJECT,                          "blk.%d.hc_ffn_inject" },]==])
    set(ac_repl   [==[    { LLM_TENSOR_HC_FFN_INJECT,                          "blk.%d.hc_ffn_inject" },
    { LLM_TENSOR_HC_FFN_DOWN_INJECT,                     "blk.%d.hc_ffn_down_inject" },]==])
    agrilla_edit(archcpp "archcpp/hc-ffn-down-inject-name" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    {LLM_TENSOR_HC_ATTN_INJECT,             {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    set(ac_repl   [==[    {LLM_TENSOR_HC_ATTN_INJECT,             {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_HC_ATTN_DOWN_INJECT,        {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    agrilla_edit(archcpp "archcpp/hc-attn-down-inject-traits" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    {LLM_TENSOR_HC_FFN_INJECT,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    set(ac_repl   [==[    {LLM_TENSOR_HC_FFN_INJECT,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_HC_FFN_DOWN_INJECT,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    agrilla_edit(archcpp "archcpp/hc-ffn-down-inject-traits" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    { LLM_TENSOR_ATTN_GATE,                              "blk.%d.attn_gate" },]==])
    set(ac_repl   [==[    { LLM_TENSOR_ATTN_GATE,                              "blk.%d.attn_gate" },
    { LLM_TENSOR_ATTN_QKV_GATE,                          "blk.%d.attn_qkv_gate" },]==])
    agrilla_edit(archcpp "archcpp/attn-qkv-gate-name" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    { LLM_TENSOR_SSM_ALPHA,                              "blk.%d.ssm_alpha" },]==])
    set(ac_repl   [==[    { LLM_TENSOR_SSM_ALPHA,                              "blk.%d.ssm_alpha" },
    { LLM_TENSOR_SSM_BETA_ALPHA_CAT,                     "blk.%d.ssm_beta_alpha" },]==])
    agrilla_edit(archcpp "archcpp/ssm-beta-alpha-cat-name" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    {LLM_TENSOR_ATTN_GATE,                  {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    set(ac_repl   [==[    {LLM_TENSOR_ATTN_GATE,                  {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_ATTN_QKV_GATE,              {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    agrilla_edit(archcpp "archcpp/attn-qkv-gate-traits" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    {LLM_TENSOR_SSM_ALPHA,                  {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    set(ac_repl   [==[    {LLM_TENSOR_SSM_ALPHA,                  {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},
    {LLM_TENSOR_SSM_BETA_ALPHA_CAT,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL_MAT}},]==])
    agrilla_edit(archcpp "archcpp/ssm-beta-alpha-cat-traits" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    { LLM_TENSOR_NEXTN_HNORM,                            "blk.%d.nextn.hnorm" },]==])
    set(ac_repl   [==[    { LLM_TENSOR_NEXTN_HNORM,                            "blk.%d.nextn.hnorm" },
    { LLM_TENSOR_NEXTN_HC_HEAD_NORM,                     "blk.%d.nextn.hc_head_norm" },
    { LLM_TENSOR_NEXTN_HC_HEAD_DOWN,                     "blk.%d.nextn.hc_head_down" },
    { LLM_TENSOR_NEXTN_HC_HEAD_UP,                       "blk.%d.nextn.hc_head_up" },]==])
    agrilla_edit(archcpp "archcpp/nextn-hc-head-name" "${ac_anchor}" "${ac_repl}")

    set(ac_anchor [==[    {LLM_TENSOR_NEXTN_HNORM,                {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL}},]==])
    set(ac_repl   [==[    {LLM_TENSOR_NEXTN_HNORM,                {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL}},
    {LLM_TENSOR_NEXTN_HC_HEAD_NORM,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL}},
    {LLM_TENSOR_NEXTN_HC_HEAD_DOWN,         {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL}},
    {LLM_TENSOR_NEXTN_HC_HEAD_UP,           {LLM_TENSOR_LAYER_REPEATING, GGML_OP_MUL}},]==])
    agrilla_edit(archcpp "archcpp/nextn-hc-head-traits" "${ac_anchor}" "${ac_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/llama-arch.cpp" "${archcpp}")


    # ---- 7) src/llama-model.h — merged weight fields on the qwen4exp layer
    file(READ "${fork_dir}/src/llama-model.h" modelh)

    set(mh_anchor [==[    struct ggml_tensor * hc_attn_inject = nullptr;]==])
    set(mh_repl   [==[    struct ggml_tensor * hc_attn_inject = nullptr;
    struct ggml_tensor * hc_attn_down_inject = nullptr;]==])
    agrilla_edit(modelh "modelh/hc-attn-down-inject" "${mh_anchor}" "${mh_repl}")

    set(mh_anchor [==[    struct ggml_tensor * hc_ffn_inject  = nullptr;]==])
    set(mh_repl   [==[    struct ggml_tensor * hc_ffn_inject  = nullptr;
    struct ggml_tensor * hc_ffn_down_inject = nullptr;]==])
    agrilla_edit(modelh "modelh/hc-ffn-down-inject" "${mh_anchor}" "${mh_repl}")

    set(mh_anchor [==[    struct ggml_tensor * wqkv_gate = nullptr;]==])
    set(mh_repl   [==[    struct ggml_tensor * wqkv_gate = nullptr;
    struct ggml_tensor * wqkv_z = nullptr;      // qwen4exp: merged [qkv | z] (standard HF GGUFs)]==])
    agrilla_edit(modelh "modelh/wqkv-z" "${mh_anchor}" "${mh_repl}")

    set(mh_anchor [==[    struct ggml_tensor * ssm_alpha = nullptr;]==])
    set(mh_repl   [==[    struct ggml_tensor * ssm_alpha = nullptr;
    struct ggml_tensor * ssm_beta_alpha_cat = nullptr; // qwen4exp: merged [beta | alpha]]==])
    agrilla_edit(modelh "modelh/ssm-beta-alpha-cat" "${mh_anchor}" "${mh_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/llama-model.h" "${modelh}")

    # ---- 8) src/models/qwen4exp.cpp — load the merged HC weights and use them
    file(READ "${fork_dir}/src/models/qwen4exp.cpp" q4exp)

    set(q4_anchor [==[        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { hc_dim }, 0);
        layer.hc_attn_down   = create_tensor(tn(LLM_TENSOR_HC_ATTN_DOWN,   "weight", il), { hc_dim, hc_lr }, 0);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, 0);
        layer.hc_attn_inject = create_tensor(tn(LLM_TENSOR_HC_ATTN_INJECT, "weight", il), { hc_dim, hc }, 0);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { hc_dim }, 0);
        layer.hc_ffn_down    = create_tensor(tn(LLM_TENSOR_HC_FFN_DOWN,    "weight", il), { hc_dim, hc_lr }, 0);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, 0);
        layer.hc_ffn_inject  = create_tensor(tn(LLM_TENSOR_HC_FFN_INJECT,  "weight", il), { hc_dim, hc }, 0);]==])
    set(q4_repl   [==[        // two HC modules per layer: before the token mixer, before the MoE.
        // standard HF GGUFs (ggml-org converter) write the down|inject weights as ONE
        // merged matrix [hc_dim, hc_lr + hc]; the separate legacy tensors stay as the
        // fallback for files written by the fork's own converter
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b,
                int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, 0);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, 0);
            }
        };
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, 0);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, 0);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);]==])
    agrilla_edit(q4exp "q4exp/hc-merged-loader" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { hc_dim }, 0);]==])
    set(q4_repl   [==[    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);]==])
    agrilla_edit(q4exp "q4exp/hc-head-norm-shape" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[    // flat [ple_head_dim, n_rows] gather target]==])
    set(q4_repl   [==[    // MTP/nextn block (blk.N beyond n_layer): present in standard HF GGUFs. AgrillaMoE
    // has no MTP graph, so its tensors are consumed (and unused) to balance the file.
    // Dims mirror the full-attention layers; the per-layer arrays are sized n_layer_all.
    for (int il = n_layer; il < n_layer_all; ++il) {
        const int f = TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL;
        const int64_t n_ff_exp_il = hparams.n_ff_exp_arr.empty() ? (n_ff / n_expert_used) : hparams.n_ff_exp_arr[il];
        const int64_t n_ff_shexp_il = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", il), { n_embd, n_embd_head_k * n_head * 2 }, f);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", il), { n_embd, n_embd_k_gqa }, f);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", il), { n_embd, n_embd_v_gqa }, f);
        create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, f);
        create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, f);
        create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, f);
        create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * hparams.indexer_head_size }, f);
        create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, hparams.indexer_head_size }, f);
        create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { hparams.indexer_head_size }, f);
        create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { hparams.indexer_head_size }, f);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,      "weight", il), { n_embd, n_expert }, f);
        create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,     "weight", il), { n_ff_exp_il, n_embd, n_expert }, f);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,     "weight", il), { n_embd, n_ff_exp_il, n_expert }, f);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,       "weight", il), { n_embd, n_ff_exp_il, n_expert }, f);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, f);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp_il }, f);
        create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp_il }, f);
        create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp_il, n_embd }, f);
        create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM, "weight", il), { n_embd, hc }, f | TENSOR_ALLOW_RESHAPE);
        create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,   "weight", il), { hc_lr, hc_dim }, f);
        create_tensor(tn(LLM_TENSOR_HC_ATTN_DOWN_INJECT, "weight", il), { hc_dim, hc_lr + hc }, f);
        create_tensor(tn(LLM_TENSOR_HC_FFN_NORM, "weight", il), { n_embd, hc }, f | TENSOR_ALLOW_RESHAPE);
        create_tensor(tn(LLM_TENSOR_HC_FFN_UP,   "weight", il), { hc_lr, hc_dim }, f);
        create_tensor(tn(LLM_TENSOR_HC_FFN_DOWN_INJECT, "weight", il), { hc_dim, hc_lr + hc }, f);
        create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", il), { 2 * n_embd, n_embd }, f);
        create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", il), { n_embd }, f);
        create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", il), { hc_dim }, f);
        create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, f | TENSOR_ALLOW_RESHAPE);
        create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, f);
        create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, f);
    }

    // flat [ple_head_dim, n_rows] gather target]==])
    agrilla_edit(q4exp "q4exp/nextn-consume" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[    ggml_tensor * z_2d = ggml_reshape_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);]==])
    set(q4_repl   [==[    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);]==])
    agrilla_edit(q4exp "q4exp/z-2d-view" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                &inject, il);]==])
    set(q4_repl   [==[        ggml_tensor * cur = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                &inject, il);]==])
    agrilla_edit(q4exp "q4exp/hc-mix-call-attn" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                &inject, il);]==])
    set(q4_repl   [==[        cur = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                &inject, il);]==])
    agrilla_edit(q4exp "q4exp/hc-mix-call-ffn" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);]==])
    set(q4_repl   [==[    ggml_tensor * cur = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, nullptr, -1);]==])
    agrilla_edit(q4exp "q4exp/hc-mix-call-head" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f / (float) hc));]==])
    set(q4_repl   [==[    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);]==])
    agrilla_edit(q4exp "q4exp/hc-combine-noscale" "${q4_anchor}" "${q4_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/models/qwen4exp.cpp" "${q4exp}")

    # ---- 9) src/models/models.h — build_hc_mix declaration with the merged weight
    file(READ "${fork_dir}/src/models/models.h" modelsh)

    set(msh_anchor [==[        ggml_tensor * build_hc_mix(
                    ggml_tensor * x,
                    ggml_tensor * w_norm,
                    ggml_tensor * w_down,
                    ggml_tensor * w_up,
                    ggml_tensor * w_inject,
                    ggml_tensor ** inject,
                            int   il);]==])
    set(msh_repl   [==[        ggml_tensor * build_hc_mix(
                    ggml_tensor * x,
                    ggml_tensor * w_norm,
                    ggml_tensor * w_down,
                    ggml_tensor * w_up,
                    ggml_tensor * w_inject,
                    ggml_tensor * w_down_inject,
                    ggml_tensor ** inject,
                            int   il);]==])
    agrilla_edit(modelsh "modelsh/hc-mix-decl" "${msh_anchor}" "${msh_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/models/models.h" "${modelsh}")

    # ---- 11) qwen4exp linear-attention merged weights of the standard HF GGUFs
    # attn_qkv_gate = [qkv | z] in one matrix; ssm_beta_alpha = [beta | alpha];
    # ssm_a is absent from the standard exports (DeltaNet constant A = -1)
    set(q4_anchor [==[        } else {
            layer.wqkv       = create_tensor(tn(LLM_TENSOR_ATTN_QKV,   "weight", il), { n_embd, key_dim * 2 + value_dim }, 0);
            layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,  "weight", il), { n_embd, value_dim }, 0);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, 0);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, 0);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, 0);
            layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,   "weight", il), { n_embd, n_v_heads }, 0);
            layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,  "weight", il), { n_embd, n_v_heads }, 0);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, 0);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, 0);
        }]==])
    set(q4_repl   [==[        } else {
            // standard HF GGUFs (ggml-org converter): qkv|z and beta|alpha come as ONE
            // merged matrix each; the separate legacy tensors stay as the fallback.
            // ssm_a is absent from the standard exports: the graph falls back to A = -1
            auto create_merged_ssm = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b,
                    int64_t n_in, int64_t n_a, int64_t n_b,
                    ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
                merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
                if (!merged) {
                    a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, 0);
                    b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, 0);
                }
            };
            create_merged_ssm(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, 0);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, 0);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            create_merged_ssm(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, 0);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, 0);
        }]==])
    agrilla_edit(q4exp "q4exp/ssm-merged-loader" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}]==])
    set(q4_repl   [==[    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}]==])
    agrilla_edit(q4exp "q4exp/build-qkvz-merged" "${q4_anchor}" "${q4_repl}")

    set(q4_anchor [==[    ggml_tensor * beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
    beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
    alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus]==])
    set(q4_repl   [==[    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    cb(alpha, "alpha", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    // standard HF GGUFs omit ssm_a: DeltaNet uses the constant A = -1
    ggml_tensor * ssm_a = model.layers[il].ssm_a;
    if (!ssm_a) {
        ssm_a = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), -1.0f);
    }

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, ssm_a);  // -A_log.exp() * softplus]==])
    agrilla_edit(q4exp "q4exp/beta-alpha-merged" "${q4_anchor}" "${q4_repl}")


    # ---- 10) src/models/qwen4exp.cpp — build_hc_mix with the merged down|inject path
    set(q4_anchor [==[ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [hc_dim] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    xn = ggml_mul(ctx0, xn, w_norm);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = build_lora_mm(w_down, xn);
    lo = ggml_silu(ctx0, ggml_scale(ctx0, lo, 1.0f / (float) hc));
    ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(w_up, lo));
    cb(gate, "hc_gate", il);

    ggml_tensor * gated = ggml_mul(ctx0, xn, gate);
    gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

    // collapse the streams by their mean
    ggml_tensor * mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
            ggml_row_size(gated->type, n_embd) * hc, 0);
    mixed = ggml_cont(ctx0, mixed);
    for (int64_t c = 1; c < hc; ++c) {
        ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc,
                ggml_row_size(gated->type, n_embd) * c);
        mixed = ggml_add(ctx0, mixed, s);
    }
    mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    cb(mixed, "hc_mixed", il);

    if (inject) {
        *inject = build_lora_mm(w_inject, xn);
        cb(*inject, "hc_inject", il);
    }

    return mixed;
}]==])
    set(q4_repl   [==[ggml_tensor * llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        ggml_tensor ** inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        if (inject) {
            *inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
            cb(*inject, "hc_inject", il);
        }
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(w_up, lo));
    cb(gate, "hc_gate", il);

    ggml_tensor * gated = ggml_mul(ctx0, xn, gate);
    gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

    // collapse the streams by their mean
    ggml_tensor * mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
            ggml_row_size(gated->type, n_embd) * hc, 0);
    mixed = ggml_cont(ctx0, mixed);
    for (int64_t c = 1; c < hc; ++c) {
        ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc,
                ggml_row_size(gated->type, n_embd) * c);
        mixed = ggml_add(ctx0, mixed, s);
    }
    mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject && inject) {
        *inject = build_lora_mm(w_inject, xn);
        cb(*inject, "hc_inject", il);
    }

    return mixed;
}]==])
    agrilla_edit(q4exp "q4exp/build-hc-mix" "${q4_anchor}" "${q4_repl}")

    agrilla_write_if_changed("${overlay_dir}/src/models/qwen4exp.cpp" "${q4exp}")

    # ---- 12) tools/server/server-common.cpp — experts/token nelle timings
    file(READ "${fork_dir}/tools/server/server-common.cpp" srvcommon)

    set(sc_anchor [==[#include "server-common.h"]==])
    set(sc_repl   [==[#include "server-common.h"
#include "agrilla-moe-ext.h"]==])
    agrilla_edit(srvcommon "srvcommon/include" "${sc_anchor}" "${sc_repl}")

    set(sc_anchor [==[    if (n_draft_tokens > 0) {
        base["draft_n"]          = n_draft_tokens;
        base["draft_n_accepted"] = n_draft_accepted;
    }]==])
    set(sc_repl   [==[    if (n_draft_tokens > 0) {
        base["draft_n"]          = n_draft_tokens;
        base["draft_n_accepted"] = n_draft_accepted;
    }

    base["moe_expansion_mode"] = agrilla::agrilla_moe_ext_mode_string();
    const double agrilla_ept = agrilla::agrilla_moe_ext_current_ept();
    if (agrilla_ept > 0.0) {
        base["moe_experts_per_token"] = agrilla_ept;

    // active parameters per token over the whole model: base (stock top-K,
    // env AGRILLA_BASE_PARAMS_B, default 3.0 = Qwen4-35B-A3B) plus the extra
    // kept experts of the expanded layers at their real routed-expert weight
    // (3 * n_embd * n_ff_exp per expert and layer, from the model dims)
    const double agrilla_ppt = agrilla::agrilla_moe_ext_params_per_token_billions();
    if (agrilla_ppt > 0.0) {
        base["params_per_token_billions"] = std::round(agrilla_ppt * 100.0) / 100.0;
    }
    }]==])
    agrilla_edit(srvcommon "srvcommon/to-json" "${sc_anchor}" "${sc_repl}")

    # per-request MoE expansion override: parse the moe_* body fields of
    # /v1/chat/completions and install the process-wide override (applied by
    # the context at the next decode)
    set(sc_anchor [==[    inputs.force_pure_content = opt.force_pure_content;]==])
    set(sc_repl   [==[    // AgrillaMoE: per-request MoE expansion override ("moe_*" fields)
    {
        agrilla::agrilla_moe_request moe_req;
        auto moe_flag = [&](const char * key) {
            return body.contains(key) && body.at(key).is_boolean() && body.at(key).get<bool>();
        };
        if (moe_flag("moe_reset"))        { moe_req.reset   = true; moe_req.present = true; }
        if (moe_flag("moe_no_expansion")) { moe_req.off     = true; moe_req.present = true; }
        if (body.contains("moe_experts") && body.at("moe_experts").is_number()) {
            moe_req.experts = body.at("moe_experts").get<int>();
            moe_req.present = true;
        }
        if (body.contains("moe_expert_threshold") && body.at("moe_expert_threshold").is_number()) {
            moe_req.threshold = body.at("moe_expert_threshold").get<float>();
            moe_req.present = true;
        }
        if (body.contains("moe_expert_layer_start") && body.at("moe_expert_layer_start").is_number()) {
            moe_req.layer_start = body.at("moe_expert_layer_start").get<int>();
            moe_req.present = true;
        }
        if (body.contains("moe_expert_layer_end") && body.at("moe_expert_layer_end").is_number()) {
            moe_req.layer_end = body.at("moe_expert_layer_end").get<int>();
            moe_req.present = true;
        }
        if (body.contains("moe_liquid") && body.at("moe_liquid").is_boolean()) {
            moe_req.liquid  = body.at("moe_liquid").get<bool>() ? 1 : 0;
            moe_req.present = true;
        }
        if (body.contains("moe_liquid_rules") && body.at("moe_liquid_rules").is_string()) {
            moe_req.liquid_rules = body.at("moe_liquid_rules").get<std::string>();
            moe_req.present = true;
        }
        if (body.contains("moe_liquid_index") && body.at("moe_liquid_index").is_string()) {
            moe_req.liquid_index = body.at("moe_liquid_index").get<std::string>();
            moe_req.present = true;
        }
        if (body.contains("moe_attn_filter") && body.at("moe_attn_filter").is_string()) {
            moe_req.attn_filter = body.at("moe_attn_filter").get<std::string>();
            moe_req.present = true;
        }
        if (moe_req.present) {
            agrilla::agrilla_moe_ext_set_request(moe_req);
        }
    }

    inputs.force_pure_content = opt.force_pure_content;]==])
    agrilla_edit(srvcommon "srvcommon/request-override" "${sc_anchor}" "${sc_repl}")

    # per-request prefill pause: "moe_no_prefill": true|false
    set(sc_anchor [==[        if (moe_req.present) {
            agrilla::agrilla_moe_ext_set_request(moe_req);
        }
    }]==])
    set(sc_repl   [==[        if (body.contains("moe_no_prefill") && body.at("moe_no_prefill").is_boolean()) {
            moe_req.no_prefill = body.at("moe_no_prefill").get<bool>() ? 1 : 0;
            moe_req.present    = true;
        }
        if (moe_req.present) {
            agrilla::agrilla_moe_ext_set_request(moe_req);
        }
    }]==])
    agrilla_edit(srvcommon "srvcommon/no-prefill" "${sc_anchor}" "${sc_repl}")

    agrilla_write_if_changed("${overlay_dir}/tools/server/server-common.cpp" "${srvcommon}")

    # ---- 13) tools/server/server-context.cpp — per-decode prefill phase note
    file(READ "${fork_dir}/tools/server/server-context.cpp" srvctx)

    set(scx_anchor [==[#include "server-context.h"]==])
    set(scx_repl   [==[#include "server-context.h"
#include "agrilla-moe-ext.h"]==])
    agrilla_edit(srvctx "srvctx/include" "${scx_anchor}" "${scx_repl}")

    set(scx_anchor [==[        llama_batch batch_view;
        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);]==])
    set(scx_repl   [==[        // AgrillaMoE: per-decode prefill phase note (--moe-no-prefill pauses the
        // expansion while the batch processes only prompt tokens). a batch with
        // only prompt-processing slots is prefill; any generating slot makes it
        // a generation batch. STARTED slots count as prompt: their tokens are
        // added in this same update_slots pass.
        {
            int agrilla_prompt_slots = 0;
            int agrilla_gen_slots    = 0;
            for (auto & agrilla_slot : slots) {
                if (!agrilla_slot.is_processing()) {
                    continue;
                }
                if (agrilla_slot.state == SLOT_STATE_PROCESSING_PROMPT ||
                    agrilla_slot.state == SLOT_STATE_STARTED) {
                    agrilla_prompt_slots++;
                } else {
                    agrilla_gen_slots++;
                }
            }
            agrilla::agrilla_moe_ext_note_prefill(agrilla_prompt_slots > 0 && agrilla_gen_slots == 0);
        }

        llama_batch batch_view;
        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);]==])
    agrilla_edit(srvctx "srvctx/prefill-note" "${scx_anchor}" "${scx_repl}")

    agrilla_write_if_changed("${overlay_dir}/tools/server/server-context.cpp" "${srvctx}")

    set(${out_var} "${overlay_dir}" PARENT_SCOPE)
endfunction()

# only touches the file when its content really changes, so the build system
# does not recompile the two patched translation units at every configure
function(agrilla_write_if_changed path content)
    set(old "")
    if (EXISTS "${path}")
        file(READ "${path}" old)
    endif()
    if (NOT old STREQUAL content)
        file(WRITE "${path}" "${content}")
    endif()
endfunction()
