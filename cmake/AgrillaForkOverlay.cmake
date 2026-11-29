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
                agrilla_f MATCHES "^src/llama-context\\.cpp$")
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
    // the layers of its bands; inside a layer-loop repetition the routing is native
    const agrilla::agrilla_liquid_band * agrilla_liquid = nullptr;
    if (!cparams.warmup && gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX) {
        agrilla_liquid = agrilla::agrilla_moe_liquid_band_for(il, n_expert_used, n_expert);
    }
    const bool agrilla_moe_static = cparams.moe_experts > 0 && !agrilla::agrilla_moe_liquid_cfg().enabled;
    const bool moe_expand =
        !cparams.warmup &&
        !agrilla::agrilla_moe_loop_in_pass() &&
        (agrilla_moe_static || agrilla_liquid != nullptr) &&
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
        const int agrilla_stats = agrilla::agrilla_moe_ext_setup((int) hparams.n_layer(), (int) hparams.n_expert,
                (int) hparams.n_expert_used_max());
        if (agrilla_stats >= 0) {
            cparams.moe_stats_every = (uint32_t) agrilla_stats;
        }
    }

    // TODO: more generic
]==])
    agrilla_edit(context "context/setup" "${cx_anchor}" "${cx_repl}")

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

    # ---- 4) scripts/ui-assets.cmake: make UI embed non-fatal when assets are incomplete
    # The fork's tools/ui/dist has stale assets that lack bundle[hash].js/css, which
    # causes llama-ui-embed to fail. Since AgrillaMoE doesn't need the embedded UI
    # (it's a CLI server), we relax the embed step: if assets are missing the
    # required bundle files, emit empty ui.cpp/ui.h instead of failing.
    file(READ "${fork_dir}/scripts/ui-assets.cmake" uia)
    set(uia_anchor [==[function(emit_files dist_dir)
    # If gzip is requested, compress every asset into a parallel _gzip/ tree
    # the structure stays the same; for ex: /abc/def --> /_gzip/abc/def
    # embed.cpp will check for _gzip and will pick it up
    if(LLAMA_UI_GZIP AND EXISTS "${dist_dir}/index.html")
        find_program(GZIP_EXECUTABLE gzip)
        if(NOT GZIP_EXECUTABLE)
            message(WARNING "UI: LLAMA_UI_GZIP requested but gzip not found, embedding uncompressed")
        else()
            set(gzip_dir "${dist_dir}/_gzip")
            file(REMOVE_RECURSE "${gzip_dir}")
            file(GLOB_RECURSE all_files RELATIVE "${dist_dir}" "${dist_dir}/*")
            foreach(f ${all_files})
                get_filename_component(dst_dir "${gzip_dir}/${f}" DIRECTORY)
                file(MAKE_DIRECTORY "${dst_dir}")
                execute_process(
                    COMMAND "${GZIP_EXECUTABLE}" -c "${dist_dir}/${f}"
                    OUTPUT_FILE "${gzip_dir}/${f}"
                    RESULT_VARIABLE gz_rc
                )
                if(NOT gz_rc EQUAL 0)
                    message(FATAL_ERROR "UI: gzip failed for ${f}")
                endif()
            endforeach()
            message(STATUS "UI: gzip compression applied (${gzip_dir})")
        endif()
    endif()

    set(args "${UI_CPP}" "${UI_H}")
    if(EXISTS "${dist_dir}/index.html")
        list(APPEND args "${dist_dir}")
    endif()

    execute_process(
        COMMAND "${LLAMA_UI_EMBED}" ${args}
        RESULT_VARIABLE rc
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "UI: llama-ui-embed failed (${rc})")
    endif()
endfunction()]==])
    set(uia_repl   [==[function(emit_files dist_dir)
    # If gzip is requested, compress every asset into a parallel _gzip/ tree
    # the structure stays the same; for ex: /abc/def --> /_gzip/abc/def
    # embed.cpp will check for _gzip and will pick it up
    if(LLAMA_UI_GZIP AND EXISTS "${dist_dir}/index.html")
        find_program(GZIP_EXECUTABLE gzip)
        if(NOT GZIP_EXECUTABLE)
            message(WARNING "UI: LLAMA_UI_GZIP requested but gzip not found, embedding uncompressed")
        else()
            set(gzip_dir "${dist_dir}/_gzip")
            file(REMOVE_RECURSE "${gzip_dir}")
            file(GLOB_RECURSE all_files RELATIVE "${dist_dir}" "${dist_dir}/*")
            foreach(f ${all_files})
                get_filename_component(dst_dir "${gzip_dir}/${f}" DIRECTORY)
                file(MAKE_DIRECTORY "${dst_dir}")
                execute_process(
                    COMMAND "${GZIP_EXECUTABLE}" -c "${dist_dir}/${f}"
                    OUTPUT_FILE "${gzip_dir}/${f}"
                    RESULT_VARIABLE gz_rc
                )
                if(NOT gz_rc EQUAL 0)
                    message(FATAL_ERROR "UI: gzip failed for ${f}")
                endif()
            endforeach()
            message(STATUS "UI: gzip compression applied (${gzip_dir})")
        endif()
    endif()

    set(args "${UI_CPP}" "${UI_H}")
    # AgrillaMoE: if dist_dir has index.html but lacks the required bundle files
    # (stale assets from the fork), don't fail - emit empty ui.cpp/ui.h instead.
    set(agrilla_ui_has_bundle FALSE)
    if(EXISTS "${dist_dir}/index.html")
        file(GLOB agrilla_bundle_js "${dist_dir}/_app/immutable/entry/bundle.*.js")
        file(GLOB agrilla_bundle_css "${dist_dir}/_app/immutable/assets/bundle.*.css")
        file(GLOB agrilla_workbox_js "${dist_dir}/_app/immutable/chunks/workbox.*.js")
        if(agrilla_bundle_js AND agrilla_bundle_css AND agrilla_workbox_js)
            set(agrilla_ui_has_bundle TRUE)
        endif()
    endif()
    if(EXISTS "${dist_dir}/index.html" AND agrilla_ui_has_bundle)
        list(APPEND args "${dist_dir}")
    endif()

    execute_process(
        COMMAND "${LLAMA_UI_EMBED}" ${args}
        RESULT_VARIABLE rc
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "UI: llama-ui-embed failed (${rc})")
    endif()
endfunction()]==])
    agrilla_edit(uia "uia/emit-files-lenient" "${uia_anchor}" "${uia_repl}")
    agrilla_write_if_changed("${overlay_dir}/scripts/ui-assets.cmake" "${uia}")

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
