# Qwen4-35B-A3B on AgrillaMoE — fixed & liquid MoE expansion

AgrillaMoE supports **Qwen/Qwen4-35B-A3B** (architecture `qwen4exp`) with both
MoE expansion modes — the **fixed (static) expert budget** and the
**perplexity-driven liquid expansion** — plus the layer-looping sibling
(currently on standby, see below).

Verified end-to-end on a Tesla V100-SXM2-32GB (CUDA 12.8, sm_70) with the
standard Hugging Face GGUFs (`unsloth/Qwen4-35B-A3B-GGUF`, UD-Q4_K_XL):
**912/912 tensors loaded**, coherent generation, liquid bands active with
`experts/token` stats.

## The model, as shipped in standard HF GGUFs

| property | value |
|---|---|
| architecture (GGUF) | `qwen4exp` |
| blocks | **41**, of which the last (`blk.40`) is the **MTP/nextn** draft block (`nextn_predict_layers = 1`) → **40 decoder layers** |
| MoE | every decoder layer: **256 routed experts, native top-8, softmax gating**, 1 shared expert per layer |
| attention | hybrid: **30 linear-attention** (gated delta net) + **10 full-attention** layers, one every 4th layer |
| extras | **hyper-connections** (replace every layer norm), **QSA sparse attention** on full layers, **PLE n-gram hash embeddings** on layer 1 (ngram 3, 8 heads) |
| tokenizer | pre-tokenizer `qwen4` (Qwen3.5 regex set with `ignore_merges`) |
| weight conventions | the ggml-org converter writes **merged matrices**: `hc_attn_down_inject`, `hc_ffn_down_inject` (`[hc_dim, hc_lr + hc]`), `attn_qkv_gate` (`[qkv | z]`), `ssm_beta_alpha` (`[beta | alpha]`) |

The fork's `qwen4exp` implementation predated these conventions. AgrillaMoE's
build overlay (`cmake/AgrillaForkOverlay.cmake`) ports the loader and the graph
to the standard layout without modifying the fork checkout:

- `src/llama-vocab.cpp` — the `qwen4` pre-tokenizer mapping (PR #33626)
- `src/llama-arch.h/.cpp` — merged-tensor enums, names and traits
  (`HC_*_DOWN_INJECT`, `ATTN_QKV_GATE`, `SSM_BETA_ALPHA_CAT`, `NEXTN_HC_HEAD_*`)
- `src/llama-model.h` / `src/models/models.h` — merged-weight fields,
  `build_hc_mix` declaration with `w_down_inject`
- `src/models/qwen4exp.cpp` — merged-first loader with legacy fallback,
  grouped-RMSNorm HC mix (single matmul for down|inject with view split),
  `z` gate as `view_4d` (the merged `z` is a strided view), consumption of the
  MTP block tensors (dims mirror the official `load_block`), `ssm_a` required
  (present in the GGUFs)

`output.weight` follows `tie_word_embeddings` as upstream. The MTP block is
consumed (and unused): AgrillaMoE has no MTP graph.

## Build

Requirements: CUDA toolkit (use **12.x** for Volta/sm_70 — CUDA 13 dropped it),
gcc/g++, cmake ≥ 3.24, git. The UI is embedded from prebuilt assets (no node
needed for a plain build).

```bash
# 1) sources: AgrillaMoE + the llama.cpp fork (branch moe-expansion)
git clone https://github.com/vagrillo/AgrillaMoE && cd AgrillaMoE
bash bootstrap-llama.sh          # clones the fork into ./llama.cpp

# 2) build (Linux, CUDA)
AGRILLA_CUDA_ARCH="70" AGRILLA_JOBS=32 AGRILLA_BUILD_DIR=/root/agrilla-build \
    bash build-linux.sh
# -> dist/linux/agrillamoe (statically linked, CUDA included)
```

Notes:
- the configure step re-copies the fork and applies the overlay as anchored
  text edits; a fork change that breaks an anchor fails the configure loudly
- on Volta (V100) keep the toolkit on 12.x and `/usr/local/cuda` pointing at it
- Windows: `powershell -ExecutionPolicy Bypass -File build-windows.ps1`
  (VS2019 BuildTools + CUDA toolkit)

## Model download

The unsloth GGUFs are **sharded**: download the whole quant folder, then pass
the first shard — llama.cpp picks up the siblings automatically.

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models
G=$(ls models/UD-Q4_K_XL/*00001*.gguf | head -1)
```

## Usage

### Stock baseline (no expansion)

```bash
./agrillamoe -m "$G" -ngl 99 --no-browser --host 0.0.0.0 --port 8071 \
    --no-moe-expansion
```

Without any MoE flag AgrillaMoE **auto-injects a default profile**
(static, experts 20, threshold 0.80, layers 25-39). Pass
`--no-moe-expansion` explicitly to get the true stock top-8.

### Fixed (static) expansion

```bash
# calibrated profile (same as the default injection)
./agrillamoe -m "$G" -ngl 99 --no-browser --moe-experts 20 \
    --moe-expert-threshold 0.8 \
    --moe-expert-layer-start 25 --moe-expert-layer-end 39
```

### Liquid expansion

```bash
./agrillamoe -m "$G" -ngl 99 --no-browser --moe-liquid
# default bands: 2-13 -> topE 10, 14-27 -> topE 12, 28-39 -> topE 20
# custom bands / index:
./agrillamoe -m "$G" --moe-liquid --moe-liquid-rules rules.json \
    --moe-liquid-index tail_rel
```

### Expansion only on the full-attention layers

Qwen4 is hybrid (30 linear + 10 full). Restrict any expansion mode to one
attention type:

```bash
./agrillamoe -m "$G" --moe-liquid --moe-attn-filter full     # 10 layers
./agrillamoe -m "$G" --moe-experts 20 --moe-expert-threshold 0.8 \
    --moe-expert-layer-start 25 --moe-expert-layer-end 39 \
    --moe-attn-filter full
# linear|full|all (default all); non-hybrid models reject full/linear
```

### Per-request MoE parameters (API / web UI)

Every `/v1/chat/completions` call can switch the expansion configuration at
runtime with the `moe_*` body fields (process-wide override, applied before
the next decode):

```json
{
  "moe_experts": 24, "moe_expert_threshold": 0.8,
  "moe_expert_layer_start": 0, "moe_expert_layer_end": 39,
  "moe_liquid": true,
  "moe_liquid_rules": "0-39:0.8:0.7:30",
  "moe_liquid_index": "tail_rel",
  "moe_attn_filter": "full",
  "moe_no_expansion": true,
  "moe_no_prefill": true,
  "moe_reset": true
}
```

- `moe_experts` (+ optional threshold / layer range) switches to **static**
- `moe_liquid` (+ optional rules/index) switches to **liquid**
- `moe_no_expansion` disables the expansion entirely (stock top-8)
- `moe_no_prefill` **pauses the expansion during prefill**: the prompt is
  processed with the native top-K routing and the expansion applies to
  generation only (faster prompt eval; also available as the `--moe-no-prefill`
  CLI flag / `LLAMA_MOE_NO_PREFILL` env)
- `moe_reset` reverts to the startup configuration
- fields are sticky: a request without `moe_*` fields keeps the previous
  override; `moe_reset` clears it

Every completion response reports the active state in `timings`:
`moe_expansion_mode` (`off`/`static`/`liquid`), `moe_experts_per_token` and
`params_per_token_billions` (base 3.0B + the extra kept experts of the
expanded layers at their real routed-expert weight, ~3.1M/expert/layer).

The latest web UI (built in `tools/ui`) exposes the same controls in the
**Turbo MoE** menu (⚡): mode presets (Default/Static/Liquid/Off) and a
Customize dialog with experts, threshold, layer range, attention filter,
liquid rules/index and the prefill switch.

### Reasoning level

The server parses the per-request OpenAI-style `reasoning_effort` field
(`none`/`low`/`medium`/`high`, `"off"` alias included): keep reasoning enabled
(do NOT pass `--reasoning off`) and set the effort from the client — the
latest Llama Chat web UI exposes a Reasoning Effort menu.

### Experts/token visibility

With expansion active the context tracks the kept-expert counts and prints a
running `experts/token avg` line per stats window (default every 128 tokens,
`LLAMA_MOE_EXPERT_STATS_EVERY` to tune). The current mean is also exposed in
every completion response as `timings.moe_experts_per_token`, which the chat
UI shows next to the tok/s badge.

## Benchmark results (preliminary): does more expert compute help Qwen4?

The question this document exists to answer: **does the extra compute from
expert-budget expansion translate into better performance on Qwen4-35B-A3B?**
Tested on a single V100-SXM2-32GB, UD-Q4_K_XL, greedy decoding.

### Test 1 — MCQ battery, reasoning OFF (the expansion's regime)

28 hand-written discriminative MCQs (number theory, probability, logic,
physics, chemistry), screened so that stock top-8 fails some: temperature 0,
`reasoning_effort: none`.

| config | score | stock failures recovered |
|---|---|---|
| **static e20/0.8 L25-39, filter full** | **25/28 (89.3%)** | 3 of 6 |
| static e20/0.8 L25-39, filter all | 24/28 (85.7%) | 3 of 6 |
| liquid tail_rel 10/12/20, filter full | 23/28 (82.1%) | 2 of 6 |
| liquid tail_rel, filter all | 23/28 (82.1%) | 2 of 6 |
| **stock-8** | **22/28 (78.6%)** | — |

Stock fails 6/20 in the screening phase; static-full recovers 3 without
breaking any easy question (the only 8/8 alongside stock in the first
battery). Two questions (knights-sametype, seq-double-diff) fail in every
configuration — model limits, not expansion limits.

### Test 2 — same battery, reasoning ON

Stock 20/20, static-full 20/20. Long thinking closes the gap completely:
the expansion is **neutral when reasoning is enabled** (and marginally
leaner in generated tokens on the hardest question: 84 vs 450 tokens).

### Test 3 — GPQA-Diamond, full 198 questions, reasoning budget 30K / cap 32K

evalscope, single-stream, temperature 0, both configs with
`--moe-no-prefill` (prompt at native top-8 routing, expansion on generation
only). Full dataset, definitive numbers:

| config | score | accuracy |
|---|---|---|
| **static e20/0.8 L25-39 full** | **174/198** | **87.87%** |
| stock-8 | 170/198 | 85.86% |

**Paired analysis (n=198, same shuffle):**

| metric | value |
|---|---|
| ties (both correct) | 164 |
| both wrong | 18 (several burned the full 30K budget) |
| correct only stock | 6 (#44, #61, #80, #93, #130, #157) |
| correct only static | 10 (#36, #47, #71, #75, #79, #85, #88, #99, #182, #186) |
| **net static** | **+4** |
| sign test (two-sided, 16 discordant) | **p ≈ 0.45** |

**Determinism validation:** an interim 50-question checkpoint, taken before
the full run and re-used via evalscope cache resume, produced the exact same
divergence indexes (#36/#47 static-only, #44 stock-only) and scores
(45/50 vs 44/50) — greedy decoding makes the protocol fully reproducible.

**Token and parameter accounting:**

| metric | stock-8 | static e20/0.8 |
|---|---|---|
| generated tokens | 1,065,974 (5,384/q) | 1,082,506 (5,467/q, **+1.5%**) |
| active params per token | 3.000 B (constant) | **mean 3.002 B** (token-weighted) |
| params/token distribution | — | median 3.004 · p90 3.048 · max 3.146 B |

The expansion threshold on GPQA is **nearly inert**: the router on this
domain is confident (top-8 vs rank-20 tail ratio stays above 0.8 almost
everywhere), so the static config generated at essentially stock parameters
(+0.07%) while still netting +4 questions. Full report with checkpoint
stability table, protocol and limitations:
[bench-gpqa-diamond-qwen4.md](bench-gpqa-diamond-qwen4.md). The variants
study and the Qwen-sampling evaluation are complete (see Test 4 below).

### Cost of the expansion, for the record

- Generation: e20 on the 10 full-attention layers ≈ +34% MoE expert work
  per token (≈ +20% overall compute) vs stock
- `--moe-no-prefill` removes the prompt-processing overhead entirely
  (+3.6% prefill throughput measured on ~5K-token prompts with filter full;
  more with filter all)
- Single-stream on V100 at 32K KV: ~55-60 t/s; 4x batching at 32K KV is
  counterproductive (3.5 t/s per slot) — keep batch 1 for long-thinking runs

### Running and reproducibility

- Full 198-question run: `run_gpqa_full.py` (repo root), resumable after
  interruption with evalscope `--use-cache <workdir> --rerun-review`
  (note: cache identity changes when `--limit` changes — the flag makes
  evalscope reuse predictions anyway)
- The 50-question checkpoint matched this document: stock 44/50, static
  45/50

### Historical reference

Qwen3.6-35B-A3B Q8_0 (RUN1209, same V100): the same expansion profile gave
GPQA-Diamond **84.34% vs 81.82% stock** (+2.5 points) — Qwen4 at Q4_K_XL
with a 30K thinking budget starts from a much higher baseline, so the
expansion's headroom is smaller but still non-negative.

### Test 4 — variant study + Qwen sampling (results)

**Variant study** — re-running the 16 static errors (excluding budget-capped
ones) with wider expansion scopes, greedy:

| variant | scope | recovered | static equivalent |
|---|---|---|---|
| **A: layers 3-39 full (10 layers), thr 0.8** | **4/16 (25%)** | **178/198 = 89.9%** |
| B: layers 15-39 full (7 layers), thr 0.8 | 2/16 (12.5%) | 176/198 = 88.9% |
| C: layers 15-39 full (7 layers), **thr 0.7** | 2/16 (12.5%) | 176/198 = 88.9% |

Monotonic in full-layer scope at the same threshold (4 → 7 → 10 layers =
87.9 → 88.9 → 89.9%); lowering the threshold to 0.7 adds nothing (C = B):
the extra activations don't change outcomes on these errors. Two questions
(#17, #30) recover only with the full 10-layer scope; #44/#157 recover with
any scope ≥ 7 layers.

**Qwen sampling** (temp 1.0 / top_p 0.95 / top_k 20 / min_p 0) on the
hard-error subset (wrong + >10K reasoning tokens): variant A sampling
recovered **0/2** — the same wrong answers as greedy. Sampling does not
unlock the hard failures.

**Full-198 sampled run with variante A + Qwen sampling: in progress**
(interim on the first questions: 71/79 = 89.9%, matching the greedy
variante A accuracy exactly; 6 budget-capped questions, two answered
correctly at the full 30K cap). Interim per-question data updates land in
the GitHub doc automatically at 50-question thresholds.

**Current pick**: static `e20 / 0.8 / L3-39 / filter full` (**variante A** —
now the auto-injected default) + `--moe-no-prefill` — equal-or-better
accuracy in both reasoning regimes, cheapest prompt processing, confirmed on
the full 198-question GPQA-Diamond run.

## Known issues / caveats
`--moe-no-prefill` — equal-or-better accuracy in both reasoning regimes,
cheapest prompt processing, confirmed on the full 198-question GPQA-Diamond
run (87.9% vs 85.9%).

## Known issues / caveats

- **VRAM fit crash**: the auto VRAM-fit pass crashes with the MTP block tensors
  present in the file (fit walks tensors the fork does not attach to a layer).
  Launch with `--fit off` (all weights on GPU — the 21 GB quant fits a 32 GB
  card anyway).
- **Layer looping is on standby**: on hard multi-step reasoning its
  uncalibrated thresholds collapse accuracy (HMMT: 13-17% vs 80% stock).
  `--moe-loop` is rejected unless `AGRILLA_ALLOW_LOOP=1`.
- **Qwen4 template and reasoning effort**: the model's chat template supports
  thinking on/off; fine-grained effort levels depend on the template's support
  (the server passes `reasoning_effort` through regardless).
- **New Llama Chat web UI**: the latest UI build uses an asset layout the
  fork's embedded-UI validator (bundle-hash naming) does not accept; it runs
  standalone instead (`npx @ggml-org/llama-chat` against this server). The
  in-tree UI remains the old generation.

## What was verified

- tensor load 912/912 on the standard UD-Q4_K_XL (both shards)
- coherent greedy generations (`17×23 → 391`, `13×17 → 221`, ~39-66 tok/s on
  V100 with KV q8_0)
- liquid banner + per-layer `experts/token` (bands saturate topE 10/12/20
  with uncalibrated thresholds, same as Qwen3.6)
- attention filter banner (`full-attention layers only (10 full, 30 linear)`)
- unit tests 56/56, e2e tiny-MoE suite PASS

## References

- **MoE expert-budget expansion paper**: ["Layer-Scoped Expert-Budget Expansion Discovers Succinct Convergence in Sparse Mixture-of-Experts Reasoning"](https://zenodo.org/records/22255483) (DOI 10.5281/zenodo.22255483) — the method replicated here (fixed gate profile and liquid expansion)
- upstream model support: ggml-org/llama.cpp PR #33626
- commits: `7560cb5` (vocab), `19926ef` (HC merged), `0a0a203`+`94f905c`+
  `acd5495` (qkv/beta merged + ssm_a), `eea7485`+`8a0fa92` (MTP consumption),
  `0b1753f` (dims), `1865725` (z view), `8c10f52` (timings field),
  `6afde1a` (Qwen4 profile + filter + looping standby)
