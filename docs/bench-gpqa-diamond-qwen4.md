# GPQA-Diamond: stock vs MoE-expansion on Qwen4-35B-A3B — full 198-question run

*Model: Qwen4-35B-A3B (UD-Q4_K_XL) · single V100-SXM2-32GB · greedy decoding
· reasoning budget 30,000 tokens / cap 32,768 · evalscope `gpqa_diamond` ·
December 2026*

## Executive summary

The full GPQA-Diamond benchmark (198 questions) was run twice with an
identical protocol — same shuffle, same prompts, temperature 0, 30K-token
thinking budget — comparing the model's **native top-8 routing** against the
AgrillaMoE **static expert expansion** (`experts 20, threshold 0.80, layers
25-39, full-attention layers only`), with the prompt processed at native
routing on both sides (`--moe-no-prefill`).

| config | score | accuracy |
|---|---|---|
| **static e20/0.8 L25-39 filter-full** | **174/198** | **87.87%** |
| stock-8 | 170/198 | 85.86% |

**Takeaways**

1. Expert-budget expansion is **non-negative on a domain where the router is
   confident**: the expansion threshold (keep while `p ≥ 0.8 × p(rank 20)`)
   fired so rarely that the average active-parameter count stayed at
   **3.002B vs 3.000B stock (+0.07%)** — yet the static config still answered
   4 more questions correctly.
2. **Compute-on-demand confirmed**: expansion cost materializes only where
   the router is uncertain (windows reached 3.146B active params) and
   disappears on confident domains — the paper's thesis, observed in the wild.
3. Difference on 198 questions is **not statistically significant**
   (sign test p ≈ 0.45, 16 discordant pairs), but the sign is stable across
   every checkpoint of the run (+1 → +2 → +4) and across all other tests of
   the session (MCQ battery with reasoning off: 25/28 vs 22/28).

## Protocol

| element | value |
|---|---|
| model | Qwen4-35B-A3B, unsloth UD-Q4_K_XL (~21 GB), 40 decoder layers, 256 experts, native top-8, hybrid 30 linear + 10 full attention |
| hardware | 1× Tesla V100-SXM2-32GB, CUDA 12.8 (sm_70) |
| decoding | greedy (temperature 0), `max_tokens 32768`, single-stream (batch 1) |
| thinking | fork `--reasoning-budget 30000` with exhaustion nudge message |
| expansion | static: keep experts while `p ≥ 0.8 × p(rank 20)`, up to 20, decay on extra ranks; layers 25-39 ∩ full-attention = **4 layers (27/31/35/39)** |
| prompt handling | `--moe-no-prefill` on both configs (prefill at native routing) |
| harness | evalscope `gpqa_diamond`, batch 1, fixed shuffle |
| runtime | ~3.6 h per config, sequential |

Note on batching: 4x parallel decoding at 32K KV on a V100 collapses to
3.5 t/s per slot (14 t/s aggregate vs ~60 single-stream) — single-stream is
strictly better for long-thinking runs on this card.

## Results

| config | correct | accuracy |
|---|---|---|
| **static 25-39 full + no-prefill** | **174/198** | **87.87%** |
| stock-8 | 170/198 | 85.86% |

### Paired analysis (same shuffle, same 198 questions)

| metric | value |
|---|---|
| ties (both correct) | 164 |
| both wrong | 18 |
| correct only stock | 6 (#44, #61, #80, #93, #130, #157) |
| correct only static | 10 (#36, #47, #71, #75, #79, #85, #88, #99, #182, #186) |
| **net static** | **+4** |
| sign test (two-sided, 16 discordant) | **p ≈ 0.45** |

The divergence indexes #36/#47/#44 were already visible, identically, in the
interim 50-question checkpoint — the protocol is deterministic and
reproducible across runs and resume boundaries.

### Checkpoint stability of the paired margin

| common questions | net static |
|---|---|
| 10 | 0 |
| 33 | 0 |
| 50 | +1 |
| 81 | +2 |
| 115 | +4 |
| **198** | **+4** |

## Token and parameter economics

| metric | stock-8 | static e20/0.8 |
|---|---|---|
| generated tokens (198 q) | 1,065,974 (5,384/q) | 1,082,506 (5,467/q, **+1.5%**) |
| active params per token | 3.000 B (constant) | **mean 3.002 B** (weighted) |
| params/token distribution | — | median 3.004 · p10 2.961 · p90 3.048 · min 2.958 · max 3.146 |
| questions hitting the 30K budget | 10 | 11 |

The expansion on GPQA is nearly inert: the mean extra kept experts on the 4
expanded layers is ~0.2 per token. Its cost materializes only on the small
minority of windows where the router is uncertain (max window: 3.146B active
params, i.e. ~12.6 experts per expanded layer). On a different domain — the
28-question MCQ battery with reasoning **off** — the same expansion showed
its value: **static 25/28 vs stock 22/28**, with reasoning on both configs
converge (20/20).

For comparison, on Qwen3.6-35B-A3B Q8_0 (RUN1209 reference, same GPU): the
same expansion profile scored GPQA-Diamond **84.34% vs 81.82% stock**
(+2.5 points at a lower baseline).

## Limitations

- One seed, greedy decoding: single deterministic pass per config
- One GPU (V100); 4x batching was not used (counterproductive at 32K KV on
  this card — 3.5 t/s/slot vs ~60 single-stream)
- The static scope here is the 4 full-attention layers inside 25-39; the
  variants study on the model's own errors is complete: full scope (10
  layers, 3-39) recovers 4/16 errors (89.9% equivalent), 7 layers 2/16
  (88.9%), threshold 0.7 adds nothing — see the variant study + sampling
  results in [docs/qwen4-35b-a3b-moe-expansion.md](qwen4-35b-a3b-moe-expansion.md) (Test 4)
- Sampling with Qwen-recommended parameters (temp 1.0, top_p 0.95, top_k 20,
  min_p 0) is being evaluated on the hard-question subset

## Reproducibility

- Runner: `run_gpqa_full.py` (repo root) — starts both configs, reasoning
  budget 30K, evalscope, paired analysis
- Resumable: evalscope `--use-cache <workdir> --rerun-review` continues an
  interrupted run (the 50-question interim checkpoint folded into this run
  with matching divergences, validating determinism)
- Sampling test + variants: `sampling_test.py`, `run_gpqa_variants.py`,
  `orchestrate_end.sh`
- Full session methodology and interim data: [docs/qwen4-35b-a3b-moe-expansion.md](qwen4-35b-a3b-moe-expansion.md)
