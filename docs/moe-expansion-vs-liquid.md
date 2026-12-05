# Static vs Liquid MoE Expansion

Both are **runtime-only routing modifications** for sparse MoE models implemented in
AgrillaMoE on top of the llama.cpp `moe-expansion` fork: they change how many routed
experts each token evaluates, without touching any weight. With either feature off,
the graph is bit-identical to stock. The static one came first (it is the method of the
[Zenodo paper](https://zenodo.org/records/22255483)); the liquid one replaces its
*decision rule* with a per-token adaptive one driven by the router itself.

## What they share

- Same integration point: the expert-selection post-pass inside `build_moe_ffn`
  (fixed-N mask — the graph always carries N selection slots, dropped ranks get zero
  weight, so all downstream kernels stay stock on every backend).
- Same treatment of extra ranks: a linear influence decay `0.99..D` applied before
  renormalization, and the same renormalization modes (`auto` / `always` / `never`).
- Same knob surface: `--moe-expert-decay-end`, `--moe-no-expert-decay`,
  `--moe-expert-renorm` apply to both.
- Mutually exclusive with each other: `--moe-liquid` disables the static budget
  (`--moe-experts` / `--moe-experts-add` / `--moe-expert-threshold`) on the layers it
  covers.

## The difference that matters: how the expert count is decided

### Static expansion — a budget with an optional relative cut

```bash
--moe-experts N [--moe-expert-threshold T] \
  [--moe-expert-layer-start S --moe-expert-layer-end E]
```

One rule for every token in the selected layers:

1. Take the top-N ranks (N ≥ the native top-K), always.
2. Optionally prune: keep rank k only while `p(rank k) ≥ T × p(rank N/2)`,
   with a hard floor of `N/4` ranks.

The reference point is **relative to a rank position** (the score of rank N/2) and
is evaluated once per token with a single cut. N, T and the layer range are global:
every token in every selected layer gets the same budget rule. This is exactly the
configuration of the paper's `gate[27–39]` (N=20, T=0.8): the top E is a ceiling the
flatter tokens approach, the peaked ones fall back below it.

### Liquid expansion — a ladder of re-evaluated checks

```bash
--moe-liquid [--moe-liquid-rules rules.json] [--moe-liquid-index NAME]
```

The budget grows **one expert at a time, re-evaluating the decision after every
addition**. The decision signal is a router *perplexity index* in `[0, 1]`
(`0` = "the top-K are clearly the best"), computed from the router distribution at
the candidate cut:

```
idx(n) = clip( tail_mass_beyond(n) / p(rank n), 0, 1 )      # tail_rel, default
pass(n) = idx(n) > T        # T = T0 on the first check, T' afterwards
kept    = K + leading run of passes, capped at the band topE
```

Because the index is recomputed at every candidate cut, the ladder can stop as soon
as the router becomes decisive — it measures *indecision at the cut*, not distance
from a fixed reference rank. Five indexes are available (`tail_rel`, `tail`,
`entropy`, `kept_entropy`, `eff`), with a calibration protocol (capture router
distributions → analyze → set thresholds) ported conceptually from AgrimlxO.

### Side by side

| | static expansion | liquid expansion |
|---|---|---|
| decision | top-N, one optional relative cut per token | ladder of checks, re-evaluated after each added expert |
| threshold semantics | relative: `p(k) ≥ T × p(rank N/2)` | absolute on a [0,1] perplexity index (`> T0`, then `> T'`) |
| adaptivity | bounded: count ∈ [N/4, N] | count ∈ [K, topE], per token, driven by router uncertainty |
| layer scoping | one contiguous range `[start, end]` | multiple bands (JSON rules), each with its own T0, T', topE |
| budget cap | N (global) | topE (per band); bands with `top_e == K` are inert |
| layer config | two floats | JSON file (`start/end/perp_t/perp_next/top_e`), validated against the model |
| compute profile | fixed-N: scales with N | fixed-N per band: scales with the band topE, not the average kept count |
| CLI | `--moe-experts`, `--moe-expert-threshold`, `--moe-expert-layer-start/end` | `--moe-liquid`, `--moe-liquid-rules`, `--moe-liquid-index` |
| observability | `moe: experts/token avg …` stats line | same stats line (bounds per band), plus the band banner |

## How they behave on Qwen3.6-35B-A3B

With the notes' default bands (2–13 → 0.80/0.70 topE 10, 14–27 → 0.60/0.60 topE 12,
28–39 → 0.50/0.50 topE 20) measured on the MMLU-Pro/GPQA benchmark setup (UD-Q4_K_XL,
RTX 4080 SUPER), the `tail_rel` index of this model stays above the thresholds almost
always: the ladder saturates at the band topE (10 / 12 / 20 experts per token, mean
≈ 13.5–14.1 vs the native 8). In that regime the liquid expansion degenerates to a
*piecewise-static* expansion with per-band budgets — which is why the saturation is
worth checking before drawing conclusions, and why index/threshold calibration
(phase 1–2 of the protocol) matters.

For comparison, the layer-looping option (`--moe-loop`, the third sibling: instead of
adding experts, it re-runs the expert block, with turns decided by the same
perplexity index) shows genuinely per-layer variance under the same threshold on the
same model (turns/token from 0.05 to 2.00 across layers 28–39 at T=0.5, N=2) —
evidence that the *index* discriminates; the saturation is a property of the
thresholds, not of the router.

> **⚠️ Layer looping is on standby (2026-12).** On hard multi-step reasoning (HMMT
> Feb 2025, 16k budget) its uncalibrated thresholds collapse accuracy to 13–17% vs
> 80% stock, with most answers cap-truncated. `agrillamoe` rejects `--moe-loop`
> unless `AGRILLA_ALLOW_LOOP=1` is set; see [`moe-liquid-looping.md`](moe-liquid-looping.md).

## Which one to use

- **Static expansion**: you already have a validated (N, T, layer-range) profile —
  e.g. the paper's `gate[27–39]` N=20 T=0.8 — and want minimal, well-characterized
  behavior. It is the configuration with published benchmark evidence.
- **Liquid expansion**: you want per-band budgets and a decision driven by router
  uncertainty (e.g. mixed regimes where some layers are decided and others are not),
  or you want to run the calibration protocol to find thresholds that make the budget
  genuinely adaptive per token.
- Both compose with **layer looping** on *different* layers: looped layers always
  route natively (no expansion inside a repetition), while the static/liquid rules
  apply to the remaining layers.

## Implementation notes

- Static: `build_moe_expansion_weights()` in the fork (`src/llama-moe-expansion.h`),
  configured via `cparams.moe_*` from the CLI.
- Liquid + looping: AgrillaMoE `moe-ext/` (`agrilla-moe-ext.cpp`,
  `agrilla-moe-loop.h`), applied to the fork through the CMake overlay
  (`cmake/AgrillaForkOverlay.cmake`); configuration travels via `LLAMA_MOE_LIQUID*` /
  `LLAMA_MOE_LOOP*` environment variables set by `src/main.cpp`.
- Details and formulas: [`docs/moe-liquid-looping.md`](moe-liquid-looping.md);
  benchmark setup: [`../liquidbenchmarkmmupro/`](../liquidbenchmarkmmupro/).
