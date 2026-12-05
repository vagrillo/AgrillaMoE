# Liquid expansion and layer looping

Two runtime routing changes layered on top of the static expansion
(`--moe-experts`), both driven by the **MoE router perplexity**:

- **liquid expansion** — a llama.cpp port of the
  [AgrimlxO](https://github.com/vagrillo/AgrimlxO) feature
  (`docs/moe-liquid-expansion.md`): the expert budget is not fixed, it grows one
  expert at a time per token while the router stays "uncertain";
- **layer looping** — new (in AgrimlxO looping was declared out of scope):
  instead of expanding the experts, the layer's expert block is re-run, and the
  number of turns is decided by the same perplexity index.

Neither touches the model weights: with the feature off, or on a token that does
not activate it, the graph is exactly the stock one.

Reference: Qwen3.6-35B-A3B — 40 layers, 256 routed experts, native top-8,
`norm_topk_prob=true`. Layer indices are 0-based.

## The perplexity index

For each layer and token the router produces a softmax over the experts. The
index condenses it into a value in `[0, 1]`: `0` = "the first K experts are
clearly the best", higher = more indecision. It is a function of the candidate
budget `n`, so it can be recomputed after every added expert (or after every
repetition).

| name | formula at budget `n` | notes |
|---|---|---|
| `tail_rel` (default) | `clip(tail(n) / p(rank n), 0, 1)` | `tail(n)` = mass beyond the cut, `p(rank n)` = probability of the last kept expert: dimensionless indecision |
| `tail` | `tail(n)` | escaped mass |
| `entropy` | `H(full router) / ln(E)` | independent of the cut |
| `kept_entropy` | `H(renormalized top-n) / ln(n)` | flatness of the kept core |
| `eff` | `clip((exp(H) − n) / (E − n), 0, 1)` | normalized effective number of experts |

## The ladder

```
pass(n) = idx(n) > T                 # the check that decides whether to continue
kept    = K + leading run of pass    # stop at the first failure
```

with `T = T0` at the first check (budget = native K) and `T'` at the following
ones. It is vectorized in the graph, with no per-token synchronization.

## Liquid expansion (`--moe-liquid`)

Starting from the native top-K, per token and per layer the next rank is added
while the ladder check holds, up to the band's `topE` ("add an expert, recompute
the perplexity, if it is still high add another one, and so on up to topE").

The graph still carries `topE` slots per token (fixed-N mask: dropped ranks get
zero weight), so compute scales with the band's `topE`, not with the average
number of kept experts — as in AgrimlxO. The extra ranks (`≥ K`) get the same
linear decay `0.99..D` as the static expansion, computed over the band's `topE`
so a rank's factor does not jump when the cut moves; renormalization follows
`--moe-expert-renorm`.

### Rules

The default rules from the starting notes (`liquidmoeexpansion.txt`), for
Qwen3.6-35B-A3B:

| layer | first check T0 | following checks T' | topE max |
|---|---|---|---|
| 2–13 | 0.80 | 0.70 | 10 |
| 14–27 | 0.60 | 0.60 | 12 |
| 28–39 | 0.50 | 0.50 | 20 |

Layers 0–1 are not covered by any band → stock routing. Custom rules live in a
JSON file (same schema as AgrimlxO):

```json
{
  "index": "tail_rel",
  "bands": [
    {"start": 2,  "end": 13,  "perp_t": 0.80, "perp_next": 0.70, "top_e": 10},
    {"start": 14, "end": 27,  "perp_t": 0.60, "perp_next": 0.60, "top_e": 12},
    {"start": 28, "end": 39,  "perp_t": 0.50, "perp_next": 0.50, "top_e": 20}
  ]
}
```

`"layers": [start, end]` is accepted in place of `start`/`end`; bands must not
overlap; `top_e` ∈ [K, `expert_count`]; thresholds in [0, 1]. A band with
`top_e == K` is inert. Rules are validated by `agrillamoe` against the model
geometry **before** the server starts.

`--moe-liquid` is mutually exclusive with `--moe-experts`, `--moe-experts-add`,
`--moe-expert-threshold` and `--moe-reduce` (immediate error). The flags
`--moe-expert-decay-end`, `--moe-no-expert-decay` and `--moe-expert-renorm` also
apply to the liquid; `--moe-expert-layer-start/end` are ignored (the bands
decide the layers).

### Statistics

The `moe: experts/token avg over N tokens: L2:9.1 L3:8.7 …` line of the fork
works with the liquid too (interval: `LLAMA_MOE_EXPERT_STATS_EVERY`, default
128 tokens; `0` disables it); so does the per-token expert log
(`LLAMA_MOE_EXPERT_LOG`).

## Layer looping (`--moe-loop`)

> **⚠️ Standby (2026-12).** On hard multi-step reasoning the uncalibrated thresholds
> collapse accuracy: on the HMMT Feb 2025 30-problem A/B (16k reasoning budget) both
> looped configs scored 13–17% vs 80% stock, with 10–12/30 cap-truncations and +33%
> tokens (while being neutral-to-positive on MMLU-Pro/GPQA-style QA). The feature is
> parked until calibrated thresholds or a turn cap land: `agrillamoe` rejects
> `--moe-loop` unless `AGRILLA_ALLOW_LOOP=1` is set.

In the chosen layers, instead of expanding the experts, the layer's **routed
expert block** is re-executed up to N times:

```
y0     = block(x)                        stock pass, untouched (identical output)
flag0  = perplexity(router of y0) > T0   per token
x_i    = norm(raw + y0 + … + contrib_i)  residual state left by the passes
y_i    = block(x_i)
contrib_i = alpha_i · y_i · flag_{i−1}
flag_i = flag_{i−1} · (perplexity(router of y_i) > T')   leading run of turns
output = y0 + Σ_i contrib_i              the caller adds it to the residual
```

- the first pass is the stock one and is untouched: with N = 0, or for tokens
  whose router is already decided, the output is **identical to stock**;
- every repetition receives the **actual residual state** left by the previous
  passes, renormalized with the same layer norm (at full weight it is exactly
  `F(F(x))` in chain);
- the number of turns is decided **token by token** from the router perplexity
  of the last pass, with the same ladder as the liquid: continue only while it
  stays above threshold, stop at the first failure, within N in any case;
- the graph is static: every repetition is always computed, the per-token flag
  only inhibits its contribution — compute scales with N, not with average
  turns.

Practical rules: the layers in the group keep the **native routing** (static
or liquid expansion does not apply there); outside the group the other options
hold, so `--moe-loop` can be combined with `--moe-experts`/`--moe-liquid` on
different layers. `--moe-loop` is mutually exclusive with `--moe-reduce`.

### Repetition weight

By default every repetition has **full weight**. With `--moe-expert-decay-end D`
(explicit) the i-th repetition carries the linear ramp `0.99..D` of the
expansion (first repetition 0.99, last D); `--moe-no-expert-decay` restores
full weight.

### Limits

- Only the **routed expert block** of the layer is re-run: not the attention
  (does not touch the KV cache) nor the shared experts. The block input must be
  `norm(residual state)`; for architectures where this does not hold
  (precomputed router, group routing, draft/MTP graphs, weights applied before
  the FFN) the layer is not looped and a warning is printed.
- Routing in looped layers is the native one: the `experts/token` statistics do
  not cover those layers; the dedicated line is `moe: loop turns/token avg over
  N tokens: L28:1.62 … | mean 1.41`.

## Flags

| flag | effect |
|---|---|
| `--moe-liquid` | liquid expansion with default bands (Qwen3.6 / Qwen4 35B-A3B) |
| `--moe-liquid-rules FILE` | bands and index from a JSON file (implies `--moe-liquid`) |
| `--moe-liquid-index NAME` | perplexity index: `tail_rel` (default), `tail`, `entropy`, `kept_entropy`, `eff` |
| `--moe-loop N` | layer looping: up to N repetitions of the expert block (1..32) |
| `--moe-loop-layers S-E[,S-E…]` | layers to loop (0-based, inclusive; default all) |
| `--moe-attn-filter full\|linear\|all` | expansion (static, liquid and looping) only on layers with that attention type; hybrid models only (e.g. Qwen4 35B-A3B: 10 full + 30 linear) |
| `--moe-loop-index NAME` | perplexity index deciding the turns (default `tail_rel`) |
| `--moe-loop-threshold T0` | repeat if perplexity > T0 on the first turn (default 0.5; `0` = always N turns) |
| `--moe-loop-threshold-next T'` | threshold of the following turns (default = T0) |

```bash
./agrillamoe --moe-liquid                                     # default bands
./agrillamoe --moe-liquid --moe-liquid-rules rules.json --moe-liquid-index tail
./agrillamoe --moe-loop 2 --moe-loop-layers 28-39              # max 2 repetitions, perplexity > 0.5
./agrillamoe --moe-loop 1 --moe-loop-layers 28-39 --moe-loop-threshold 0.6 \
             --moe-experts 20 --moe-expert-threshold 0.8 --moe-expert-layer-start 25 --moe-expert-layer-end 27
```

## How it is implemented

The llama.cpp fork (`moe-expansion`) is **not modified**. At CMake configure
time it is copied into the build directory and 11 anchored edits are applied to
it (`cmake/AgrillaForkOverlay.cmake`); if the fork changes and an anchor is no
longer found exactly once, configure fails stating which edit. The logic lives
in the `moe-ext/` module of the AgrillaMoE repository:

| file | content |
|---|---|
| `moe-ext/agrilla-moe-ext.h/.cpp` | indexes, ladder, liquid weight post-pass, env-var configuration, looping entry/exit, statistics |
| `moe-ext/agrilla-moe-loop.h` | looping wrapper (stock pass, repetitions, per-token gate) |
| `cmake/AgrillaForkOverlay.cmake` | fork copy + edits in `src/llama-graph.cpp` (`build_moe_ffn`) and `src/llama-context.cpp` (setup, statistics, node reservation) |
| `src/main.cpp` | CLI flags, validation against the model geometry, translation into env vars |

`agrillamoe` translates the flags into environment variables read by the module
inside the graph (same scheme as the fork's `LLAMA_MOE_REDUCE`):
`LLAMA_MOE_LIQUID`, `LLAMA_MOE_LIQUID_INDEX`,
`LLAMA_MOE_LIQUID_BANDS=S-E:T0:Tn:topE,…`, `LLAMA_MOE_LIQUID_DECAY_END`,
`LLAMA_MOE_LIQUID_NO_DECAY`, `LLAMA_MOE_LIQUID_RENORM`, `LLAMA_MOE_LOOP`,
`LLAMA_MOE_LOOP_LAYERS`, `LLAMA_MOE_LOOP_INDEX`, `LLAMA_MOE_LOOP_T0`,
`LLAMA_MOE_LOOP_TNEXT`, `LLAMA_MOE_LOOP_DECAY_END`.

## Tests

```bash
# unit tests (CPU-only ggml, no model): AgrimlxO goldens, the 5 indexes against
# a scalar reference, looping wrapper with driven routers, config parsing
cmake --build build --target agrillamoe-moe-ext-test && ctest --test-dir build -R moe-ext

# end-to-end: tiny ad-hoc generated Qwen3 MoE (6 layers, top-4 of 16, alternating
# decided/flat router), NGL=99 to run it on the GPU
AGRILLA_BIN=dist/linux/agrillamoe NGL=0  tests/e2e-moe-tiny.sh
AGRILLA_BIN=dist/linux/agrillamoe NGL=99 tests/e2e-moe-tiny.sh
```

The end-to-end test verifies that inactive paths are identical to stock (liquid
with `top_e == K`, looping with threshold 1.0: same generated text at
temperature 0), that active paths engage (banner, `experts/token` and
`loop turns/token` statistics, different text) and that invalid combinations
are rejected before the server starts.

## Notes

- Quality must be measured on the real model: these features change the routing
  and (for looping) the effective depth of a model not trained for this. The
  default thresholds are the starting notes' starting point, not calibrated
  values: AgrimlxO's calibration protocol (capture → analyze → compare) was
  not ported.
- The index and thresholds are model-dependent: recalibrate before trusting the
  numbers on a model other than Qwen3.6-35B-A3B.