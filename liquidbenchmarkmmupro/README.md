# Liquid benchmark MMLU-Pro

Benchmark di confronto su **MMLU-Pro** del server AgrillaMoE con **liquid expansion**
attiva, replicando il protocollo del paper
["Layer-Scoped Expert-Budget Expansion Discovers Succinct Convergence in Sparse Mixture-of-Experts Reasoning"](https://zenodo.org/records/22255483)
(HTTPS DOI 10.5281/zenodo.22255483).

## Hardware

| componente | dettaglio |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 SUPER, 32 GB VRAM |
| RAM | 94 GB |

## Software

| componente | versione |
|---|---|
| Modello | Qwen3.6-35B-A3B, GGUF **UD-Q4_K_XL** di Unsloth (20,8 GB), interamente in VRAM |
| Inference engine | AgrillaMoE (llama-server del fork `vagrillo/llama.cpp`, branch `moe-expansion`, rev `6a80f447c`) con estensioni `moe-ext/` |
| Backend | CUDA (sm_89), cudart/cuBLAS statici |
| Dataset | MMLU-Pro, split `test` (TIGER-Lab/MMLU-Pro), le 714 domande identificate dagli id nel JSON di riferimento del paper |

## Configurazione del server

Liquid expansion con le bande applicate ai layer 5–35 (i layer 0–4 e 36–39 restano a
routing nativo top-8) — file `results/rules-5-35.json`:

```json
{"index": "tail_rel", "bands": [
  {"start": 5,  "end": 13, "perp_t": 0.80, "perp_next": 0.70, "top_e": 10},
  {"start": 14, "end": 27, "perp_t": 0.60, "perp_next": 0.60, "top_e": 12},
  {"start": 28, "end": 35, "perp_t": 0.50, "perp_next": 0.50, "top_e": 20}
]}
```

Avvio (bind di default di AgrillaMoE su loopback; passare `--host/--port` per servirlo
in rete):

```bash
agrillamoe -m Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --no-browser -ngl 99 \
  --moe-liquid --moe-liquid-rules rules-5-35.json
```

Context di default: 143.360 token su 4 slot (`--parallel 4`, ~35.840 token/slot),
`--jinja` (template chat Qwen con thinking nativo), decodifica su GPU (`-ngl 99`).

Osservazione durante le prove: `experts/token` ≈ 10.0 / 12.0 / 20.0 per banda
(la ladder satura il topE con le soglie non calibrate), media ≈ 13.5 esperti/token
contro il top-8 nativo.

## Protocollo di benchmark

Identico al §4.2 del paper:

- **MMLU-Pro**, le 714 domande di riferimento, 14 subject
- **Greedy decoding** (temperature 0)
- **Zero-shot** (nessun few-shot)
- **Ragionamento nativo "thinking"** (template chat del modello)
- **Cap di generazione 8000 token** per domanda (le troncate vengono flaggate nel JSONL)
- **4 sessioni concorrenti** (4 worker HTTP contro i 4 slot del server)
- Estrazione della risposta dalle regex sul contenuto finale (`answer is (X)`, `Answer: X`,
  fallback all'ultima lettera standalone)
- Checkpoint per domanda (JSONL) con resume, summary finale in JSON

## ⚠️ Q6 vs Q4 — the main comparability caveat

The paper's published runs (native top-8 **and** its gate[27–39] expansion) were
produced with **Q6_K_XL** (~29.7 GB) on the ds4/Metal engine; this benchmark runs
**Q4_K_XL** (~20.8 GB) on llama.cpp/CUDA. The quantization gap matters twice:

- **Accuracy level is not directly comparable.** At 4-bit the model makes different
  errors; the project's own GPQA study at 2 bit (repo `bench/2Bit`) showed that
  lower-bit quants can degrade quality *through reasoning-loop fragility*, so the
  effect of a routing change can shift with the quant.
- **Token counts are not directly comparable either** — trajectory length depends on
  the quantized weights, and the option order in the paper's harness is not
  reconstructible from the published data.

How to read the numbers:

| comparison | quant-controlled? | meaning |
|---|---|---|
| **our liquid vs our stock (Q4)** | ✅ yes | the real replication test of the paper's claim |
| our liquid vs paper exp20 / top-8 (Q6) | ❌ no | directional only: feature vs feature across quants |

The quant-controlled A/B (stock run at the end of this series) is the one that can
confirm or refute "succinct convergence" for the liquid expansion under this
configuration.

## Results — quant-controlled A/B, full 714 (liquid vs stock, both Q4)

Same model file, same harness, same prompt, same hardware — only the routing changes:

| run (MMLU-Pro, 714, greedy, thinking, 8k cap, 4 sessions) | accuracy | tokens mean (median) | truncated |
|---|---|---|---|
| **liquid 5–35** | **510/714 = 71.4%** | **3466 (2659)** | **100** |
| stock (top-8) | 506/714 = 70.9% | 3778 (2916) | 114 |

Paired analysis (n=714): 456 ties (both correct), liquid-only 54, stock-only 50 →
**net +4** (binomial p ≈ 0.73: no detectable accuracy change, matching the paper's
null-accuracy finding).

**"Succinct convergence" replicates** on the 456 ties (quality held constant):

| metric (ties-only) | liquid | stock | delta |
|---|---|---|---|
| mean reasoning tokens | 2521 | 2785 | **−9.5%** |
| cheaper configuration | **311/456 (68.2%)** | 145/456 | sign-test p ≈ 5×10⁻¹⁵ |
| ties excluding cap-truncated answers | −9.5% (identical) | — | robust to the cap |

## Results — 32K cap re-run (truncated questions re-evaluated)

The 100 (liquid) + 114 (stock) answers that hit the 8k cap were re-run with a 32k token cap:

| run (MMLU-Pro, 714, greedy, thinking, 32k cap, 4 sessions) | accuracy | tokens mean (median) | truncated |
|---|---|---|---|
| **liquid 5–35 (merged)** | **584/714 = 81.79%** | **~3600** | **18** |
| stock (top-8, merged) | 584/714 = 81.79% | ~4200 | 18 |

Paired analysis on full 714 (merged): 544 ties, liquid-only 40, stock-only 40 →
**net 0** (exactly tied accuracy).

**"Succinct convergence" strengthens** on the 544 ties:

| metric (ties-only) | liquid | stock | delta |
|---|---|---|---|
| mean reasoning tokens | 3595 | 4176 | **−13.9%** |
| cheaper configuration | **367/544 (67.5%)** | 177/544 | sign-test p ≪ 10⁻¹⁵ |

The 32K merge eliminates the cap bias and shows liquid saves ~14% tokens on ties with identical accuracy.

## GPQA-Diamond Results (Q4, 198 questions, greedy, 32k cap)

| run | accuracy | correct/198 | mean latency | mean output tokens |
|---|---|---|---|---|
| **stock (top-8)** | **83.33%** | **165/198** | 123s | 8232 |
| liquid 5–35 | 79.29% | 157/198 | 147s | 8137 |

Stock wins by ~4 pp on GPQA-Diamond at Q4. This contrasts with MMLU-Pro where liquid matches stock after 32K merge. The difference may reflect GPQA's harder reasoning questions where the uncalibrated liquid thresholds (saturating at band topE) add compute without improving router decisions.

**Correction — reasoning-budget re-run (2026-12-01).** The original runs used an unlimited thinking budget, so the longest questions filled the 32k cap without emitting `</think>` (letters extracted from truncated text). With `--reasoning-budget 30000` on the same cap (protocol uniform with the math benchmarks), both configs improve — liquid more than stock — and the gap collapses to noise:

| config | no budget | **budget 30k** | Δ |
|---|---|---|---|
| stock-q4 | 83.3% (165/198) | **86.9% (172/198)** | +7 |
| liquid-5-35 | 79.3% (157/198) | **84.8% (168/198)** | **+11** |

Paired (same harness, same option shuffle, n=198): stock-only 12, liquid-only 8, ties 160 → **net −4, sign-test p = 0.50 — statistically indistinguishable**. The GPQA "loss" in the original classification was largely a truncation artifact, not a routing effect.

## HMMT Feb 2025 — accuracy-discriminating benchmark (budget protocol)

AIME 2026 turned out saturated for this model: with a 30k reasoning budget, stock Q4 scores **29/30 = 96.7%** (0 truncated) vs 63.3% without budget (11 hit the 32k cap with no answer — the model knew the answer, it could not finish thinking in time). At ceiling, 30 items carry zero statistical power, so the math benchmark moved to **HMMT Feb 2025** (MathArena, 30 problems, integer answers, much harder).

Protocol: greedy, native thinking, `--reasoning-budget 16000` on a 32k cap (thinking force-closed → the model always emits a final answer), 4 concurrent sessions.

### Quick feedback (10 problems, stratified stride-3 sample)

| config | accuracy | tokens mean | truncated |
|---|---|---|---|
| stock-q4 | 8/10 = 80% | 16 488 | 0 |
| **liquid-5-35** | **9/10 = 90%** | **16 275** | 0 |
| liquid-high-threshold | 9/10 = 90% | 18 292 | 1 |
| exp20-q4 (paper gate[27–39]) | 9/10 = 90% | 16 740 | 0 |

Paired (n=10, deltas are 1-question = 10 pp — not significant, direction only):

| comparison | net | tie-only tokens | cheaper on ties |
|---|---|---|---|
| liquid vs stock | +1 (1/0) | +0.6% | 3/8 |
| exp20 vs stock | +1 (1/0) | −2.9% | 4/8 |
| liquid vs exp20 | 0 (1/1) | **−3.5%** | **6/8** |

All three expansions beat stock on this sample; liquid-5-35 matches the paper's static exp20 at lower tie-token cost. Full 30 × 8-config sweep running overnight to get significance.

### Full sweep — 30 problems × 8 configs (budget 16k)

| config | accuracy | tokens mean | truncated |
|---|---|---|---|
| **liquid-5-35** | **27/30 = 90.0%** | 16 682 | 0 |
| exp20-q4 (paper gate[27–39]) | 26/30 = 86.7% | 16 857 | 0 |
| liquid-high-thresh-5-39 | 26/30 = 86.7% | 17 151 | 0 |
| liquid-high-threshold | 25/30 = 83.3% | 17 901 | 2 |
| liquid-5-39 | 25/30 = 83.3% | 16 892 | 0 |
| stock-q4 (top-8) | 24/30 = 80.0% | 16 778 | 0 |
| **liquid-5-35-v2** (14–27 topE 14, 28–35 topE 18) | 23/30 = 76.7% | 18 788 | 4 |
| liquid-5-35-loop2 | 5/30 = 16.7% | 22 320 | 10 |
| liquid-high-loop2 | 4/30 = 13.3% | 23 002 | 12 |

Paired follow-up on **liquid-5-35-v2** (budget shifted from late to mid layers): net **−4 vs liquid-5-35 (0/4 — v2 loses every discordant pair)**, net −1 vs stock, while spending **+12.6% tokens** (18 788) with 4 cap-truncations. Moving 2 experts/token from layers 28–35 into 14–27 hurts both accuracy and cost: the late-band topE 20 budget earns its keep on olympiad problems, and extra mid-layer capacity does not compensate. Original liquid-5-35 allocation remains the best of the 10 configurations tested.

Paired analysis (sign test on discordant pairs; 30 problems):

| comparison | net (A/B) | p | ties-only tokens | cheaper on ties |
|---|---|---|---|---|
| **liquid-5-35 vs stock** | **+3 (3/0)** | 0.25 | −0.3% | 16/24 |
| exp20 vs stock | +2 (3/1) | 0.63 | +0.8% | 15/23 |
| liquid-high-5-39 vs stock | +2 (2/0) | 0.50 | −0.1% | 16/24 |
| liquid-5-35 vs exp20 | +1 (3/2) | 1.00 | −1.1% | 11/24 |

Key findings:

1. **Every static expansion beats stock**, and liquid-5-35 wins **all 3 discordant pairs** against stock (3/0) while spending parity tokens (−0.3% on ties). Not significant at n=30 (p=0.25) but with an unambiguous direction; the same ranking held on the quick 10-problem sample.
2. **liquid-5-35 is the best config overall** — also ahead of the paper's static exp20 gate[27–39] (+1 net, −1.1% tie-tokens).
3. **⚠️ Layer looping collapses on hard reasoning**: both loop2 configs crater to 13–17% (vs 80% stock), with 10–12/30 cap-truncations and +33% tokens. On MMLU-Pro/GPQA-style QA looping was neutral-to-positive; on multi-step olympiad problems the uncalibrated perplexity threshold keeps re-running the expert block, the thinking degrades into repetition, and the force-closed answers are mostly wrong. Layer looping needs calibrated thresholds (or a turn cap) before any hard-reasoning use.

The paper reports, for its gate[27–39] (Q6, ds4/Metal): −8.5% tokens on 577 ties,
cheaper on 59.4%, sign-test p = 6.5×10⁻⁶ — our liquid lands within ~1 pp of the same
effect size.

**Latency goes the other way on this setup**: ties mean 46 s (liquid) vs 40 s (stock),
+15.6% wall-clock. Liquid evaluates ~13.5 experts/token vs the native 8, so each
token costs more compute; with fewer tokens but slower ones the net wall-clock depends
on the engine. The paper measured −10.9% latency on its engine — a single-stream Metal
run where decode is memory-bound; on this CUDA setup with 4 concurrent sessions the
extra expert compute is not free. Token count remains the engine-independent metric.

Per-subject (liquid − stock, pp): engineering **+17.6**, math **+7.8**, philosophy +3.9,
economics/health/CS/other +2.0, biology ±0, business −2.0, law −3.9, physics −3.9,
chemistry −7.8, psychology −7.8.

For the cross-quant comparison against the paper's Q6 runs, see the caveat above.

## Interim history — snapshot at 191/714 (27%)

Same 191 questions, greedy, thinking, 4 concurrent sessions:

| run | quant | correct | accuracy | mean tokens |
|---|---|---|---|---|
| liquid 5–35 | **Q4** | 156/191 | 81.7% | 2813 |
| paper exp20 gate[27–39] | Q6 | 161/191 | 84.3% | 2441 |
| paper native top-8 | Q6 | 154/191 | 80.6% | 2712 |

Paired (net = only-A − only-B) and ties-only tokens:

| comparison | net | ties-only tokens | cheaper on |
|---|---|---|---|
| liquid vs exp20 | −5 (22/27) | +6.7% | 32% |
| liquid vs top-8 | +2 (31/29) | +0.4% | 35% |
| exp20 vs top-8 (paper's own effect, Q6) | +7 (12/5) | **−10.7%** | **63%** |

Per-subject (liquid − top-8): business **+5.9 pp**, psychology **+3.9 pp**,
biology **−7.9 pp**, law ±0.0 pp.

Read: the paper's own effect is visible in its Q6 data (exp20 beats top-8 by +7
questions while spending −10.7% tokens on ties); our uncalibrated liquid sits above
the top-8 baseline on accuracy but does not yet save tokens vs it, consistently with
its saturation at the band topE. The Q6→Q4 gap is part of every cross-quant delta
above.

## Risultati

`results/liq5-35.jsonl` — run **liquid expansion (layer 5–35)** in corso o completato:
una riga per domanda con `pred`, `gold`, `result`, `tokens` (tutti i token generati,
thinking incluso), `latency_s`, `truncated`. Il summary aggregato è in
`results/liq5-35.summary.json` (presente a run concluso; il JSONL è utilizzabile anche
parziale per stime interinali).

Riferimento esterno — numeri pubblicati nel paper (MMLU-Pro, r4):

| configurazione (paper, Q6_K_XL, ds4/Metal) | accuratezza | token/domanda | latency/domanda |
|---|---|---|---|
| native (top-8) | 84.03% | 2951 | 207 s |
| gate[27–39], N=20 T=0.8 (statica) | 84.45% | 2628 (−8.5% sui ties) | −10.9% sui ties |

## Riproduzione

```bash
# 1) dataset e riferimenti
hf download TIGER-Lab/MMLU-Pro --repo-type dataset --local-dir mmlupro
cp mmlupro/data/test-00000-of-00001.parquet results/mmlupro-test.parquet
# final_results_712.json dal record Zenodo -> results/paper-reference-final_results_712.json

# 2) avvio del server (config liquid qui sopra) e del benchmark
python3 bench-mmlupro.py --tag liq5-35 --port <port> --workers 4 --max-tokens 8000 \
    --results-json results/paper-reference-final_results_712.json \
    --parquet results/mmlupro-test.parquet --outdir results
```

Il runner (`bench-mmlupro.py`) supporta `--limit N` per smoke test e riprende da dove
ha lasciato in caso di interruzione (le domande già presenti nel JSONL vengono saltate).
