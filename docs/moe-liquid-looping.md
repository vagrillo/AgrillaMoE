# Liquid expansion e layer looping

Due modifiche di routing runtime che si aggiungono all'espansione statica
(`--moe-experts`), entrambe guidate dalla **perplexity del router MoE**:

- **liquid expansion** — porting su llama.cpp della funzione di
  [AgrimlxO](https://github.com/vagrillo/AgrimlxO) (`docs/moe-liquid-expansion.md`):
  il budget di esperti non è fisso, cresce un esperto alla volta per ogni token
  finché il router resta "incerto";
- **layer looping** — nuova (in AgrimlxO il looping era dichiarato fuori scope):
  invece di espandere gli esperti, il blocco esperti del layer viene rifatto, e il
  numero di turni si decide con lo stesso indice di perplexity.

Nessuna delle due tocca i pesi del modello: con la funzione disattivata, o su un
token che non la attiva, il grafo è esattamente quello stock.

Riferimento: Qwen3.6-35B-A3B — 40 layer, 256 esperti routed, top-8 nativo,
`norm_topk_prob=true`. Gli indici di layer sono 0-based.

## L'indice di perplexity

Per ogni layer e token il router produce una softmax sugli esperti. L'indice la
condensa in un valore in `[0, 1]`: `0` = "i primi K esperti sono nettamente i
migliori", più alto = più indecisione. È una funzione del budget `n` candidato,
così può essere ricalcolato dopo ogni esperto aggiunto (o dopo ogni ripetizione).

| nome | formula al budget `n` | note |
|---|---|---|
| `tail_rel` (default) | `clip(tail(n) / p(rank n), 0, 1)` | `tail(n)` = massa oltre il taglio, `p(rank n)` = probabilità dell'ultimo esperto tenuto: indecisione adimensionale |
| `tail` | `tail(n)` | massa scappata |
| `entropy` | `H(router completo) / ln(E)` | indipendente dal taglio |
| `kept_entropy` | `H(top-n rinormalizzato) / ln(n)` | piattezza del nucleo tenuto |
| `eff` | `clip((exp(H) − n) / (E − n), 0, 1)` | numero effettivo di esperti normalizzato |

## La ladder

```
pass(n) = idx(n) > T                 # la verifica che decide se proseguire
kept    = K + run iniziale di pass   # al primo fallimento ci si ferma
```

con `T = T0` alla prima verifica (budget = K nativo) e `T'` alle successive. È
vettorizzata sul grafo, senza sincronizzazioni per token.

## Liquid expansion (`--moe-liquid`)

Partendo dal top-K nativo, per token e per layer si aggiunge il rank successivo
finché la verifica della ladder è vera, fino al `topE` della banda ("aggiungi un
esperto, ricalcola la perplexity, se è ancora alta aggiungine un altro, e così via
fino al topE").

Il grafo porta comunque `topE` slot per token (maschera a N fisso: i rank
scartati hanno peso zero), quindi il compute scala con il `topE` della banda, non
con il numero medio di esperti tenuti — come in AgrimlxO. I rank extra (`≥ K`)
hanno lo stesso decay lineare `0.99..D` dell'espansione statica, calcolato sul
`topE` della banda così che il fattore di un rank non salti quando il taglio si
sposta; la rinormalizzazione segue `--moe-expert-renorm`.

### Regole

Le regole statiche delle note di partenza (`liquidmoeexpansion.txt`), per
Qwen3.6-35B-A3B:

| layer | prima verifica T0 | verifiche successive T' | topE max |
|---|---|---|---|
| 2–13 | 0.80 | 0.70 | 10 |
| 14–27 | 0.60 | 0.60 | 12 |
| 28–39 | 0.50 | 0.50 | 20 |

I layer 0–1 non sono coperti da alcuna banda → routing stock. Regole personalizzate
in un file JSON (stesso schema di AgrimlxO):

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

`"layers": [start, end]` è accettato al posto di `start`/`end`; le bande non
devono sovrapporsi; `top_e` ∈ [K, `expert_count`]; soglie in [0, 1]. Una banda con
`top_e == K` è inerte. Le regole sono validate da `agrillamoe` contro la geometria
del modello **prima** di avviare il server.

`--moe-liquid` è mutuamente esclusivo con `--moe-experts`, `--moe-experts-add`,
`--moe-expert-threshold` e `--moe-reduce` (errore immediato). I flag
`--moe-expert-decay-end`, `--moe-no-expert-decay` e `--moe-expert-renorm` si
applicano anche al liquid; `--moe-expert-layer-start/end` vengono ignorati (i
layer li decidono le bande).

### Statistiche

La riga `moe: experts/token avg over N tokens: L2:9.1 L3:8.7 …` del fork funziona
anche con il liquid (intervallo: `LLAMA_MOE_EXPERT_STATS_EVERY`, default 128
token; `0` la disattiva); così come il log per-token degli esperti
(`LLAMA_MOE_EXPERT_LOG`).

## Layer looping (`--moe-loop`)

Nei layer scelti, invece di espandere gli esperti, il **blocco esperti routed** del
layer viene rieseguito fino a N volte:

```
y0     = blocco(x)                        pass stock, intatta (output identico)
flag0  = perplexity(router di y0) > T0    per token
x_i    = norm(raw + y0 + … + contrib_i)   stato residuale lasciato dalle pass
y_i    = blocco(x_i)
contrib_i = alpha_i · y_i · flag_{i−1}
flag_i = flag_{i−1} · (perplexity(router di y_i) > T')    run iniziale dei turni
output = y0 + Σ_i contrib_i               il chiamante lo somma al residuo
```

- la prima pass è quella stock e non viene toccata: con N = 0, o per i token il cui
  router è già deciso, l'output è **identico allo stock**;
- ogni ripetizione riceve in ingresso lo **stato residuale reale** lasciato dalle
  pass precedenti, rinormalizzato con la stessa norm del layer (a peso pieno è
  esattamente `F(F(x))` in catena);
- il numero di turni si decide **token per token** dalla perplexity del router
  dell'ultima pass, con la stessa ladder del liquid: si continua solo se resta
  sopra soglia, al primo fallimento ci si ferma, comunque entro N;
- il grafo è statico: ogni ripetizione viene sempre calcolata, il flag per token
  inibisce solo il contributo — il compute scala con N, non con i turni medi.

Regole pratiche: i layer del gruppo mantengono il **routing nativo** (lì
l'espansione statica o liquid non si applica); fuori dal gruppo valgono le altre
opzioni, quindi `--moe-loop` si può combinare con `--moe-experts`/`--moe-liquid`
su layer diversi. `--moe-loop` è mutuamente esclusivo con `--moe-reduce`.

### Peso delle ripetizioni

Di default ogni ripetizione vale **peso pieno**. Con `--moe-expert-decay-end D`
(esplicito) la ripetizione i-esima pesa la rampa lineare `0.99..D` dell'espansione
(prima ripetizione 0.99, ultima D); `--moe-no-expert-decay` riporta a peso pieno.

### Limiti

- Si rifà solo il blocco **esperti routed** del layer: non l'attenzione (non
  tocca la KV cache) né gli esperti condivisi. L'input del blocco deve essere
  `norm(stato residuale)`; per le architetture in cui non è così (router
  precalcolato, routing a gruppi, grafi di draft/MTP, pesi applicati prima della
  FFN) il layer non viene loopato e viene stampato un avviso.
- Il routing nei layer in loop è quello nativo: le statistiche `experts/token`
  non coprono quei layer; la riga dedicata è `moe: loop turns/token avg over N
  tokens: L28:1.62 … | mean 1.41`.

## Flag

| flag | effetto |
|---|---|
| `--moe-liquid` | liquid expansion con le bande di default (Qwen3.6-35B-A3B) |
| `--moe-liquid-rules FILE` | bande e indice da un file JSON (implica `--moe-liquid`) |
| `--moe-liquid-index NAME` | indice di perplexity: `tail_rel` (default), `tail`, `entropy`, `kept_entropy`, `eff` |
| `--moe-loop N` | layer looping: fino a N ripetizioni del blocco esperti (1..32) |
| `--moe-loop-layers S-E[,S-E…]` | layer da loopare (0-based, inclusi; default tutti) |
| `--moe-loop-index NAME` | indice di perplexity che decide i turni (default `tail_rel`) |
| `--moe-loop-threshold T0` | ripeti se perplexity > T0 al primo turno (default 0.5; `0` = sempre N turni) |
| `--moe-loop-threshold-next T'` | soglia dei turni successivi (default = T0) |

```bash
./agrillamoe --moe-liquid                                     # bande di default
./agrillamoe --moe-liquid --moe-liquid-rules rules.json --moe-liquid-index tail
./agrillamoe --moe-loop 2 --moe-loop-layers 28-39              # max 2 ripetizioni, perplexity > 0.5
./agrillamoe --moe-loop 1 --moe-loop-layers 28-39 --moe-loop-threshold 0.6 \
             --moe-experts 20 --moe-expert-threshold 0.8 --moe-expert-layer-start 25 --moe-expert-layer-end 27
```

## Come è implementato

Il fork llama.cpp (`moe-expansion`) **non viene modificato**. Al configure CMake
lo copia nella build directory e vi applica 11 edit ancorati
(`cmake/AgrillaForkOverlay.cmake`); se il fork cambia e un'ancora non si trova
più esattamente una volta, il configure fallisce dicendo quale edit. La logica
vive nel modulo `moe-ext/` del repository AgrillaMoE:

| file | contenuto |
|---|---|
| `moe-ext/agrilla-moe-ext.h/.cpp` | indici, ladder, post-pass dei pesi liquid, configurazione da env-var, ingresso/uscita del looping, statistiche |
| `moe-ext/agrilla-moe-loop.h` | wrapper del looping (pass stock, ripetizioni, gate per token) |
| `cmake/AgrillaForkOverlay.cmake` | copia del fork + edit in `src/llama-graph.cpp` (`build_moe_ffn`) e `src/llama-context.cpp` (setup, statistiche, riserva nodi) |
| `src/main.cpp` | flag CLI, validazione contro la geometria del modello, traduzione in env-var |

`agrillamoe` traduce i flag in variabili d'ambiente lette dal modulo dentro il
grafo (stesso schema di `LLAMA_MOE_REDUCE` del fork): `LLAMA_MOE_LIQUID`,
`LLAMA_MOE_LIQUID_INDEX`, `LLAMA_MOE_LIQUID_BANDS=S-E:T0:Tn:topE,…`,
`LLAMA_MOE_LIQUID_DECAY_END`, `LLAMA_MOE_LIQUID_NO_DECAY`,
`LLAMA_MOE_LIQUID_RENORM`, `LLAMA_MOE_LOOP`, `LLAMA_MOE_LOOP_LAYERS`,
`LLAMA_MOE_LOOP_INDEX`, `LLAMA_MOE_LOOP_T0`, `LLAMA_MOE_LOOP_TNEXT`,
`LLAMA_MOE_LOOP_DECAY_END`.

## Test

```bash
# unit test (solo ggml CPU, nessun modello): golden di AgrimlxO, i 5 indici contro
# un riferimento scalare, wrapper del looping con router pilotati, parsing config
cmake --build build --target agrillamoe-moe-ext-test && ctest --test-dir build -R moe-ext

# end-to-end: MoE Qwen3 minuscolo generato ad hoc (6 layer, top-4 su 16, router
# alternato deciso/piatto), NGL=99 per provarlo sulla GPU
AGRILLA_BIN=dist/linux/agrillamoe NGL=0  tests/e2e-moe-tiny.sh
AGRILLA_BIN=dist/linux/agrillamoe NGL=99 tests/e2e-moe-tiny.sh
```

Il test end-to-end verifica che i cammini non attivi siano identici allo stock
(liquid con `top_e == K`, looping con soglia 1.0: stesso testo generato a
temperatura 0), che i cammini attivi entrino in gioco (banner, statistiche
`experts/token` e `loop turns/token`, testo diverso) e che le combinazioni non
valide vengano rifiutate prima di avviare il server.

## Note

- La qualità va misurata sul modello reale: queste funzioni cambiano il routing e
  (per il looping) la profondità effettiva di un modello non addestrato per
  questo. Le soglie di default sono il punto di partenza delle note, non valori
  calibrati: il protocollo di calibrazione di AgrimlxO (capture → analyze →
  compare) non è stato portato.
- L'indice e le soglie dipendono dal modello: ricalibrarli prima di fidarsi dei
  numeri su un modello diverso da Qwen3.6-35B-A3B.
