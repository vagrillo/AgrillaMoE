#!/usr/bin/env bash
# End-to-end test of the AgrillaMoE MoE extensions (liquid expansion, layer
# looping) on a tiny generated Qwen3-MoE GGUF.
#
# Checks: the server starts with every option, the untouched paths are
# bit-identical to the stock model (same top logprobs at temperature 0), the
# active paths engage (banner, experts/token and loop-turns stats, logprobs
# change), invalid combinations fail fast before the server starts.
#
#   AGRILLA_BIN=path/to/agrillamoe [MODEL=... VOCAB=... NGL=0|99 PORT=8093] tests/e2e-moe-tiny.sh
#
# NGL=99 runs the same model on the GPU (CUDA/Metal) instead of the CPU.

set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="${AGRILLA_BIN:-$HERE/../dist/linux/agrillamoe}"
MODEL="${MODEL:-/tmp/agrilla-tiny-moe.gguf}"
VOCAB="${VOCAB:-$HOME/models/Qwen3-0.6B-Q8_0.gguf}"
NGL="${NGL:-0}"
PORT="${PORT:-8093}"
LLAMA_DIR="${AGRILLA_LLAMA_DIR:-$HERE/../../repo}"
OUT="${OUT:-/tmp/agrilla-e2e}"

mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "binario non trovato: $BIN (usa AGRILLA_BIN=...)"; exit 2; }
if [ ! -f "$MODEL" ]; then
    python3 -I "$HERE/make_tiny_moe.py" "$MODEL" --vocab-from "$VOCAB" --llama-dir "$LLAMA_DIR" || exit 2
fi

BASE=(-m "$MODEL" -ngl "$NGL" --host 127.0.0.1 --port "$PORT" --no-browser -c 256 -np 1 --reasoning off -fa off)
export LLAMA_MOE_EXPERT_STATS_EVERY=4     # a stats line every 4 decoded tokens
# layer looping is standby-gated at CLI level (docs/moe-liquid-looping.md); these
# e2e checks exercise the module directly, so the gate is lifted here
export AGRILLA_ALLOW_LOOP=1

# Completion request. The random-weights model now and then emits a token (or a
# byte fragment) that the server's chat parser rejects with a 500, so the
# generation is constrained to ASCII letters and spaces by a grammar; the reported
# top logprobs are taken before that constraint, i.e. they fingerprint the real logits.
REQUEST='{"prompt":"The capital of France is","n_predict":10,"temperature":0,"n_probs":3,"grammar":"root ::= [A-Za-z ]+"}'

FAIL=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; FAIL=$((FAIL + 1)); }

# run NAME [server args...] -> $OUT/NAME.json (completion) and $OUT/NAME.log (server).
# Fails when the server does not start or the answer carries no probabilities.
run() {
    local name=$1; shift
    "$BIN" "${BASE[@]}" "$@" > "$OUT/$name.log" 2>&1 &
    local pid=$! ok=0
    for _ in $(seq 1 400); do
        if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ok=1; break; fi
        kill -0 "$pid" 2>/dev/null || break
        sleep 0.2
    done
    if [ "$ok" = 1 ]; then
        curl -s -m 180 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
            -d "$REQUEST" > "$OUT/$name.json"
    else
        echo "--- $name.log ---"; tail -12 "$OUT/$name.log" | cut -c1-200
    fi
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 0.5
    [ "$ok" = 1 ] || return 1
    python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("completion_probabilities") else 1)' "$OUT/$name.json" \
        || { echo "--- $name.json ---"; head -c 300 "$OUT/$name.json"; echo; return 1; }
}

# sig FILE: per-token top logprobs of the generation ("" when the answer is not valid).
# At temperature 0 this is a bit-exact fingerprint of the model output; the bare
# text would hide small changes (with random weights the same token keeps winning).
sig() {
    python3 -I -c '
import json, sys
try:
    cp = json.load(open(sys.argv[1]))["completion_probabilities"]
    print(json.dumps([[t["id"], t["logprob"], [[x["id"], x["logprob"]] for x in t["top_logprobs"]]] for t in cp]))
except Exception:
    pass' "$1"
}

# stat_mean FILE NAME LAYER: token-weighted mean of a per-layer stat over every stats line
stat_mean() {
    grep "$2" "$1" | python3 -I -c '
import re, sys
num = den = 0.0
for line in sys.stdin:
    m = re.search(r"over (\d+) tokens", line)
    v = re.search(r"L" + sys.argv[1] + r":([0-9.]+)", line)
    if m and v:
        num += int(m.group(1)) * float(v.group(1)); den += int(m.group(1))
print("%.2f" % (num / den) if den else "")' "$3"
}

ge() { python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$1" "$2"; }
le() { python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$1" "$2"; }

# sig_close FILE TOL: every logprob within TOL (relative) of the stock run
sig_close() {
    python3 -I -c '
import json, sys
def flat(path):
    cp = json.load(open(path))["completion_probabilities"]
    return [x["logprob"] for t in cp for x in t["top_logprobs"]]
a, b, tol = flat(sys.argv[1]), flat(sys.argv[2]), float(sys.argv[3])
sys.exit(0 if len(a) == len(b) and all(abs(x - y) <= tol * max(1.0, abs(x), abs(y)) for x, y in zip(a, b)) else 1)' "$1" "$OUT/stock.json" "$2"
}

# same_as_stock NAME / differs_from_stock NAME: fingerprint against the stock run.
# On the CPU the untouched paths are bit-identical to stock. On a GPU backend the
# looping graph is bigger (the inactive repetitions are computed and gated to
# zero): the CUDA kernels then get re-planned and a few logits differ by ~1 ULP,
# deterministically and independently of N, so a tolerance is allowed there.
same_as_stock() {
    local s; s="$(sig "$OUT/$1.json")"
    if [ -z "$STOCK" ] || [ -z "$s" ]; then fail "$1: risposta non valida"
    elif [ "$s" = "$STOCK" ]; then pass "$1: logprob identici allo stock (bit a bit)"
    elif [ "$NGL" != 0 ] && sig_close "$OUT/$1.json" 1e-5; then pass "$1: logprob uguali allo stock a meno di ~1 ULP (GPU)"
    else fail "$1: logprob diversi dallo stock"; fi
}
differs_from_stock() {
    local s; s="$(sig "$OUT/$1.json")"
    if [ -n "$STOCK" ] && [ -n "$s" ] && [ "$s" != "$STOCK" ]; then pass "$1: i logprob cambiano rispetto allo stock"
    else fail "$1: logprob identici allo stock (o risposta non valida)"; fi
}

echo "== NGL=$NGL, modello: $MODEL =="

echo "-- stock (nessuna espansione)"
run stock --no-moe-expansion || fail "avvio stock"
STOCK="$(sig "$OUT/stock.json")"
[ -n "$STOCK" ] || fail "stock: nessuna generazione valida"

echo "-- liquid inerte (top_e == top-K nativo): identico allo stock"
cat > "$OUT/rules-inert.json" <<'EOF'
{"index": "tail_rel", "bands": [{"start": 1, "end": 4, "perp_t": 0.8, "perp_next": 0.7, "top_e": 4}]}
EOF
run liquid-inert --moe-liquid --moe-liquid-rules "$OUT/rules-inert.json" || fail "avvio liquid inerte"
same_as_stock liquid-inert

echo "-- liquid attivo (topE 8 sui layer 1-4)"
cat > "$OUT/rules.json" <<'EOF'
{"index": "tail_rel", "bands": [{"start": 1, "end": 4, "perp_t": 0.8, "perp_next": 0.7, "top_e": 8}]}
EOF
run liquid --moe-liquid --moe-liquid-rules "$OUT/rules.json" || fail "avvio liquid"
grep -q "moe: liquid band 1..4" "$OUT/liquid.log" && pass "liquid: banner" || fail "liquid: banner assente"
L1="$(stat_mean "$OUT/liquid.log" 'moe: experts/token avg' 1)"
L2="$(stat_mean "$OUT/liquid.log" 'moe: experts/token avg' 2)"
if [ -n "$L1" ] && ge "$L1" 7.0; then pass "liquid: layer 1 (router piatto) espanso a $L1 esperti/token"; else fail "liquid: layer 1 a $L1 esperti/token (atteso ~8)"; fi
if [ -n "$L2" ] && le "$L2" 5.0; then pass "liquid: layer 2 (router deciso) resta a $L2 esperti/token"; else fail "liquid: layer 2 a $L2 esperti/token (atteso ~4)"; fi
differs_from_stock liquid

echo "-- looping mai attivo (soglia 1.0): identico allo stock"
run loop-off --moe-loop 2 --moe-loop-layers 1-4 --moe-loop-threshold 1.0 --moe-loop-threshold-next 1.0 || fail "avvio loop inerte"
same_as_stock loop-off

echo "-- looping attivo (perplexity > 0.5, N = 2, layer 1-4)"
run loop --moe-loop 2 --moe-loop-layers 1-4 || fail "avvio loop"
grep -q "moe: layer looping: layers 1..4, up to 2 repetition" "$OUT/loop.log" && pass "looping: banner" || fail "looping: banner assente"
T1="$(stat_mean "$OUT/loop.log" 'moe: loop turns/token avg' 1)"
T2="$(stat_mean "$OUT/loop.log" 'moe: loop turns/token avg' 2)"
if [ -n "$T1" ] && ge "$T1" 1.5; then pass "looping: layer 1 (router piatto) $T1 turni/token"; else fail "looping: layer 1 a $T1 turni/token (atteso ~2)"; fi
if [ -n "$T2" ] && le "$T2" 0.6; then pass "looping: layer 2 (router deciso) $T2 turni/token"; else fail "looping: layer 2 a $T2 turni/token (atteso basso)"; fi
differs_from_stock loop

echo "-- looping su un layer + espansione statica su un altro"
run mix --moe-loop 1 --moe-loop-layers 1-1 --moe-experts 8 --moe-expert-layer-start 5 --moe-expert-layer-end 5 || fail "avvio loop + statico"
grep -q "moe: expansion active on layers 5..5" "$OUT/mix.log" && pass "looping + espansione statica: espansione statica sul layer 5" || fail "looping + espansione statica: banner statico assente"
grep -q "moe: layer looping: layers 1..1" "$OUT/mix.log" && pass "looping + espansione statica: looping sul layer 1" || fail "looping + statico: banner looping assente"
differs_from_stock mix

echo "-- combinazioni non valide: devono fallire prima di avviare il server"
check_fail() {   # NAME PATTERN args...
    local name=$1 pat=$2; shift 2
    "$BIN" "${BASE[@]}" --port "$((PORT + 1))" "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ] && grep -q "$pat" "$OUT/$name.log"; then pass "$name: rifiutato (rc=$rc)"
    else fail "$name: accettato (rc=$rc)"; tail -3 "$OUT/$name.log" | cut -c1-200; fi
}
check_fail err-exclusive "mutuamente esclusivo" --moe-liquid --moe-experts 8
check_fail err-reduce "mutuamente esclusivo" --moe-loop 1 --moe-reduce 0.5
check_fail err-bands "fuori dal range dei layer" --moe-liquid            # regole default a 40 layer su un modello a 6
check_fail err-layers "oltre l'ultimo layer" --moe-loop 1 --moe-loop-layers 3-9
check_fail err-tope "top_e" --moe-liquid --moe-liquid-rules <(echo '{"bands":[{"start":1,"end":2,"top_e":32}]}')
check_fail err-index "indice" --moe-loop 1 --moe-loop-index nope

echo
if [ "$FAIL" -eq 0 ]; then echo "E2E PASS (NGL=$NGL)"; else echo "E2E FAIL: $FAIL check falliti"; exit 1; fi
