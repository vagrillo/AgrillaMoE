#!/usr/bin/env bash
# End-to-end test of the AgrillaMoE MoE extensions (liquid expansion, layer
# looping) on a tiny generated Qwen3-MoE GGUF.
#
# Checks: the server starts with every option, the untouched paths are
# bit-identical to the stock model (same generated text at temperature 0), the
# active paths engage (banner, experts/token and loop-turns stats), invalid
# combinations fail fast before the server starts.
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

FAIL=0
pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; FAIL=$((FAIL + 1)); }

# run NAME [server args...] -> $OUT/NAME.json (completion) and $OUT/NAME.log (server)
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
            -d '{"prompt":"The capital of France is","n_predict":10,"temperature":0,"n_probs":3}' > "$OUT/$name.json"
    else
        echo "--- $name.log ---"; tail -12 "$OUT/$name.log" | cut -c1-200
    fi
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    sleep 0.5
    [ "$ok" = 1 ]
}

# content FILE: the generated text
content() {
    python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1])).get("content",""))' "$1"
}

# stat FILE NAME LAYER: the per-layer value of a stats line ("... L1:8.0 L2:4.0 ...")
stat_layer() {
    grep -o "L$3:[0-9.]*" <(grep "$2" "$1" | tail -1) | head -1 | cut -d: -f2
}

ge() { python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)' "$1" "$2"; }
le() { python3 -I -c 'import sys; sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)' "$1" "$2"; }

echo "== NGL=$NGL, modello: $MODEL =="

echo "-- stock (nessuna espansione)"
run stock --no-moe-expansion || fail "avvio stock"
STOCK="$(content "$OUT/stock.json")"
[ -n "$STOCK" ] || fail "stock: nessuna generazione (contenuto vuoto)"

echo "-- liquid inerte (top_e == top-K nativo): identico allo stock"
cat > "$OUT/rules-inert.json" <<'EOF'
{"index": "tail_rel", "bands": [{"start": 1, "end": 4, "perp_t": 0.8, "perp_next": 0.7, "top_e": 4}]}
EOF
run liquid-inert --moe-liquid --moe-liquid-rules "$OUT/rules-inert.json" || fail "avvio liquid inerte"
if [ -n "$STOCK" ] && [ "$STOCK" = "$(content "$OUT/liquid-inert.json")" ]; then
    pass "liquid inerte: testo identico allo stock"
else
    fail "liquid inerte: testo diverso dallo stock"
fi

echo "-- liquid attivo (topE 8 sui layer 1-4)"
cat > "$OUT/rules.json" <<'EOF'
{"index": "tail_rel", "bands": [{"start": 1, "end": 4, "perp_t": 0.8, "perp_next": 0.7, "top_e": 8}]}
EOF
run liquid --moe-liquid --moe-liquid-rules "$OUT/rules.json" || fail "avvio liquid"
grep -q "moe: liquid band 1..4" "$OUT/liquid.log" && pass "liquid: banner" || fail "liquid: banner assente"
L1="$(stat_layer "$OUT/liquid.log" 'moe: experts/token avg' 1)"
L2="$(stat_layer "$OUT/liquid.log" 'moe: experts/token avg' 2)"
if [ -n "$L1" ] && ge "$L1" 7.0; then pass "liquid: layer 1 (router piatto) espanso a $L1 esperti/token"; else fail "liquid: layer 1 a $L1 esperti/token (atteso ~8)"; fi
if [ -n "$L2" ] && le "$L2" 5.0; then pass "liquid: layer 2 (router deciso) resta a $L2 esperti/token"; else fail "liquid: layer 2 a $L2 esperti/token (atteso ~4)"; fi
if [ -n "$STOCK" ] && [ "$STOCK" != "$(content "$OUT/liquid.json")" ]; then
    pass "liquid attivo: il testo generato cambia rispetto allo stock"
else
    fail "liquid attivo: testo identico allo stock"
fi

echo "-- looping mai attivo (soglia 1.0): identico allo stock"
run loop-off --moe-loop 2 --moe-loop-layers 1-4 --moe-loop-threshold 1.0 --moe-loop-threshold-next 1.0 || fail "avvio loop inerte"
if [ -n "$STOCK" ] && [ "$STOCK" = "$(content "$OUT/loop-off.json")" ]; then
    pass "looping inerte: testo identico allo stock"
else
    fail "looping inerte: testo diverso dallo stock"
fi

echo "-- looping attivo (perplexity > 0.5, N = 2, layer 1-4)"
run loop --moe-loop 2 --moe-loop-layers 1-4 || fail "avvio loop"
grep -q "moe: layer looping: layers 1..4, up to 2 repetition" "$OUT/loop.log" && pass "looping: banner" || fail "looping: banner assente"
T1="$(stat_layer "$OUT/loop.log" 'moe: loop turns/token avg' 1)"
T2="$(stat_layer "$OUT/loop.log" 'moe: loop turns/token avg' 2)"
if [ -n "$T1" ] && ge "$T1" 1.5; then pass "looping: layer 1 (router piatto) $T1 turni/token"; else fail "looping: layer 1 a $T1 turni/token (atteso ~2)"; fi
if [ -n "$T2" ] && le "$T2" 0.5; then pass "looping: layer 2 (router deciso) $T2 turni/token"; else fail "looping: layer 2 a $T2 turni/token (atteso ~0)"; fi
if [ -n "$STOCK" ] && [ "$STOCK" != "$(content "$OUT/loop.json")" ]; then
    pass "looping attivo: il testo generato cambia rispetto allo stock"
else
    fail "looping attivo: testo identico allo stock"
fi

echo "-- looping su un layer + espansione statica su un altro"
run mix --moe-loop 1 --moe-loop-layers 1-1 --moe-experts 8 --moe-expert-layer-start 5 --moe-expert-layer-end 5 || fail "avvio loop + statico"
grep -q "moe: liquid expansion\|moe: expansion active on layers 5..5" "$OUT/mix.log" && pass "looping + espansione statica: banner" || fail "looping + espansione statica: banner assente"
grep -q "moe: layer looping: layers 1..1" "$OUT/mix.log" && pass "looping + espansione statica: looping attivo sul layer 1" || fail "looping + statico: banner looping assente"

echo "-- combinazioni non valide: devono fallire prima di avviare il server"
check_fail() {   # NAME PATTERN args...
    local name=$1 pat=$2; shift 2
    "$BIN" "${BASE[@]}" --port "$((PORT + 1))" "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    if [ "$rc" -ne 0 ] && grep -q "$pat" "$OUT/$name.log"; then pass "$name: rifiutato (rc=$rc)"; else fail "$name: accettato (rc=$rc)"; tail -3 "$OUT/$name.log"; fi
}
check_fail err-exclusive "mutuamente esclusivo" --moe-liquid --moe-experts 8
check_fail err-reduce "mutuamente esclusivo" --moe-loop 1 --moe-reduce 0.5
check_fail err-bands "fuori dal range dei layer" --moe-liquid            # regole default a 40 layer su un modello a 6
check_fail err-layers "oltre l'ultimo layer" --moe-loop 1 --moe-loop-layers 3-9
check_fail err-tope "top_e" --moe-liquid --moe-liquid-rules <(echo '{"bands":[{"start":1,"end":2,"top_e":32}]}')
check_fail err-index "indice" --moe-loop 1 --moe-loop-index nope

echo
if [ "$FAIL" -eq 0 ]; then echo "E2E PASS (NGL=$NGL)"; else echo "E2E FAIL: $FAIL check falliti"; exit 1; fi
