#!/bin/bash
# Catena finale GPQA: full-198 -> varianti -> test sampling Qwen -> decisione
# -> eventuale full-198 con sampling -> riavvio 8071.
BIN=/root/AgrillaMoE/dist/linux/agrillamoe
MODEL=/workspace/.hf_home/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
PORT=9080

start_server() { # $1 = flags, $2 = log suffix
  pkill -9 -f "agrillamoe.*908[0]" 2>/dev/null; sleep 3
  LLAMA_MOE_EXPERT_STATS_EVERY=128 "$BIN" -m "$MODEL" --host 127.0.0.1 --port $PORT --no-browser -ngl 99 $1 \
    --reasoning-budget 30000 \
    --reasoning-budget-message 'Thinking budget nearly exhausted: conclude your reasoning and answer with a single letter now.' \
    > /root/logs/server-sampling-$2.log 2>&1 &
  for i in $(seq 1 120); do curl -sf -m 4 http://127.0.0.1:$PORT/health >/dev/null 2>&1 && return 0; sleep 5; done
  return 1
}

STOCK_FLAGS="--no-moe-expansion --moe-no-prefill"
STATIC_FLAGS="--moe-experts 20 --moe-expert-threshold 0.8 --moe-expert-layer-start 25 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill"

# ---- 1) attesa full-198
until grep -q GPQA_FULL_DONE /root/logs/gpqa-full.log 2>/dev/null; do sleep 300; done
echo "[1] FULL198 DONE $(date +%H:%M:%S)"; grep " => " /root/logs/gpqa-full.log
tmux kill-session -t gpqa 2>/dev/null

# ---- 2) varianti sui soli errori static
tmux new-session -d -s gpqa "python3 -u /root/AgrillaMoE/run_gpqa_variants.py > /root/logs/gpqa-variants.log 2>&1"
until grep -q GPQA_VARIANTS_DONE /root/logs/gpqa-variants.log 2>/dev/null; do sleep 300; done
echo "[2] VARIANTS DONE $(date +%H:%M:%S)"; grep -A4 "RIASSUNTO" /root/logs/gpqa-variants.log

# best variante (per recupero greedy) e suoi flag
read BEST_NAME VAR_FLAGS <<< "$(python3 - <<'PY'
import json
d = json.load(open('/root/gpqa_variants_results.json'))
best = max(d, key=lambda k: d[k].get('recovered', 0))
flags = {
 'static-A-3-39-t08': '--moe-experts 20 --moe-expert-threshold 0.8 --moe-expert-layer-start 3 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill',
 'static-B-15-39-t08': '--moe-experts 20 --moe-expert-threshold 0.8 --moe-expert-layer-start 15 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill',
 'static-C-15-39-t07': '--moe-experts 20 --moe-expert-threshold 0.7 --moe-expert-layer-start 15 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill',
}
print(best, flags[best])
PY
)"
echo "[2b] best variante: $BEST_NAME"

# ---- 3) test sampling Qwen sui subset (errate greedy + >10K tok)
start_server "$STOCK_FLAGS" stock && python3 /root/sampling_test.py --phase stock --out /root/gpqa_sampling_stock.json
start_server "$STATIC_FLAGS" static && python3 /root/sampling_test.py --phase static --out /root/gpqa_sampling_static.json
start_server "$VAR_FLAGS" variant && python3 /root/sampling_test.py --phase variant --out /root/gpqa_sampling_variant.json

STOCK_REC=$(python3 -c "import json;print(json.load(open('/root/gpqa_sampling_stock.json'))['recovered'])")
STATIC_REC=$(python3 -c "import json;print(json.load(open('/root/gpqa_sampling_static.json'))['recovered'])")
VAR_REC=$(python3 -c "import json;print(json.load(open('/root/gpqa_sampling_variant.json'))['recovered'])")
echo "[3] SAMPLING: stock=$STOCK_REC static=$STATIC_REC var($BEST_NAME)=$VAR_REC"

# ---- 4) decisione
DO_FULL=no
if [ "$STOCK_REC" -gt 0 ] && { [ "$STATIC_REC" -gt 0 ] || [ "$VAR_REC" -gt "$STATIC_REC" ]; }; then
  DO_FULL=yes
fi
echo "[4] DO_FULL=$DO_FULL"
if [ "$DO_FULL" = yes ]; then
  python3 -u /root/AgrillaMoE/run_gpqa_full_sampled.py > /root/logs/gpqa-sampled.log 2>&1
  echo "[4b] SAMPLED FULL DONE $(date +%H:%M:%S)"; grep " => " /root/logs/gpqa-sampled.log
  grep -A6 "PAIRED" /root/logs/gpqa-sampled.log | head -8
fi

# ---- 5) riavvio 8071 static-full
pkill -9 -f "agrillamoe.*908[0]" 2>/dev/null; sleep 2
tmux kill-session -t srv 2>/dev/null
tmux new-session -d -s srv "$BIN -m '$MODEL' --port 8071 $STATIC_FLAGS --fit off > /root/logs/server-q4-api.log 2>&1"
echo "[5] 8071 RESTARTED"
echo ORCHESTRATE_DONE
