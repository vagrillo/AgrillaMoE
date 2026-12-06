#!/usr/bin/env python3
"""GPQA-Diamond varianti static: ri-esegue SOLO le domande che lo static
full-198 ha sbagliato ESCLUDENDO le over-budget (>=30000 tok), con 3 configurazioni di espansione:

  A) thr 0.8, layers 3-39  + filtro full  (tutti i 10 layer full)
  B) thr 0.8, layers 15-39 + filtro full  (7 layer full)
  C) thr 0.7, layers 15-39 + filtro full  (7 layer full, soglia piu' aperta)

Protocollo identico al main run: stessi prompt (dalle predictions static,
stesso shuffle e formato ANSWER: X), temperature 0, budget 30000/cap 32768,
--moe-no-prefill su tutte. Runner diretto (curl), niente evalscope.
"""
import json, re, glob, subprocess, time, os, urllib.request

BUDGET = 30000
MODEL_PATH = "/workspace/.hf_home/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
BINARY_PATH = "/root/AgrillaMoE/dist/linux/agrillamoe"
PORT = 9080
STATIC_PRED = "/root/gpqa-final-static-25-39-full/20261205_221754/predictions/qwen4-35b-static-25-39-full/gpqa_diamond_default.jsonl"

VARIANTS = [
    {"name": "static-A-3-39-t08", "flags": "--moe-experts 20 --moe-expert-threshold 0.8 "
     "--moe-expert-layer-start 3 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill"},
    {"name": "static-B-15-39-t08", "flags": "--moe-experts 20 --moe-expert-threshold 0.8 "
     "--moe-expert-layer-start 15 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill"},
    {"name": "static-C-15-39-t07", "flags": "--moe-experts 20 --moe-expert-threshold 0.7 "
     "--moe-expert-layer-start 15 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill"},
]


def wait_health(timeout=240):
    for i in range(timeout):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return True
        except Exception:
            time.sleep(5)
    return False


def start_server(flags):
    print("  server flags: %s" % flags, flush=True)
    os.system("tmux kill-session -t agrilla 2>/dev/null; pkill -9 -f 'agrillamoe.*908[0]' 2>/dev/null; sleep 3")
    cmd = (f"LLAMA_MOE_EXPERT_STATS_EVERY=128 '{BINARY_PATH}' -m '{MODEL_PATH}' "
           f"--host 127.0.0.1 --port {PORT} --no-browser -ngl 99 {flags} "
           f"--reasoning-budget {BUDGET} "
           f"--reasoning-budget-message 'Thinking budget nearly exhausted: conclude your reasoning and answer with a single letter now.' "
           f"> /root/logs/server-gpqa-variants.log 2>&1")
    subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    time.sleep(3)
    return wait_health()


def load_errors():
    """Domande sbagliate dallo static full-198: prompt esatto + risposta attesa."""
    p = sorted(glob.glob(STATIC_PRED))[0] if "[" not in STATIC_PRED else None
    import glob as g
    p = sorted(g.glob(STATIC_PRED))[0]
    errs = {}
    for line in open(p):
        d = json.loads(line)
        prompt = d["messages"][0]["content"]
        correct = d["metadata"]["correct_answer"].strip()
        opts = dict(re.findall(r"^([A-D])\)\s*(.+)$", prompt, re.MULTILINE))
        msg = d["model_output"]["choices"][0]["message"]
        txt = next((q.get("text") or "" for q in msg["content"] if q.get("type") == "text"), "")
        m = re.search(r"ANSWER:\s*([A-D])", txt, re.IGNORECASE)
        letter = m.group(1).upper() if m else ""
        chosen = opts.get(letter, "").strip()
        tok = (msg.get("perf_metrics") or {}).get("output_tokens") or 0
        if chosen != correct and tok < 30000:
            errs[d["index"]] = {"prompt": prompt, "correct": correct}
    return errs


def ask(q, variant=None):
    body = {
        "model": "q",
        "messages": [{"role": "user", "content": q["prompt"]}],
        "temperature": 0,
        "max_tokens": 32768,
    }
    out = subprocess.run(["curl", "-s", "-m", "3600", f"http://127.0.0.1:{PORT}/v1/chat/completions",
                          "-H", "Content-Type: application/json", "-d", json.dumps(body)],
                         capture_output=True, text=True)
    d = json.loads(out.stdout)
    msg = d["choices"][0]["message"]
    txt = next((q2.get("text") or "" for q2 in msg["content"] if q2.get("type") == "text"), "") \
        if isinstance(msg.get("content"), list) else (msg.get("content") or "")
    m = re.search(r"ANSWER:\s*([A-D])", txt, re.IGNORECASE)
    letter = m.group(1).upper() if m else ""
    pm = msg.get("perf_metrics") or msg.get("metadata") or {}
    return letter, txt


def main():
    errs = load_errors()
    print("domande sbagliate da static: %d -> %s" % (len(errs), sorted(errs)), flush=True)
    results = {}
    for v in VARIANTS:
        print("\n=== VARIANTE %s ===" % v["name"], flush=True)
        if not start_server(v["flags"]):
            results[v["name"]] = {"error": "server fail"}
            continue
        rec = 0
        perq = {}
        for idx in sorted(errs):
            q = errs[idx]
            letter, txt = ask(q)
            chosen_ok = False
            m2 = re.search(r"^([A-D])\)\s*(.+)$", q["prompt"], re.MULTILINE)
            # mappa lettera -> testo
            opts = dict(re.findall(r"^([A-D])\)\s*(.+)$", q["prompt"], re.MULTILINE))
            chosen = opts.get(letter, "").strip()
            chosen_ok = chosen == q["correct"]
            if chosen_ok:
                rec += 1
            perq[idx] = {"letter": letter, "ok": chosen_ok}
            print("  idx %3d attesa=%-30s data=%s(%s) %s | %.40s" % (
                idx, q["correct"][:28], letter or "-", chosen[:12], "OK" if chosen_ok else "FAIL", txt), flush=True)
        results[v["name"]] = {"recovered": rec, "total": len(errs), "perq": perq}
        print("  => %s: recuperate %d/%d" % (v["name"], rec, len(errs)), flush=True)
        with open("/root/gpqa_variants_results.json", "w") as f:
            json.dump(results, f, indent=2)
        os.system("pkill -9 -f 'agrillamoe.*908[0]' 2>/dev/null; sleep 3")

    print("\n=== RIASSUNTO VARIANTI (errori static: %d) ===" % len(errs), flush=True)
    for v in VARIANTS:
        r = results.get(v["name"], {})
        print("%-22s recuperate %s/%s" % (v["name"], r.get("recovered"), r.get("total")), flush=True)
    print("GPQA_VARIANTS_DONE", flush=True)


if __name__ == "__main__":
    main()
