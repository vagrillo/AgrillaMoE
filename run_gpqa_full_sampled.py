#!/usr/bin/env python3
"""GPQA-Diamond finale — Qwen4-35B-A3B, reasoning budget 30000 su cap 32768.

Confronto: stock-8 vs static 25-39 full, ENTRAMBE senza espansione in prefill
(--moe-no-prefill: il prompt gira con routing nativo top-K, l'espansione vale
solo per la generazione). Protocollo identico alla suite: evalscope, batch 4,
stesso shuffle => analisi paired per-domanda.
"""
import json, subprocess, time, os, urllib.request

CONFIGS = [
    {"name": "stock-8", "flags": "--no-moe-expansion --moe-no-prefill",
     "desc": "Stock top-8 (nessuna espansione), prefill senza espansione"},
    {"name": "static-25-39-full", "flags": "--moe-experts 20 --moe-expert-threshold 0.8 "
     "--moe-expert-layer-start 25 --moe-expert-layer-end 39 --moe-attn-filter full --moe-no-prefill",
     "desc": "Static e20/0.8 layers 25-39 filtro full, prefill senza espansione"},
]

MODEL_PATH = "/workspace/.hf_home/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
BINARY_PATH = "/root/AgrillaMoE/dist/linux/agrillamoe"
PORT = 9080
EVALSCOPE = "/usr/local/bin/evalscope"


def wait_health(timeout=240):
    for i in range(timeout):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return True
        except Exception:
            time.sleep(5)
    return False


def start_server(flags, budget):
    print(f"  server (budget {budget}) flags: {flags}", flush=True)
    os.system("tmux kill-session -t agrilla 2>/dev/null; pkill -9 -f agrillamoe 2>/dev/null; sleep 3")
    cmd = (f"LLAMA_MOE_EXPERT_STATS_EVERY=128 {BINARY_PATH} -m '{MODEL_PATH}' "
           f"--host 127.0.0.1 --port {PORT} --no-browser -ngl 99 {flags} "
           f"--reasoning-budget {budget} "
           f"--reasoning-budget-message 'Thinking budget nearly exhausted: conclude your reasoning and answer with a single letter now.' "
           f"> /root/logs/server-gpqa-final.log 2>&1")
    subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    time.sleep(3)
    return wait_health()


def run_eval(name):
    gen = '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0,"max_tokens":32768,"timeout":3600,"stream":true}'
    cmd = (f"{EVALSCOPE} eval --model qwen4-35b-{name} --api-url http://127.0.0.1:{PORT}/v1 "
           f"--datasets gpqa_diamond --generation-config '{gen}' --eval-batch-size 1 --limit 50 "
           f"--work-dir /root/gpqa-sampled-{name}")
    print("  " + cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10 * 3600)
    print(f"  evalscope rc={r.returncode}", flush=True)
    if r.stderr:
        print(r.stderr[-400:], flush=True)


def read_reviews(name):
    import glob
    out = {}
    for p in glob.glob(f"/root/gpqa-sampled-{name}/**/reviews/*/gpqa_diamond_default.jsonl", recursive=True):
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                sc = r["sample_score"]["score"]
                v = sc["value"]
                out[r["index"]] = {"acc": float(v.get("acc", v.get("accuracy", 0))) > 0.5,
                                   "pred": sc.get("extracted_prediction"), "tgt": r.get("target")}
    return out


def main():
    results = {}
    for cfg in CONFIGS:
        print(f"\n=== GPQA finale / {cfg['name']} — {cfg['desc']} ===", flush=True)
        if not start_server(cfg["flags"], 30000):
            results[cfg["name"]] = {"error": "server fail"}
            continue
        try:
            run_eval(cfg["name"])
            rev = read_reviews(cfg["name"])
            n = len(rev)
            c = sum(1 for x in rev.values() if x["acc"])
            results[cfg["name"]] = {"n": n, "correct": c, "acc": round(c / n, 4) if n else 0}
            print(f"  => {cfg['name']}: {c}/{n} = {c / n * 100:.2f}%", flush=True)
        except Exception as e:
            results[cfg["name"]] = {"error": str(e)}
        finally:
            os.system(f"pkill -f 'agrillamoe.*{PORT}' 2>/dev/null; sleep 3")
        with open("/root/gpqa_sampled_results.json", "w") as f:
            json.dump(results, f, indent=2)

    if "stock-8" in results and "static-25-39-full" in results and "acc" in results["stock-8"]:
        a, b = read_reviews("stock-8"), read_reviews("static-25-39-full")
        ids = sorted(set(a) & set(b))
        sonly = [i for i in ids if a[i]["acc"] and not b[i]["acc"]]
        lonly = [i for i in ids if b[i]["acc"] and not a[i]["acc"]]
        ties = sum(1 for i in ids if a[i]["acc"] and b[i]["acc"])
        same_tgt = sum(1 for i in ids if a[i]["tgt"] == b[i]["tgt"])
        print(f"\n=== PAIRED n={len(ids)}, shuffle identico {same_tgt}/{len(ids)} ===", flush=True)
        print(f"stock-only {len(sonly)} {sonly}", flush=True)
        print(f"static-only {len(lonly)} {lonly}", flush=True)
        print(f"ties {ties} | net static {len(lonly)-len(sonly):+d}", flush=True)
        from math import comb
        nd = len(sonly) + len(lonly)
        p = sum(comb(nd, k) for k in range(min(len(sonly), len(lonly)) + 1)) / 2**nd * 2 if nd else 1
        print(f"sign test p = {min(p, 1):.4f}", flush=True)
        with open("/root/gpqa_sampled_paired.json", "w") as f:
            json.dump({"stock_only": sonly, "static_only": lonly, "ties": ties, "p": min(p, 1)}, f, indent=2)

    print("\nGPQA_SAMPLED_DONE", flush=True)


if __name__ == "__main__":
    main()
