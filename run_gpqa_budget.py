#!/usr/bin/env python3
"""GPQA-Diamond A/B con reasoning-budget (protocollo uniforme alla suite).

stock-q4 vs liquid-5-35, entrambi con --reasoning-budget 30000 su cap 32768:
le domande piu' lunghe chiudono il thinking e producono comunque la lettera.
Al termine, analisi paired per-domanda dai reviews (stesso evalscope = stesso shuffle).
"""
import json, subprocess, time, os, urllib.request

CONFIGS = [
    {"name": "stock-q4", "flags": "--no-moe-expansion", "desc": "Stock Q4 baseline"},
    {"name": "liquid-5-35", "flags": "--moe-liquid --moe-liquid-rules /root/rules-5-35.json", "desc": "Liquid 5-35"},
]

MODEL_PATH = "/root/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
BINARY_PATH = "/root/AgrillaMoE/dist/linux/agrillamoe"
PORT = 9080
EVALSCOPE = "/usr/local/bin/evalscope"


def wait_health(timeout=180):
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
    cmd = (f"LLAMA_MOE_EXPERT_STATS_EVERY=128 {BINARY_PATH} -m {MODEL_PATH} "
           f"--host 127.0.0.1 --port {PORT} --no-browser -ngl 99 {flags} "
           f"--reasoning-budget {budget} "
           f"--reasoning-budget-message 'Thinking budget nearly exhausted: conclude your reasoning and answer with a single letter now.' "
           f"> /root/logs/server-gpqa-budget.log 2>&1")
    subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    time.sleep(3)
    return wait_health()


def run_eval(name):
    gen = '{"temperature":0,"max_tokens":32768,"timeout":3600,"stream":true}'
    cmd = (f"{EVALSCOPE} eval --model qwen36-35b-{name} --api-url http://127.0.0.1:{PORT}/v1 "
           f"--datasets gpqa_diamond --generation-config '{gen}' --eval-batch-size 4 "
           f"--work-dir /root/gpqa-budget-{name}")
    print("  " + cmd, flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=8 * 3600)
    print(f"  evalscope rc={r.returncode}", flush=True)
    if r.stderr:
        print(r.stderr[-400:], flush=True)


def read_reviews(name):
    import glob
    out = {}
    for p in glob.glob(f"/root/gpqa-budget-{name}/**/reviews/*/gpqa_diamond_default.jsonl", recursive=True):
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
        print(f"\n=== GPQA budget / {cfg['name']} — {cfg['desc']} ===", flush=True)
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
        with open("/root/gpqa_budget_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # paired
    if "stock-q4" in results and "liquid-5-35" in results and "acc" in results["stock-q4"]:
        a, b = read_reviews("stock-q4"), read_reviews("liquid-5-35")
        ids = sorted(set(a) & set(b))
        sonly = [i for i in ids if a[i]["acc"] and not b[i]["acc"]]
        lonly = [i for i in ids if b[i]["acc"] and not a[i]["acc"]]
        ties = sum(1 for i in ids if a[i]["acc"] and b[i]["acc"])
        same_tgt = sum(1 for i in ids if a[i]["tgt"] == b[i]["tgt"])
        print(f"\n=== PAIRED n={len(ids)}, shuffle identico {same_tgt}/{len(ids)} ===", flush=True)
        print(f"stock-only {len(sonly)} {sonly}", flush=True)
        print(f"liquid-only {len(lonly)} {lonly}", flush=True)
        print(f"ties {ties} | net stock {len(sonly)-len(lonly):+d}", flush=True)
        from math import comb
        nd = len(sonly) + len(lonly)
        p = sum(comb(nd, k) for k in range(min(len(sonly), len(lonly)) + 1)) / 2**nd * 2 if nd else 1
        print(f"sign test p = {min(p, 1):.4f}", flush=True)
        with open("/root/gpqa_budget_paired.json", "w") as f:
            json.dump({"stock_only": sonly, "liquid_only": lonly, "ties": ties, "p": min(p, 1)}, f, indent=2)


if __name__ == "__main__":
    main()