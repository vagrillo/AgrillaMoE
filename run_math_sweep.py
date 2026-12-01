#!/usr/bin/env python3
"""Sweep MoE parametrico su benchmark matematici (AIME 2026, HMMT feb 2025, ...).

Esempi:
  # quick feedback HMMT: 10 problemi sparsi, 4 config, budget 16k (~45 min)
  python3 run_math_sweep.py --dataset /root/hmmt25.parquet --prefix hmmt \
      --budget 16000 --limit 10 --stride 3 \
      --configs stock-q4,liquid-5-35,liquid-high-threshold,exp20-q4

  # sweep completa AIME 2026 (8 config, budget 30k)
  python3 run_math_sweep.py --dataset /root/aime2026/train.parquet --prefix aime
"""
import argparse, json, subprocess, time, os, glob, urllib.request

ALL_CONFIGS = [
    {"name": "stock-q4", "flags": "--no-moe-expansion", "desc": "Stock Q4 baseline"},
    {"name": "liquid-5-35", "flags": "--moe-liquid --moe-liquid-rules /root/rules-5-35.json", "desc": "Liquid 5-35 baseline"},
    {"name": "liquid-5-35-v2", "flags": "--moe-liquid --moe-liquid-rules /root/rules-5-35-v2.json", "desc": "Liquid 5-35 v2: 14-27 topE 14, 28-35 topE 18"},
    {"name": "liquid-high-threshold", "flags": "--moe-liquid --moe-liquid-rules /root/rules-high-threshold.json", "desc": "Liquid soglie alte 0.9/0.8/0.6"},
    {"name": "liquid-5-39", "flags": "--moe-liquid --moe-liquid-rules /root/rules-5-39.json", "desc": "Liquid esteso 5-39"},
    {"name": "liquid-high-thresh-5-39", "flags": "--moe-liquid --moe-liquid-rules /root/rules-high-threshold-5-39.json", "desc": "Soglie alte + esteso 5-39"},
    {"name": "liquid-5-35-loop2", "flags": "--moe-liquid --moe-liquid-rules /root/rules-5-35.json --moe-loop 2 --moe-loop-layers 28-35", "desc": "Liquid 5-35 + looping 2 su 28-35"},
    {"name": "liquid-high-loop2", "flags": "--moe-liquid --moe-liquid-rules /root/rules-high-threshold.json --moe-loop 2 --moe-loop-layers 28-35", "desc": "Soglie alte + looping 2 su 28-35"},
    {"name": "exp20-q4", "flags": "--moe-experts 20 --moe-expert-threshold 0.8 --moe-expert-layer-start 27 --moe-expert-layer-end 39", "desc": "Exp20 stile paper gate[27-39] su Q4"},
]

MODEL_PATH = "/root/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"
BINARY_PATH = "/root/AgrillaMoE/dist/linux/agrillamoe"
PORT = 9080


def wait_health(timeout=180):
    for i in range(timeout):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            print("  Server healthy!", flush=True)
            return True
        except Exception:
            time.sleep(5)
    print("  Server health check TIMEOUT", flush=True)
    return False


def start_server(flags, budget):
    print(f"  Starting server (reasoning-budget {budget}) flags: " + flags, flush=True)
    os.system("tmux kill-session -t agrilla 2>/dev/null; pkill -9 -f agrillamoe 2>/dev/null; sleep 3")
    cmd = (f"LLAMA_MOE_EXPERT_STATS_EVERY=128 {BINARY_PATH} -m {MODEL_PATH} "
           f"--host 127.0.0.1 --port {PORT} --no-browser -ngl 99 {flags} "
           f"--reasoning-budget {budget} "
           f"--reasoning-budget-message 'Thinking budget nearly exhausted: conclude your reasoning and give the final integer answer now.' "
           f"> /root/logs/server-math.log 2>&1")
    subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    time.sleep(3)
    return wait_health()


def run_bench(name, args):
    tag = f"{args.prefix}-{name}"
    print(f"  Running bench for {tag}...", flush=True)
    cmd = (f"python3 /root/bench-aime.py --tag {tag} --port {PORT} "
           f"--workers 4 --max-tokens 32768 --dataset {args.dataset} "
           f"--stride {args.stride} --limit {args.limit}")
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=8 * 3600)
    print(r.stdout[-2000:] if r.stdout else "", flush=True)
    if r.returncode != 0:
        print("  bench rc=" + str(r.returncode) + " stderr: " + (r.stderr[-500:] if r.stderr else ""), flush=True)
    sp = f"/root/bench/{tag}.summary.json"
    if os.path.exists(sp):
        s = json.load(open(sp))
        return {"name": name, "acc": s["accuracy"], "correct": s["correct"],
                "n": s["n"], "tokens_mean": s["tokens_mean"], "truncated": s["truncated"]}
    return {"name": name, "acc": 0, "error": "no summary"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="/root/aime2026/train.parquet")
    ap.add_argument("--prefix", default="math")
    ap.add_argument("--budget", type=int, default=30000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--configs", default="",
                    help="nomi separati da virgola; vuoto = tutte e 8")
    args = ap.parse_args()

    sel = [c for c in ALL_CONFIGS
           if not args.configs or c["name"] in args.configs.split(",")]

    results = []
    out_path = f"/root/{args.prefix}_sweep_results.json"
    for cfg in sel:
        print(f"\n=== {args.prefix} / {cfg['name']} — {cfg['desc']} ===", flush=True)
        if not start_server(cfg["flags"], args.budget):
            results.append({"name": cfg["name"], "acc": 0, "error": "server fail"})
        else:
            try:
                results.append(run_bench(cfg["name"], args))
            except Exception as e:
                results.append({"name": cfg["name"], "acc": 0, "error": str(e)})
            finally:
                os.system(f"pkill -f 'agrillamoe.*{PORT}' 2>/dev/null; sleep 3")
        print("Result: " + json.dumps(results[-1]), flush=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        time.sleep(10)

    print("\n=== FINAL ===", flush=True)
    for r in results:
        print(json.dumps(r), flush=True)
    with open(f"/root/{args.prefix}_sweep_final.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()