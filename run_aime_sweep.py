#!/usr/bin/env python3
"""AIME 2026 sweep: 8 configurazioni MoE su 30 problemi (greedy, thinking, cap 32k)."""
import json, subprocess, time, os, glob, urllib.request

CONFIGS = [
    {"name": "stock-q4", "flags": "--no-moe-expansion", "desc": "Stock Q4 baseline"},
    {"name": "liquid-5-35", "flags": "--moe-liquid --moe-liquid-rules /root/rules-5-35.json", "desc": "Liquid 5-35 baseline"},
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

def start_server(flags):
    print("  Starting server with flags: " + flags, flush=True)
    os.system("tmux kill-session -t agrilla 2>/dev/null; pkill -9 -f agrillamoe 2>/dev/null; sleep 3")
    # reasoning budget 30k su cap 32768: il thinking viene chiuso forzatamente (</think>
    # iniettato) e il modello produce comunque una risposta finale, giusta o sbagliata
    cmd = (f"LLAMA_MOE_EXPERT_STATS_EVERY=128 {BINARY_PATH} -m {MODEL_PATH} "
           f"--host 127.0.0.1 --port {PORT} --no-browser -ngl 99 {flags} "
           f"--reasoning-budget 30000 "
           f"--reasoning-budget-message 'Thinking budget nearly exhausted: conclude your reasoning and give the final integer answer now.' "
           f"> /root/logs/server-aime.log 2>&1")
    subprocess.Popen(cmd, shell=True, preexec_fn=os.setsid)
    time.sleep(3)
    return wait_health()

def run_bench(name):
    print(f"  Running bench-aime for {name}...", flush=True)
    r = subprocess.run(f"python3 /root/bench-aime.py --tag aime-{name} --port {PORT} "
                       f"--workers 4 --max-tokens 32768", shell=True,
                       capture_output=True, text=True, timeout=8 * 3600)
    print(r.stdout[-2000:] if r.stdout else "", flush=True)
    if r.returncode != 0:
        print("  bench rc=" + str(r.returncode) + " stderr: " + (r.stderr[-500:] if r.stderr else ""), flush=True)
    sp = f"/root/bench/aime-{name}.summary.json"
    if os.path.exists(sp):
        s = json.load(open(sp))
        return {"name": name, "acc": s["accuracy"], "correct": s["correct"],
                "n": s["n"], "tokens_mean": s["tokens_mean"], "truncated": s["truncated"]}
    return {"name": name, "acc": 0, "error": "no summary"}

def main():
    results = []
    for cfg in CONFIGS:
        print(f"\n=== AIME 2026 / {cfg['name']} — {cfg['desc']} ===", flush=True)
        if not start_server(cfg["flags"]):
            results.append({"name": cfg["name"], "acc": 0, "error": "server fail"})
        else:
            try:
                results.append(run_bench(cfg["name"]))
            except Exception as e:
                results.append({"name": cfg["name"], "acc": 0, "error": str(e)})
            finally:
                os.system(f"pkill -f 'agrillamoe.*{PORT}' 2>/dev/null; sleep 3")
        print("Result: " + json.dumps(results[-1]), flush=True)
        with open("/root/aime_sweep_results.json", "w") as f:
            json.dump(results, f, indent=2)
        time.sleep(10)

    print("\n=== FINAL ===", flush=True)
    for r in results:
        print(json.dumps(r), flush=True)
    with open("/root/aime_sweep_final.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()