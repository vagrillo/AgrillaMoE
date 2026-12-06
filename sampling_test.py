#!/usr/bin/env python3
"""Test sampling Qwen (temp 1.0, top_p 0.95, top_k 20) sul subset:
domande con >10000 token di reasoning E risposte ERRATE (greedy) dalla
config indicata. Il server deve gia' girare con i flag della config."""
import json, re, glob, argparse, subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--phase", required=True, choices=["stock", "static", "variant"])
parser.add_argument("--out", required=True)
args = parser.parse_args()
CAP_MIN = 10000

def parse_pred(d):
    prompt = d["messages"][0]["content"]
    correct = d["metadata"]["correct_answer"].strip()
    opts = dict(re.findall(r"^([A-D])\)\s*(.+)$", prompt, re.MULTILINE))
    msg = d["model_output"]["choices"][0]["message"]
    txt = next((q.get("text") or "" for q in msg["content"] if q.get("type") == "text"), "")
    m = re.search(r"ANSWER:\s*([A-D])", txt, re.IGNORECASE)
    letter = m.group(1).upper() if m else ""
    pm = msg.get("perf_metrics") or {}
    return {
        "prompt": prompt, "correct": correct, "opts": opts,
        "ok": opts.get(letter, "").strip() == correct,
        "tok": pm.get("output_tokens") or 0,
    }

subset = {}
if args.phase == "stock":
    reviews = {}
    for line in open("/root/gpqa-final-stock-8/20261205_210523/reviews/qwen4-35b-stock-8/gpqa_diamond_default.jsonl"):
        r = json.loads(line)
        v = r["sample_score"]["score"]["value"]
        reviews[r["index"]] = float(v.get("acc", v.get("accuracy", 0))) > 0.5
    p = sorted(glob.glob("/root/gpqa-final-stock-8/*/predictions/*/gpqa_diamond_default.jsonl"))[0]
    for line in open(p):
        d = json.loads(line)
        r = parse_pred(d)
        r["ok"] = reviews[d["index"]]
        if not r["ok"] and r["tok"] > CAP_MIN:
            subset[d["index"]] = r
elif args.phase == "static":
    p = sorted(glob.glob("/root/gpqa-final-static-25-39-full/*/predictions/*/gpqa_diamond_default.jsonl"))[0]
    for line in open(p):
        d = json.loads(line)
        r = parse_pred(d)
        if not r["ok"] and r["tok"] > CAP_MIN:
            subset[d["index"]] = r
else:  # variant
    vres = json.load(open("/root/gpqa_variants_results.json"))
    best = max(vres, key=lambda k: vres[k].get("recovered", 0))
    perq = vres[best]["perq"]
    p = sorted(glob.glob("/root/gpqa-final-static-25-39-full/*/predictions/*/gpqa_diamond_default.jsonl"))[0]
    for line in open(p):
        d = json.loads(line)
        if d["index"] in perq and not perq[d["index"]]["ok"]:
            r = parse_pred(d)
            if r["tok"] > CAP_MIN:
                subset[d["index"]] = r
    print("best variant per il subset:", best)

print("subset %s: %d domande (errate greedy + >10K tok): %s" % (args.phase, len(subset), sorted(subset)))

results = {"phase": args.phase, "subset": len(subset), "recovered": 0, "perq": {}}
for idx in sorted(subset):
    q = subset[idx]
    body = {
        "model": "q",
        "messages": [{"role": "user", "content": q["prompt"]}],
        "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 0.0, "repetition_penalty": 1.0,
        "max_tokens": 32768,
    }
    out = subprocess.run(["curl", "-s", "-m", "3600", "http://127.0.0.1:9080/v1/chat/completions",
                          "-H", "Content-Type: application/json", "-d", json.dumps(body)],
                         capture_output=True, text=True)
    try:
        d = json.loads(out.stdout)
    except Exception:
        print("  idx %d: ERRORE risposta" % idx, flush=True)
        continue
    msg = d["choices"][0]["message"]
    if isinstance(msg.get("content"), list):
        txt = next((q2.get("text") or "" for q2 in msg["content"] if q2.get("type") == "text"), "")
    else:
        txt = msg.get("content") or ""
    m = re.search(r"ANSWER:\s*([A-D])", txt, re.IGNORECASE)
    letter = m.group(1).upper() if m else ""
    chosen = q["opts"].get(letter, "").strip()
    good = chosen == q["correct"]
    if good:
        results["recovered"] += 1
    results["perq"][idx] = {"letter": letter, "recovered": good}
    print("  idx %3d attesa=%-28s data=%s(%s) %s" % (idx, q["correct"][:26], letter or "-", chosen[:10], "RECUPERATA" if good else "ancora errata"), flush=True)

json.dump(results, open(args.out, "w"), indent=2)
print("=> %s: recuperate %d/%d" % (args.phase, results["recovered"], results["subset"]), flush=True)
