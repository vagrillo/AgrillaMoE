#!/usr/bin/env python3
"""MMLU-Pro benchmark runner for AgrillaMoE (replicates the Zenodo paper protocol).

Greedy decoding (temp 0), zero-shot, native thinking, 8000-token cap,
4 concurrent sessions against the OpenAI-compatible endpoint.
Checkpoint/resume per question (JSONL); robust letter extraction.
"""
import argparse, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import urllib.request

def extract_letter(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"[Aa]nswer[^A-Za-z0-9]{0,6}\(?([A-J])\)?", text)
    if m:
        return m[-1]
    m = re.findall(r"\(([A-J])\)", text)
    if m:
        return m[-1]
    m = re.findall(r"\b([A-J])\b", text)
    return m[-1] if m else ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--limit", type=int, default=0, help="solo smoke test: prime N domande")
    ap.add_argument("--results-json", default="results/paper-reference-final_results_712.json",
                    help="JSON dei risultati di riferimento (Zenodo 22255483): da qui vengono gli id delle 714 domande")
    ap.add_argument("--parquet", default="results/mmlupro-test.parquet",
                    help="MMLU-Pro test split (TIGER-Lab/MMLU-Pro)")
    ap.add_argument("--outdir", default="results", help="cartella di output (jsonl + summary)")
    args = ap.parse_args()

    out = Path(args.outdir) / f"{args.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["question_id"])
                except Exception:
                    pass

    res = json.load(open(args.results_json))
    ids = sorted({r["question_id"] for r in res})
    df = pd.read_parquet(args.parquet)
    LET = "ABCDEFGHIJ"

    todo = [i for i in ids if i not in done]
    if args.limit:
        todo = todo[: args.limit]

    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def ask(qid):
        row = df.iloc[qid]
        cat = str(row["category"]).strip()
        opts = list(row["options"])
        ostr = "\n".join(f"{LET[k]}. {o}" for k, o in enumerate(opts))
        prompt = ("A question followed by several answer options. Evaluate the reasoning behind "
                  "each option and finally give your answer.\n\n"
                  f"The following are multiple choice questions (with answers) about {cat}.\n\n"
                  f"{row['question']}\nOptions:\n{ostr}")
        gold = LET[int(row["answer_index"])]
        t0 = time.time()
        body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                           "temperature": 0, "max_tokens": args.max_tokens}).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.loads(r.read())
            msg = d["choices"][0]["message"]
            content = msg.get("content") or ""
            rec = {"question_id": qid, "subject": cat,
                   "pred": extract_letter(content), "gold": gold,
                   "result": "correct" if extract_letter(content) == gold else "incorrect",
                   "truncated": d["choices"][0].get("finish_reason") == "length",
                   "latency_s": round(time.time() - t0, 2),
                   "tokens": d["usage"]["completion_tokens"]}
        except Exception as e:
            rec = {"question_id": qid, "subject": cat, "pred": "", "gold": gold,
                   "result": "error", "truncated": False,
                   "latency_s": round(time.time() - t0, 2), "tokens": 0, "err": str(e)[:200]}
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    t0 = time.time()
    n_ok = n_tok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(ask, qid): qid for qid in todo}
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r["result"] == "correct":
                n_ok += 1
            n_tok += r["tokens"]
            if k % 25 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{k}/{len(todo)}] acc(so far)={n_ok/k:.3f} tok/q={n_tok/k:.0f} "
                      f"rate={k/el*3600:.0f} q/h elapsed={el/3600:.2f}h", flush=True)

    # riepilogo
    recs = [json.loads(l) for l in out.open()]
    valid = [r for r in recs if r["result"] != "error"]
    n = len(valid)
    ok = sum(1 for r in valid if r["result"] == "correct")
    tok = sorted(r["tokens"] for r in valid)
    lat = sorted(r["latency_s"] for r in valid)
    trunc = sum(1 for r in valid if r["truncated"])
    med = lambda a: a[len(a)//2] if a else 0
    summary = {"tag": args.tag, "n": n, "correct": ok, "accuracy": round(ok/n, 4) if n else 0,
               "tokens_mean": round(sum(tok)/n) if n else 0, "tokens_median": med(tok),
               "latency_mean_s": round(sum(lat)/n, 1) if n else 0, "latency_median_s": med(lat),
               "truncated": trunc, "errors": len(recs) - n}
    json.dump(summary, open(Path(args.outdir) / f"{args.tag}.summary.json", "w"), indent=1)
    print("SUMMARY:", json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
