#!/usr/bin/env python3
"""AIME 2026 benchmark runner for AgrillaMoE (same protocol as bench-mmlupro.py).

Greedy decoding (temp 0), zero-shot, native thinking, 32768-token cap,
4 concurrent sessions against the OpenAI-compatible endpoint.
Checkpoint/resume per problem (JSONL); integer answer extraction (boxed ->
"answer is N" -> last standalone integer in [0, 999]).
"""
import argparse, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import urllib.request


def extract_answer(text: str) -> str:
    if not text:
        return ""
    # con il reasoning budget forzato il content contiene </think>: pesca la
    # risposta solo dalla parte finale (evita i \\boxed intermedi del thinking)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m[-1].strip()
    m = re.findall(r"[Aa]nswer[^0-9-]{0,12}(-?\d+)", text)
    if m:
        return m[-1]
    m = re.findall(r"\b(\d{1,3})\b", text)
    return m[-1] if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=9080)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=0, help="solo smoke test: primi N problemi")
    ap.add_argument("--dataset", default="/root/aime2026/train.parquet",
                    help="parquet con colonne problem_idx/problem/answer")
    ap.add_argument("--stride", type=int, default=1,
                    help="prende 1 problema ogni N (campiona sparsi su tutto il set)")
    args = ap.parse_args()

    out = Path(f"/root/bench/{args.tag}.jsonl")
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        with out.open() as f:
            for line in f:
                try:
                    done.add(json.loads(line)["problem_idx"])
                except Exception:
                    pass

    df = pd.read_parquet("/root/aime2026/train.parquet")
    problems = [(int(r.problem_idx), str(r.problem), int(r.answer))
                for r in df.itertuples()]
    if args.stride > 1:
        problems = problems[::args.stride]
    if args.limit:
        problems = problems[:args.limit]
    todo = [p for p in problems if p[0] not in done]
    print(f"[{args.tag}] {len(done)} gia' fatti, {len(todo)} da fare su {len(problems)}", flush=True)

    base = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def ask(idx, problem, gold):
        body = json.dumps({
            "model": "qwen36-35b",
            "messages": [{"role": "user", "content":
                problem + "\n\nSolve the problem. Put the final integer answer in \\boxed{}."}],
            "temperature": 0,
            "max_tokens": args.max_tokens,
        }).encode()
        t0 = time.time()
        tokens = 0
        content = ""
        try:
            req = urllib.request.Request(base, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=7200) as resp:
                data = json.load(resp)
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            tokens = data.get("usage", {}).get("completion_tokens", 0)
        except Exception as e:
            print(f"  [{idx}] ERRORE: {e}", flush=True)
        pred = extract_answer(content)
        correct = ""
        try:
            correct = "correct" if int(pred) == gold else "incorrect"
        except (ValueError, TypeError):
            correct = "no-answer"
        rec = {"problem_idx": idx, "pred": pred, "gold": gold, "result": correct,
               "tokens": tokens, "latency_s": round(time.time() - t0, 2),
               "truncated": tokens >= args.max_tokens}
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  [{idx}] {correct} pred={pred} gold={gold} tok={tokens} "
              f"{rec['latency_s']}s", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(ask, *p) for p in todo]
        for f in as_completed(futs):
            f.result()

    # summary
    rows = []
    with out.open() as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    rows = {r["problem_idx"]: r for r in rows}.values()
    n = len(rows)
    correct = sum(1 for r in rows if r["result"] == "correct")
    toks = sorted(r["tokens"] for r in rows)
    summary = {
        "tag": args.tag, "n": n, "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0,
        "tokens_mean": round(sum(toks) / n) if n else 0,
        "tokens_median": toks[n // 2] if n else 0,
        "latency_mean_s": round(sum(r["latency_s"] for r in rows) / n, 2) if n else 0,
        "truncated": sum(1 for r in rows if r["truncated"]),
        "errors": sum(1 for r in rows if r["result"] == "no-answer"),
    }
    with open(f"/root/bench/{args.tag}.summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()