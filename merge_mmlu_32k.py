#!/usr/bin/env python3
"""Merge MMLU 32K re-run results with original results."""
import json
import sys

def load_jsonl(path):
    results = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            results[r["question_id"]] = r
    return results

def save_jsonl(data, path):
    with open(path, "w") as f:
        for qid in sorted(data.keys()):
            f.write(json.dumps(data[qid]) + "\n")

def merge(original_path, rerun_path, output_path):
    original = load_jsonl(original_path)
    rerun = load_jsonl(rerun_path)
    
    print(f"Original: {len(original)} questions")
    print(f"Rerun: {len(rerun)} questions")
    
    # Count truncated in original
    truncated_orig = sum(1 for r in original.values() if r.get("truncated", False))
    print(f"Truncated in original: {truncated_orig}")
    
    # Merge: replace truncated questions with rerun results
    merged = original.copy()
    replaced = 0
    for qid, r in rerun.items():
        if qid in merged and merged[qid].get("truncated", False):
            merged[qid] = r
            replaced += 1
        elif qid not in merged:
            print(f"WARNING: qid {qid} not in original")
            merged[qid] = r
    
    print(f"Replaced {replaced} truncated questions")
    
    # Stats
    correct = sum(1 for r in merged.values() if r.get("result") == "correct")
    truncated = sum(1 for r in merged.values() if r.get("truncated", False))
    total = len(merged)
    print(f"Merged: {total} questions, {correct} correct ({correct/total*100:.2f}%), {truncated} truncated")
    
    save_jsonl(merged, output_path)
    print(f"Saved to {output_path}")
    
    return merged

if __name__ == "__main__":
    # Merge liquid
    print("=== Merging liquid ===")
    liquid_merged = merge(
        "/mnt/c/AI/src/llamacpp/AgrillaMoE/liquidbenchmarkmmupro/results/liq5-35.jsonl",
        "/mnt/c/AI/src/llamacpp/AgrillaMoE/liquidbenchmarkmmupro/results/liq5-35-32k.jsonl",
        "/mnt/c/AI/src/llamacpp/AgrillaMoE/liquidbenchmarkmmupro/results/liq5-35-merged.jsonl"
    )
    
    # Merge stock
    print("\n=== Merging stock ===")
    stock_merged = merge(
        "/mnt/c/AI/src/llamacpp/AgrillaMoE/liquidbenchmarkmmupro/results/stock-q4.jsonl",
        "/mnt/c/AI/src/llamacpp/AgrillaMoE/liquidbenchmarkmmupro/results/stock-q4-32k.jsonl",
        "/mnt/c/AI/src/llamacpp/AgrillaMoE/liquidbenchmarkmmupro/results/stock-q4-merged.jsonl"
    )
    
    # Paired analysis
    print("\n=== Paired analysis (merged) ===")
    liquid_dict = {r["question_id"]: r for r in liquid_merged.values()}
    stock_dict = {r["question_id"]: r for r in stock_merged.values()}
    
    common_ids = set(liquid_dict.keys()) & set(stock_dict.keys())
    print(f"Common questions: {len(common_ids)}")
    
    ties = 0
    liquid_only = 0
    stock_only = 0
    liquid_tokens = []
    stock_tokens = []
    
    for qid in common_ids:
        l = liquid_dict[qid]
        s = stock_dict[qid]
        l_correct = l.get("result") == "correct"
        s_correct = s.get("result") == "correct"
        
        if l_correct and s_correct:
            ties += 1
            liquid_tokens.append(l.get("tokens", 0))
            stock_tokens.append(s.get("tokens", 0))
        elif l_correct and not s_correct:
            liquid_only += 1
        elif not l_correct and s_correct:
            stock_only += 1
    
    print(f"Ties (both correct): {ties}")
    print(f"Liquid only correct: {liquid_only}")
    print(f"Stock only correct: {stock_only}")
    print(f"Net difference: {liquid_only - stock_only}")
    
    if ties > 0 and liquid_tokens and stock_tokens:
        import statistics
        liquid_mean = statistics.mean(liquid_tokens)
        stock_mean = statistics.mean(stock_tokens)
        pct_diff = (liquid_mean - stock_mean) / stock_mean * 100
        cheaper = sum(1 for l, s in zip(liquid_tokens, stock_tokens) if l < s)
        print(f"Ties - Liquid mean tokens: {liquid_mean:.1f}")
        print(f"Ties - Stock mean tokens: {stock_mean:.1f}")
        print(f"Ties - Token difference: {pct_diff:.1f}%")
        print(f"Ties - Liquid cheaper: {cheaper}/{ties} ({cheaper/ties*100:.1f}%)")