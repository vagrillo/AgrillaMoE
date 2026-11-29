#!/usr/bin/env python3
"""Generate a tiny Qwen3-MoE GGUF for the AgrillaMoE end-to-end tests.

Random but reproducible weights, real tokenizer copied from an existing GGUF
(any model with the same tokenizer, e.g. a small Qwen3). Six MoE layers with a
router that is deliberately *decided* on some layers (large gate weights: the
softmax concentrates, low perplexity) and *flat* on others (gate weights near
zero: near-uniform router, high perplexity), so both sides of the liquid
ladder and of the layer looping are exercised.

usage: make_tiny_moe.py OUT.gguf --vocab-from TOKENIZER_SOURCE.gguf [--llama-dir DIR]
       (--llama-dir: fork checkout providing gguf-py; default ../repo or $AGRILLA_LLAMA_DIR)
"""

import argparse
import os
import sys

import numpy as np


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--vocab-from", required=True, help="GGUF whose tokenizer is copied")
    ap.add_argument("--llama-dir", default=os.environ.get("AGRILLA_LLAMA_DIR") or os.path.normpath(os.path.join(here, "..", "..", "repo")))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gguf_py = os.path.join(args.llama_dir, "gguf-py")
    if not os.path.isdir(gguf_py):
        print(f"gguf-py not found under {args.llama_dir}", file=sys.stderr)
        return 2
    sys.path.insert(0, gguf_py)

    try:  # noqa: E402  (after the sys.path tweak; the enum was renamed in newer gguf-py)
        from gguf import LLMFileType as FileType
    except ImportError:
        from gguf import LlamaFileType as FileType
    from gguf import (  # noqa: E402
        GGUF_VERSION, ExpertGatingFuncType, GGUFReader, GGUFValueType, GGUFWriter,
    )

    arch = "qwen3moe"

    n_embd, n_head, n_head_kv = 32, 4, 2
    n_layer, n_expert, n_expert_used, n_ff = 6, 16, 4, 64
    head_dim = n_embd // n_head
    n_kv = head_dim * n_head_kv

    # per layer: scale of the router weights -> "d" decided routing, "f" flat routing
    # "d" must leave a clear gap between the 4th and the 5th expert: with random
    # weights the logit spread is sigma * sqrt(n_embd), and tail_rel only drops
    # below 0.8 for ~95% of the tokens from sigma = 4 on (checked numerically)
    router = {"d": 5.0, "f": 0.01}
    router_kind = ["d", "f", "d", "f", "f", "d"]

    rng = np.random.default_rng(args.seed)

    # gguf-py takes numpy arrays: the LAST axis is ne[0] (the innermost GGUF
    # dimension), so the helpers below take the logical shape [ne0, ne1, ...] and
    # generate the array with reversed axes
    def rnd(*shape, sigma):
        return (rng.standard_normal(size=tuple(reversed(shape))) * sigma).astype(np.float32)

    def ones(*shape):
        return np.ones(tuple(reversed(shape)), dtype=np.float32)

    reader = GGUFReader(args.vocab_from)
    tokens = reader.fields["tokenizer.ggml.tokens"].contents()
    n_vocab = len(tokens)
    print(f"tokenizer: {n_vocab} tokens from {args.vocab_from}")

    try:  # noqa: E402  (after the sys.path tweak; the enum was renamed in newer gguf-py)
        from gguf import LLMFileType as FileType
    except ImportError:
        from gguf import LlamaFileType as FileType
    from gguf import (  # noqa: E402
        GGUF_VERSION, ExpertGatingFuncType, GGUFReader, GGUFValueType, GGUFWriter,
    )

    w = GGUFWriter(args.out, arch)
    w.add_quantization_version(GGUF_VERSION)
    
    w.add_file_type(FileType.ALL_F32)
    w.add_vocab_size(n_vocab)
    w.add_context_length(256)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_expert_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_expert_count(n_expert)
    w.add_expert_used_count(n_expert_used)
    w.add_expert_gating_func(ExpertGatingFuncType.SOFTMAX)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_freq_base(1000000.0)

    # tokenizer: every tokenizer.* key of the source, verbatim
    scalar_writers = {
        GGUFValueType.UINT8: w.add_uint8, GGUFValueType.INT8: w.add_int8,
        GGUFValueType.UINT16: w.add_uint16, GGUFValueType.INT16: w.add_int16,
        GGUFValueType.UINT32: w.add_uint32, GGUFValueType.INT32: w.add_int32,
        GGUFValueType.FLOAT32: w.add_float32, GGUFValueType.UINT64: w.add_uint64,
        GGUFValueType.INT64: w.add_int64, GGUFValueType.FLOAT64: w.add_float64,
        GGUFValueType.BOOL: w.add_bool,
    }
    n_tok_keys = 0
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        types = field.types
        val = field.contents()
        if types == [GGUFValueType.STRING]:
            w.add_string(key, val)
        elif types and types[0] == GGUFValueType.ARRAY:
            w.add_key_value(key, list(val), GGUFValueType.ARRAY, sub_type=types[1])
        elif types and types[0] in scalar_writers:
            scalar_writers[types[0]](key, val.item() if hasattr(val, "item") else val)
        else:
            print(f"tokenizer key {key} skipped (unsupported type {types})", file=sys.stderr)
            continue
        n_tok_keys += 1
    print(f"tokenizer keys copied: {n_tok_keys}")

    w.add_tensor("token_embd.weight", rnd(n_embd, n_vocab, sigma=1.0))
    w.add_tensor("output_norm.weight", ones(n_embd))
    w.add_tensor("output.weight", rnd(n_embd, n_vocab, sigma=0.05))
    for il, kind in enumerate(router_kind):
        b = f"blk.{il}."
        w.add_tensor(b + "attn_norm.weight", ones(n_embd))
        w.add_tensor(b + "attn_q.weight", rnd(n_embd, n_embd, sigma=0.05))
        w.add_tensor(b + "attn_k.weight", rnd(n_embd, n_kv, sigma=0.05))
        w.add_tensor(b + "attn_v.weight", rnd(n_embd, n_kv, sigma=0.05))
        w.add_tensor(b + "attn_output.weight", rnd(n_embd, n_embd, sigma=0.05))
        w.add_tensor(b + "attn_q_norm.weight", ones(head_dim))
        w.add_tensor(b + "attn_k_norm.weight", ones(head_dim))
        w.add_tensor(b + "ffn_norm.weight", ones(n_embd))
        w.add_tensor(b + "ffn_gate_inp.weight", rnd(n_embd, n_expert, sigma=router[kind]))
        w.add_tensor(b + "ffn_gate_exps.weight", rnd(n_embd, n_ff, n_expert, sigma=0.08))
        w.add_tensor(b + "ffn_up_exps.weight", rnd(n_embd, n_ff, n_expert, sigma=0.08))
        w.add_tensor(b + "ffn_down_exps.weight", rnd(n_ff, n_embd, n_expert, sigma=0.08))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    print(f"written {args.out}: {n_layer} layers, top-{n_expert_used} of {n_expert} experts, "
          f"router per layer: {' '.join(router_kind)} (d = decided, f = flat)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
