"""Memory estimate to write down BEFORE training (Chapter 2 memory math), for LoRA vs QLoRA.

  python estimate_memory.py                 # Qwen3-1.7B defaults, batch 2 x 512
  python estimate_memory.py --model smollm2
It is an estimate: CUDA context (~0.3-0.5 GB), allocator fragmentation and kernel workspaces are extra.
"""
import argparse, json

ARCH = {  # from each model's config.json
    "qwen3":   dict(h=2048, inter=6144, L=28, heads=16, kv=8, hd=128, vocab=151936, tied=True),
    "smollm2": dict(h=2048, inter=8192, L=24, heads=32, kv=32, hd=64, vocab=49152, tied=True),
}
GB = 2**30


def estimate(m, r=16, batch=2, seq=512, grad_ckpt=True):
    qo, kvo = m["heads"] * m["hd"], m["kv"] * m["hd"]
    shapes = {"q": (m["h"], qo), "k": (m["h"], kvo), "v": (m["h"], kvo), "o": (qo, m["h"]),
              "gate": (m["h"], m["inter"]), "up": (m["h"], m["inter"]), "down": (m["inter"], m["h"])}
    lin = sum(i * o for i, o in shapes.values()) * m["L"]               # all linear weights in the blocks
    emb = m["vocab"] * m["h"] * (1 if m["tied"] else 2)
    total = lin + emb
    lora = sum(r * (i + o) for i, o in shapes.values()) * m["L"]        # trainable params
    out = {"total_params": total, "linear_params": lin, "embedding_params": emb, "lora_params": lora}

    adapter_states = lora * (4 + 4 + 4 + 4)                              # fp32 weights + grads + Adam m, v
    # logits: fp16 logits + fp32 upcast for the loss + grad  ->  ~ batch*seq*vocab*(2+4+4)
    logits = batch * seq * m["vocab"] * (2 + 4 + 4)
    # activations: with checkpointing keep 1 hidden state per layer + one layer recomputed (~34*b*s*h bytes/layer)
    act = (m["L"] * batch * seq * m["h"] * 2 + 34 * batch * seq * m["h"]) if grad_ckpt else \
          m["L"] * 34 * batch * seq * m["h"]
    base16 = (lin + emb) * 2
    base4 = lin * 0.5625 + emb * 2        # NF4 ~4.5 bit/param incl. quant constants; embeddings stay fp16
    for name, base in (("lora_fp16", base16), ("qlora_4bit", base4)):
        parts = {"base_weights": base, "adapter_w_grad_adam": adapter_states, "logits_and_loss": logits,
                 "activations": act}
        out[name] = {k: v / GB for k, v in parts.items()}
        out[name]["total_gb"] = sum(parts.values()) / GB
    out["qlora_saving_gb"] = out["lora_fp16"]["total_gb"] - out["qlora_4bit"]["total_gb"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3", choices=list(ARCH))
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=512); ap.add_argument("--out", default="results/phase3/memory_estimate.json")
    a = ap.parse_args()
    e = estimate(ARCH[a.model], a.r, a.batch, a.seq)
    print(f"params: total {e['total_params']/1e9:.2f}B | block linear {e['linear_params']/1e9:.2f}B | "
          f"embeddings {e['embedding_params']/1e9:.2f}B | LoRA trainable {e['lora_params']/1e6:.2f}M")
    for k in ("lora_fp16", "qlora_4bit"):
        print(f"\n{k}:"); [print(f"  {n:22s}{v:6.2f} GB") for n, v in e[k].items()]
    print(f"\nExpected QLoRA saving: {e['qlora_saving_gb']:.2f} GB  (+~0.5 GB CUDA context not included)")
    import os; os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(e, open(a.out, "w"), indent=2)
