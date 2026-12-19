"""Rough Chapter-2 memory math for the report's estimate-before-training column."""
ARCH = {
    "Qwen/Qwen3-1.7B": dict(h=2048, inter=6144, L=28, heads=16, kv=8, hd=128, vocab=151936),
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": dict(h=2048, inter=8192, L=24, heads=32, kv=32, hd=64, vocab=49152),
}
GB = 2**30

def estimate_for_run(mode, model="Qwen/Qwen3-1.7B", r=16, batch=2, seq=512):
    m = ARCH.get(model)
    if not m:
        return {"note": f"no arch table for {model}"}
    shapes = {
        "q": (m["h"], m["heads"]*m["hd"]), "k": (m["h"], m["kv"]*m["hd"]),
        "v": (m["h"], m["kv"]*m["hd"]), "o": (m["heads"]*m["hd"], m["h"]),
        "gate": (m["h"], m["inter"]), "up": (m["h"], m["inter"]),
        "down": (m["inter"], m["h"]),
    }
    lin = sum(i*o for i, o in shapes.values()) * m["L"]
    emb = m["vocab"] * m["h"]
    lora_params = sum(r*(i+o) for i, o in shapes.values()) * m["L"]
    adapter_state = lora_params * 16
    logits = batch * seq * m["vocab"] * (2 + 4 + 4)
    act = m["L"] * batch * seq * m["h"] * 2 + 34 * batch * seq * m["h"]
    base16 = (lin + emb) * 2
    base4  = lin * 0.5625 + emb * 2
    base   = base4 if mode == "qlora" else base16
    total  = (base + adapter_state + logits + act) / GB
    return {
        "base_weights_gb": round(base / GB, 2),
        "adapter_state_gb": round(adapter_state / GB, 3),
        "logits_gb": round(logits / GB, 2),
        "activations_gb": round(act / GB, 2),
        "estimated_peak_gb": round(total, 2),
        "note": "Add ~0.5 GB CUDA context; compare with measured peak_gpu_memory_gb.",
    }
