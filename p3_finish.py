"""Build SCOREBOARD.md, cost_table.md, loss_curves.png from results/phase3/."""
import csv, json
from pathlib import Path
import p3_config as C

R = C.RESULTS_DIR

PHASE2 = [
    ("Small model (AraGPT2-base, 135M), base", "No training", "0%", "0%", "not recorded", "not recorded"),
    ("Small model + continued pretraining", "Full fine-tuning", "0%", "0%", "not recorded", "not recorded"),
    ("Small model + continued pretraining + SFT", "Full fine-tuning", "0%", "0%", "not recorded", "not recorded"),
]

ROWS = [
    ("zero_shot", "Larger model, zero-shot", "No training"),
    ("few_shot",  "Larger model, 3-shot prompt", "No training"),
    ("lora",      "Larger model + SFT", "LoRA (16-bit base)"),
    ("qlora",     "Larger model + SFT", "QLoRA (4-bit base)"),
    ("unsloth",   "Larger model + SFT", "QLoRA with Unsloth"),
    ("gguf",      "Best model, Q4_K_M GGUF on a laptop", "Local deployment"),
]

def load_results(key):
    p = R / f"{key}_results.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    hand = all(r["final"].strip() for r in rows)
    sc = [float(r["final"] if hand else r["auto_score"]) for r in rows]
    ref = [s for s, r in zip(sc, rows) if r["source"].strip().upper() == "N/A"]
    return {"acc": sum(sc)/len(sc), "ref": sum(ref)/max(1,len(ref)),
            "hand": hand, "n": len(rows)}

def cost_of(key):
    p = R / f"cost_{key}.json"
    return json.load(open(p)) if p.exists() else None

def pct(x): return f"{100*x:.0f}%"

def main():
    # ---- SCOREBOARD.md ----
    lines = ["# Scoreboard", "",
             "All Phase 3 models scored on the same 30 test questions (`tests/SEED-TEST-CSV.csv`), "
             "greedy decoding (temperature 0), max 50 new tokens.", "",
             "| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |",
             "|---|---|---|---|---|---|---|"]
    for m, meth, acc, ref, mem, t in PHASE2:
        lines.append(f"| 2 | {m} | {meth} | {acc} | {ref} | {mem} | {t} |")

    for key, label, meth in ROWS:
        r, c = load_results(key), cost_of(key)
        mem = f"{c['peak_gpu_memory_gb']:.2f} GB" if c else "—"
        t   = f"{c['training_time_s']/60:.1f} min" if c else "—"
        if key == "gguf":
            # local deployment: keep manual row if results exist, else note
            if r is None:
                lines.append(f"| 3 | {label} | {meth} | manual (see report) | manual | — | — |")
            else:
                tag = "" if r["hand"] else " (auto)"
                lines.append(f"| 3 | {label} | {meth} | {pct(r['acc'])}{tag} | {pct(r['ref'])}{tag} | — | — |")
            continue
        if r is None:
            lines.append(f"| 3 | {label} | {meth} | TODO | TODO | {mem} | {t} |")
        else:
            tag = "" if r["hand"] else " (auto)"
            lines.append(f"| 3 | {label} | {meth} | {pct(r['acc'])}{tag} | {pct(r['ref'])}{tag} | {mem} | {t} |")

    Path("SCOREBOARD.md").write_text("\n".join(lines), encoding="utf-8")

    # ---- cost_table.md ----
    ct = ["| Measure | LoRA (16-bit) | QLoRA (4-bit) |", "|---|---|---|"]
    cs = [cost_of("lora"), cost_of("qlora")]
    def row(name, f):
        ct.append(f"| {name} | " + " | ".join(f(c) if c else "—" for c in cs) + " |")
    row("Trainable parameters", lambda c: f"{c['trainable_params']:,} ({c['trainable_pct']:.2f}%)")
    row("Estimated peak memory (before training)",
        lambda c: f"{c['memory_estimate']['estimated_peak_gb']:.2f} GB")
    row("Measured peak memory", lambda c: f"{c['peak_gpu_memory_gb']:.2f} GB")
    row("Training time (35 steps)", lambda c: f"{c['training_time_s']:.0f} s")
    row("Adapter size on disk", lambda c: f"{c['adapter_size_mb']:.2f} MB")
    row("Best validation loss", lambda c: f"{c['best_val_loss']:.4f}" if c["best_val_loss"] is not None else "—")
    (R / "cost_table.md").write_text("\n".join(ct) + "\n", encoding="utf-8")

    print("\n".join(lines)); print(); print("\n".join(ct))

    # ---- loss_curves.png ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for k, col in (("lora", "tab:blue"), ("qlora", "tab:orange")):
            p = R / f"log_{k}.json"
            if not p.exists():
                continue
            log = json.load(open(p))
            tr = [(h["step"], h["loss"]) for h in log if "loss" in h]
            ev = [(h["step"], h["eval_loss"]) for h in log if "eval_loss" in h]
            if tr: ax[0].plot(*zip(*tr), label=k, color=col)
            if ev: ax[1].plot(*zip(*ev), marker="o", label=k, color=col)
        for a_, t in zip(ax, ("Training loss", "Validation loss")):
            a_.set_title(t); a_.set_xlabel("step"); a_.set_ylabel("loss"); a_.grid(alpha=.3)
            if a_.get_legend_handles_labels()[0]: a_.legend()
        plt.tight_layout()
        plt.savefig(R / "loss_curves.png", dpi=200)
        print("saved", R / "loss_curves.png")
    except Exception as e:
        print("plot skipped:", e)

if __name__ == "__main__":
    main()
