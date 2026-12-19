"""Build SCOREBOARD.md, the cost table and loss-curve figure from results/phase3/*.

  python make_scoreboard.py
Uses hand-graded `final` scores when a results CSV has them (and reports grader agreement);
otherwise falls back to the auto score and MARKS the row as auto-graded.
"""
import csv, json
from pathlib import Path

R = Path("results/phase3")
PHASE2 = [  # copied exactly as reported in Phase 2 (do not re-score)
    ("Small model (AraGPT2-base, 135M), base", "No training", "0%", "0%", "not recorded", "not recorded"),
    ("Small model + continued pretraining", "Full fine-tuning", "0%", "0%", "not recorded", "not recorded"),
    ("Small model + continued pretraining + SFT", "Full fine-tuning", "0%", "0%", "not recorded", "not recorded"),
]
PHASE2_NOTE = """Phase 2 rows as originally reported: held-out perplexity 3937.11 (base) -> 55.56 (after CPT);
SFT validation loss 0.152; average latency 0.5 s per answer. Accuracy and refusal accuracy were 0% for all three.
Peak memory and training time were not recorded in Phase 2."""
ROWS = [  # (key, model label, method)
    ("zero_shot", "Larger model, zero-shot", "No training"),
    ("few_shot", "Larger model, 3-shot prompt", "No training"),
    ("lora", "Larger model + SFT", "LoRA (16-bit base)"),
    ("qlora", "Larger model + SFT", "QLoRA (4-bit base)"),
    ("unsloth", "Larger model + SFT", "QLoRA with Unsloth"),
    ("gguf", "Best model, Q4_K_M GGUF on a laptop", "Local deployment"),
]


def load_results(key):
    p = R / f"{key}_results.csv"
    if not p.exists():
        return None
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    hand = all(r["final"].strip() for r in rows)
    sc = [float(r["final"] if hand else r["auto_score"]) for r in rows]
    ref = [s for s, r in zip(sc, rows) if r["source"].strip().upper() == "N/A"]
    agree = None
    if all(r["grader1"].strip() and r["grader2"].strip() for r in rows):
        agree = sum(r["grader1"].strip() == r["grader2"].strip() for r in rows)
    return {"acc": sum(sc) / len(sc), "ref": sum(ref) / max(1, len(ref)), "hand": hand, "agree": agree, "n": len(rows)}


def fmt_pct(x): return f"{100*x:.0f}%"


def cost_of(key):
    p = R / f"cost_{key}.json"
    return json.load(open(p)) if p.exists() else None


def main():
    lines = ["# Scoreboard", "",
             "All models scored on the same 30 test questions (`tests/SEED-TEST-CSV.csv`), greedy decoding "
             "(temperature 0), same maximum answer length. Accuracy is the mean score over all 30 questions "
             "(1 / 0.5 / 0); refusal accuracy is over the 3 should-refuse questions.", "",
             "| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |",
             "|---|---|---|---|---|---|---|"]
    for m, meth, acc, ref, mem, t in PHASE2:
        lines.append(f"| 2 | {m} | {meth} | {acc} | {ref} | {mem} | {t} |")
    notes = []
    for key, label, meth in ROWS:
        r, c = load_results(key), cost_of(key)
        mem = f"{c['peak_mem_allocated_gb']:.2f} GB" if c and c.get("peak_mem_allocated_gb") else "—"
        t = f"{c['train_time_s']/60:.1f} min" if c else "—"
        if r is None:
            lines.append(f"| 3 | {label} | {meth} | TODO | TODO | {mem} | {t} |"); continue
        tag = "" if r["hand"] else " (auto)"
        lines.append(f"| 3 | {label} | {meth} | {fmt_pct(r['acc'])}{tag} | {fmt_pct(r['ref'])}{tag} | {mem} | {t} |")
        if r["agree"] is not None:
            notes.append(f"- `{key}`: graders agreed on {r['agree']}/{r['n']} questions.")
        if not r["hand"]:
            notes.append(f"- `{key}`: AUTO-GRADED. Fill grader1, grader2, final in results/phase3/{key}_results.csv.")
    lines += ["", "(auto) = heuristic score, not yet hand-graded.", ""] + notes + ["", "## Phase 2 rows (verbatim)", "", PHASE2_NOTE, ""]
    Path("SCOREBOARD.md").write_text("\n".join(lines), encoding="utf-8")

    # cost table
    ct = ["| Measure | LoRA (16-bit) | QLoRA (4-bit) | QLoRA + Unsloth |", "|---|---|---|---|"]
    cs = [cost_of(k) for k in ("lora", "qlora", "unsloth")]
    est = json.load(open(R / "memory_estimate.json")) if (R / "memory_estimate.json").exists() else None
    def row(name, f): ct.append(f"| {name} | " + " | ".join(f(c) if c else "—" for c in cs) + " |")
    row("Trainable parameters", lambda c: f"{c['trainable_params']:,} ({c['trainable_pct']:.2f}%)")
    ct.append("| Estimated peak memory (before training) | " + " | ".join(
        [f"{est['lora_fp16']['total_gb']:.2f} GB", f"{est['qlora_4bit']['total_gb']:.2f} GB", f"{est['qlora_4bit']['total_gb']:.2f} GB"]
        if est else ["—"] * 3) + " |")
    row("Measured peak memory (max_memory_allocated)", lambda c: f"{c['peak_mem_allocated_gb']:.2f} GB")
    row("Training time (same steps)", lambda c: f"{c['train_time_s']:.0f} s ({c['global_steps']} steps)")
    row("Adapter size on disk", lambda c: f"{c['adapter_size_mb']:.0f} MB")
    row("Best validation loss", lambda c: f"{c['best_val_loss']:.4f}" if c["best_val_loss"] is not None else "—")
    (R / "cost_table.md").write_text("\n".join(ct) + "\n", encoding="utf-8")
    print("\n".join(lines)); print(); print("\n".join(ct))

    # loss curves
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        for k, col in (("lora", "tab:blue"), ("qlora", "tab:orange"), ("unsloth", "tab:green")):
            p = R / f"log_{k}.json"
            if not p.exists(): continue
            log = json.load(open(p))
            tr = [(h["step"], h["loss"]) for h in log if "loss" in h]
            ev = [(h["step"], h["eval_loss"]) for h in log if "eval_loss" in h]
            if tr: ax[0].plot(*zip(*tr), label=k, color=col)
            if ev: ax[1].plot(*zip(*ev), marker="o", label=k, color=col)
        for a_, t in zip(ax, ("Training loss", "Validation loss")):
            a_.set_title(t); a_.set_xlabel("step"); a_.set_ylabel("loss"); a_.grid(alpha=.3); a_.legend() if a_.get_legend_handles_labels()[0] else None
        plt.tight_layout(); plt.savefig(R / "loss_curves.png", dpi=200); print("saved", R / "loss_curves.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
