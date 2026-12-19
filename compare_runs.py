"""Error analysis helpers.

  python compare_runs.py disagree lora qlora        # questions where two models' answers/scores differ
  python compare_runs.py disagree merged16 gguf     # 16-bit vs laptop model
  python compare_runs.py errors lora                # error-analysis sheet for the best model (fill `cause`)
Causes (Chapter 2 Part C): format | missing_knowledge | refusal_error | forgetting | memorization
"""
import csv, sys
from pathlib import Path

R = Path("results/phase3")
rd = lambda k: list(csv.DictReader(open(R / f"{k}_results.csv", encoding="utf-8-sig")))
score = lambda r: float(r["final"] if r["final"].strip() else r["auto_score"])
refusal = lambda r: r["source"].strip().upper() == "N/A"


def disagree(a, b):
    A, B = rd(a), rd(b)
    out = R / f"disagree_{a}_vs_{b}.csv"
    n = 0
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "question", "expected", f"{a}_answer", f"{a}_score", f"{b}_answer", f"{b}_score", "why it differs"])
        for x, y in zip(A, B):
            if x["model_answer"].strip() != y["model_answer"].strip() or score(x) != score(y):
                n += 1; w.writerow([x["id"], x["question"], x["expected_answer"], x["model_answer"], score(x), y["model_answer"], score(y), ""])
    print(f"{n}/{len(A)} questions differ ({a} vs {b}) -> {out}   (identical answers = not listed)")


def errors(k):
    rows = [r for r in rd(k) if score(r) < 1]
    out = R / f"errors_{k}.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "question", "expected", "model_answer", "score", "suggested_cause", "cause", "evidence"])
        for r in rows:
            sug = ("refusal_error" if refusal(r) else "format" if len(r["model_answer"].strip()) < 2 else "missing_knowledge")
            w.writerow([r["id"], r["question"], r["expected_answer"], r["model_answer"], score(r), sug, "", ""])
    print(f"{len(rows)} wrong/partial answers -> {out}. Check each `suggested_cause` by hand and fill `cause`.")


if __name__ == "__main__":
    {"disagree": lambda: disagree(sys.argv[2], sys.argv[3]), "errors": lambda: errors(sys.argv[2])}[sys.argv[1]]()
