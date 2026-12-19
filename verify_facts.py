"""Check every unique Phase 2 SFT fact against the study-plan table (data/course_table.json).
  python verify_facts.py   -> results/phase3/sft_fact_check.csv
Only prerequisite facts are checked. 'plan says' is what the extracted plan text lists."""
import csv, json, re
from src.data import norm, read_sft

cs = json.load(open("data/course_table.json", encoding="utf-8"))
by = {norm(c["name"]).replace(" ", ""): c for c in cs}
rows = {}
for q, a in read_sft("data/sft_pairs.json"):
    m = re.search(r"(?:لمساق|for)\s+(.+?)\s*\(([^()]*)\)\s*[؟?]?$", q)           # "<arabic> (<english>)"
    if not m: continue
    name = m.group(1).replace("(1)", "(1)").strip()
    ans = re.sub(r"^(المتطلب السابق هو|The prerequisite is):\s*", "", a).rstrip(". ")
    rows[(norm(name).replace(" ", ""), "ar" if re.search("[\u0600-\u06FF]", q.split("(")[0]) else "en")] = (name, m.group(2), ans)
out, bad = [], 0
for (k, _), (name, en, ans) in sorted(rows.items()):
    c = by.get(k) or next((v for kk, v in by.items() if k and (k in kk or kk in k)), None)
    if not c: out.append([name, en, ans, "NOT FOUND IN PLAN", "?"]); continue
    plan = "; ".join(f"{p['name']} ({p['short']}) [{p['rel']}]" for p in c["prereqs"]) or "none"
    said_none = "لا يوجد" in ans or "None" in ans
    ok = (not c["prereqs"]) if said_none else any(norm(p["name"]) in norm(ans) or p["short"].replace(" ", "") in ans.replace(" ", "") and norm(p["name"]).split()[0] in norm(ans) for p in c["prereqs"])
    bad += not ok
    out.append([name, en, ans, plan, "OK" if ok else "WRONG"])
seen = set(); res = []
for r in out:
    if r[0] not in seen: seen.add(r[0]); res.append(r)
with open("results/phase3/sft_fact_check.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["course", "english", "sft_answer", "plan_says", "verdict"]); w.writerows(res)
for r in res: print(f"{r[4]:6} {r[0][:34]:34} sft: {r[2][:42]:42} plan: {r[3][:60]}")
print(sum(r[4] == "OK" for r in res), "OK /", sum(r[4] == "WRONG" for r in res), "WRONG of", len(res), "courses")
