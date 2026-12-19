"""Parse the flattened JUST study-plan text (data/cpt/train.txt + val.txt, in that order) into a course table.

Layout of the extracted text: every row is   code / short code / name / [relation] / [mode]
  * a row WITHOUT a relation word starts a new course ("---" after the name = no prerequisite),
  * the rows that follow it WITH a relation word are that course's prerequisites / equivalents.
The credit-hours column is empty in this text, so hours are not available.
Run:  python -m src.plan_parser data/cpt/train.txt data/cpt/val.txt   -> data/course_table.json + .csv
"""
import csv, json, re, sys
from pathlib import Path

REL = {"سابق دراسة": "prior_study", "سابق نجاح": "prior_pass", "متزامن": "concurrent",
       "سابق أو متزامن": "prior_or_concurrent", "مكافئ": "equivalent"}
MODES = {"وجاهي", "مدمج", "إلكتروني كامل عن بعد"}
SECTION = re.compile(r"\(\d+\)\s*ساعة")
HEADERS = {"رقم السطر", "الرمز", "المساق", "الساعات", "المتطلب السابق", "آلية التدريس"}
CODE = re.compile(r"^\d{5,8}$")
sp = lambda s: re.sub(r"\s+", " ", s).strip()


def parse(paths):
    lines = [sp(l) for p in paths for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    rows, section, i = [], "", 0
    while i < len(lines):
        l = lines[i]
        if SECTION.search(l):
            section = l; i += 1; continue
        if CODE.match(l) and i + 2 < len(lines):
            code, short, name = l, lines[i + 1], lines[i + 2]
            i += 3; rel, dash = None, False
            while i < len(lines) and not CODE.match(lines[i]) and not SECTION.search(lines[i]) and lines[i] not in HEADERS:
                t = lines[i]
                if t in REL: rel = REL[t]
                elif t == "---": dash = True
                elif t not in MODES and not re.match(r"^\d+$", t): break
                i += 1
            rows.append({"code": code, "short": short, "name": name, "rel": rel, "dash": dash, "section": section})
            continue
        i += 1
    courses, cur = {}, None
    for r in rows:
        if r["rel"] is None:                         # new course
            cur = {"code": r["code"], "short": r["short"], "name": r["name"], "section": r["section"],
                   "no_prereq_marker": r["dash"], "prereqs": [], "equivalents": []}
            courses.setdefault(r["code"], cur) if r["code"] not in courses else None
            if r["code"] in courses and courses[r["code"]] is not cur:   # same course listed twice: keep first
                cur = courses[r["code"]]
        elif cur is not None:
            tgt = cur["equivalents"] if r["rel"] == "equivalent" else cur["prereqs"]
            item = {"code": r["code"], "short": r["short"], "name": r["name"], "rel": r["rel"]}
            if item not in tgt: tgt.append(item)
    return list(courses.values())


if __name__ == "__main__":
    paths = sys.argv[1:] or ["data/cpt/train.txt", "data/cpt/val.txt"]
    cs = parse(paths)
    Path("data").mkdir(exist_ok=True)
    json.dump(cs, open("data/course_table.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open("data/course_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f); w.writerow(["code", "short", "name", "section", "prerequisites (relation)", "equivalents"])
        for c in cs:
            w.writerow([c["code"], c["short"], c["name"], c["section"],
                        "; ".join(f"{p['name']} [{p['rel']}]" for p in c["prereqs"]) or "none",
                        "; ".join(e["name"] for e in c["equivalents"])])
    print(len(cs), "courses;", sum(bool(c["prereqs"]) for c in cs), "with prerequisites")
