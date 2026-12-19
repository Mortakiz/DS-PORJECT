"""Build NEW SFT pairs from the study-plan table (data/course_table.json) -> data/sft_extra.json

  python -m src.build_sft_from_plan                      # strict: courses the test set asks about are left out
  python -m src.build_sft_from_plan --tested other_intents   # tested courses appear only via NON-test question types

Every pair is a fact from the plan; several question templates per fact (Arabic and English question, Arabic answer
names). Test questions themselves are never copied; src.data.prepare() filters again at training time.
"""
import argparse, json, random, re

REL_AR = {"prior_study": "سابق دراسة", "prior_pass": "سابق نجاح", "concurrent": "متزامن", "prior_or_concurrent": "سابق أو متزامن"}
REL_EN = {"prior_study": "must be completed first", "prior_pass": "must be passed first",
          "concurrent": "can be taken at the same time", "prior_or_concurrent": "can be taken before or at the same time"}
SECTION = {"جامعة إجباري": ("إجباري (متطلب جامعة)", "Mandatory (university requirement)"),
           "جامعة اختياري": ("اختياري (متطلب جامعة)", "Elective (university requirement)"),
           "كلية إجباري": ("إجباري (متطلب كلية)", "Mandatory (college requirement)"),
           "قسم إجباري": ("إجباري (متطلب قسم)", "Mandatory (department requirement)")}
# English names used in the test set -> course code (to find which courses the test asks about)
EN_ALIAS = {"deep learning lab": 1783310, "deep learning": 1783300, "big data lab": 1783220, "big data": 1783211,
            "machine learning lab": 1782320, "machine learning": 1782301, "calculus": 821011, "data structures": 822112,
            "introduction to programming": 8210111, "intro to programming": 8210111, "intro to oop": 821127,
            "professional practice (1)": 1782950, "professional practice (2)": 1783951, "professional practice (3)": 1784950,
            "image processing": 1782520, "graduation project (1)": 1784801, "graduation project (2)": 1784811,
            "linear algebra": 901400, "data governance": 1784390, "communication skills": 822031, "history of": 822310}


def clean(n):
    n = re.sub(r"\s*\((?:لغير|غير|باللغ)[^)]*\)", "", n)
    n = re.sub(r"\s*\"[^\"]*\"", "", n)
    return re.sub(r"\s+", " ", n).strip()


# Courses that the 30 test questions ask about (checked by hand against every question of SEED-TEST-CSV.csv).
# Update this set if the test set ever changes.
TESTED = {1783300: "التعلم العميق", 1783310: "مختبر التعلم العميق", 1783211: "البيانات الكبيرة",
          1783220: "مختبر البيانات الكبيرة", 1782301: "تعلم الآلات", 1782320: "مختبر تعلم الآلات",
          821011: "تفاضل و تكامل (1)", 901400: "مبادىء الجبر الخطي", 822112: "تراكيب البيانات",
          8210111: "مقدمة في البرمجة", 821127: "مقدمة في البرمجة الكينونية", 1782520: "معالجة البيانات المرئية",
          1782950: "الممارسة المهنية (1)", 1783951: "الممارسة المهنية (2)", 1784950: "الممارسة المهنية (3)",
          1784801: "مشروع تخرج (1)", 1784811: "مشروع تخرج (2)", 1784390: "حوكمة البيانات",
          822031: "مهارات الاتصال وأخلاقيات المهنة", 822310: "تاريخ العلوم عند العرب"}


def tested_codes(cs=None, test_csv=None):
    return set(TESTED)


def fmt_p(p, lang):
    base = f"{clean(p['name'])} ({p['short']})"
    return base if lang == "ar" else base


def prereq_answer(c, lang):
    ps = c["prereqs"]
    if not ps:
        return "لا يوجد متطلب سابق لهذا المساق." if lang == "ar" else "There is no prerequisite for this course."
    if lang == "ar":
        parts = [f"{fmt_p(p,'ar')}" + ("" if p["rel"] == "prior_study" else f" ({REL_AR[p['rel']]})") for p in ps]
        return ("المتطلب السابق هو: " if len(ps) == 1 else "المتطلبات السابقة هي: ") + "، ".join(parts) + "."
    parts = [f"{fmt_p(p,'en')}" + ("" if p["rel"] == "prior_study" else f" - {REL_EN[p['rel']]}") for p in ps]
    return ("The prerequisite is: " if len(ps) == 1 else "The prerequisites are: ") + "; ".join(parts) + "."


def build(cs, tested, mode, seed=42):
    rnd = random.Random(seed)
    P = []
    add = lambda q, a: P.append({"question": q, "answer": a})
    AR_PQ = ["ما هو المتطلب السابق لمساق {n}؟", "ما هي متطلبات مساق {n}؟", "ماذا يجب أن أدرس قبل مساق {n}؟", "هل لمساق {n} متطلب سابق؟"]
    EN_PQ = ["What is the prerequisite for {n}?", "Which course must I finish before taking {n}?", "Does {n} have a prerequisite?", "What do I need before enrolling in {n}?"]
    reverse = {}
    for c in cs:
        for p in c["prereqs"]:
            reverse.setdefault(int(p["code"]), []).append(c)
    for c in cs:
        code, n = int(c["code"]), clean(c["name"])
        is_t = code in tested
        if is_t and mode == "exclude":
            continue
        prereq_qs = not is_t
        if c["prereqs"]:
            k_ar, k_en = 4, 3
        else:
            k_ar, k_en = 2, 1                                    # no-prereq courses: fewer pairs (avoid a "None" majority)
        if prereq_qs:
            for t in rnd.sample(AR_PQ, k_ar): add(t.format(n=n), prereq_answer(c, "ar"))
            for t in rnd.sample(EN_PQ, k_en): add(t.format(n=n), prereq_answer(c, "en"))
        if not is_t:
            add(f"ما هو رمز مساق {n}؟", f"رمز المساق {c['code']} ({c['short']}).")
            add(f"What is the course code for {n}?", f"The course code is {c['code']} ({c['short']}).")
            if c["section"] and not c["section"].startswith("?"):
                key = next((k for k in SECTION if c["section"].startswith(k)), None)
                if key and c.get("from") != "val":
                    add(f"هل مساق {n} إجباري أم اختياري؟", SECTION[key][0])
                    add(f"Is {n} mandatory or elective?", SECTION[key][1])
            for p in c["prereqs"]:
                if int(p["code"]) in tested and mode == "exclude":
                    continue
                pn = clean(p["name"])
                if p["rel"] in ("prior_study", "prior_pass"):
                    add(f"هل يمكنني أخذ مساق {n} ومساق {pn} في نفس الفصل؟", f"لا. مساق {pn} متطلب سابق لمساق {n} ويجب إنهاؤه أولاً.")
                    add(f"Can I take {n} and {pn} in the same semester?", f"No; {pn} is a prerequisite for {n}, so you must finish it first.")
                else:
                    add(f"هل يمكنني أخذ مساق {n} ومساق {pn} في نفس الفصل؟", f"نعم. مساق {pn} متطلب {REL_AR[p['rel']]} ويمكن أخذه مع مساق {n}.")
                    add(f"Can I take {n} and {pn} in the same semester?", f"Yes; {pn} {REL_EN[p['rel']]} relative to {n}.")
            if len(c["prereqs"]) == 1:
                add(f"ما نوع المتطلب السابق لمساق {n}؟", f"{REL_AR[c['prereqs'][0]['rel']]}.")
        # reverse lookup (a different question type from the test set): allowed for every non-excluded course
        deps = [d for d in reverse.get(code, []) if not (mode == "exclude" and int(d["code"]) in tested)]
        if deps and (not is_t or mode == "other_intents"):
            ds = deps[:4]
            add(f"ما المساقات التي تتطلب مساق {n} كمتطلب سابق؟", "، ".join(clean(d["name"]) for d in ds) + ".")
            add(f"Which courses require {n} as a prerequisite?", "; ".join(clean(d["name"]) for d in ds) + ".")
    uniq = list({(p["question"], p["answer"]): p for p in P}.values())
    rnd.shuffle(uniq)
    return uniq


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="data/course_table.json");     ap.add_argument("--tested", choices=["exclude", "other_intents"], default="exclude")
    ap.add_argument("--out", default="data/sft_extra.json")
    a = ap.parse_args()
    cs = json.load(open(a.table, encoding="utf-8"))
    for c in cs: c["from"] = c.get("from", "")
    tc = tested_codes()
    pairs = build(cs, tc, a.tested)
    json.dump(pairs, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    names = [clean(c["name"]) for c in cs if int(c["code"]) in tc]
    print(f"{len(pairs)} unique pairs -> {a.out}\ncourses the test set asks about ({len(tc)}), {a.tested}: {names}")
