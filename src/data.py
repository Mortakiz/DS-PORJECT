"""Phase 3 data prep: Phase 2 SFT pairs -> messages format, with a test-leakage filter.

Run:  python -m src.data --sft data/sft_pairs.json --test tests/SEED-TEST-CSV.csv
"""
import argparse, csv, difflib, json, random, re, unicodedata
from pathlib import Path

TAGGED = re.compile(r"<\|user\|>\s*(.*?)\s*<\|assistant\|>\s*(.*?)\s*(?:<\|end\|>)?\s*$", re.S)


def norm(s: str) -> str:
    """Normalise for matching: lowercase, strip diacritics/punctuation, unify Arabic letter forms."""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[\u064B-\u0652\u0640]", "", s)             # tashkeel, tatweel
    s = re.sub("[إأآا]", "ا", s).replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def read_test(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_sft(path):
    """Accepts Phase 2 tagged strings, {question, answer}, {prompt, response}, or {messages}."""
    p = Path(path)
    raw = ([json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
           if p.suffix == ".jsonl" else json.loads(p.read_text(encoding="utf-8")))
    pairs = []
    for r in raw:
        if isinstance(r, str):
            m = TAGGED.match(r.strip())
            if not m:
                raise ValueError(f"Unrecognised SFT string: {r[:80]!r}")
            q, a = m.group(1), m.group(2)
        elif "messages" in r:
            q = next(x["content"] for x in r["messages"] if x["role"] == "user")
            a = next(x["content"] for x in r["messages"] if x["role"] == "assistant")
        else:
            q = r.get("question") or r.get("prompt")
            a = r.get("answer") or r.get("response")
        pairs.append((q.strip(), a.strip()))
    return pairs


_STOP = set("""ما هو هي هل المتطلب المتطلبات متطلبات متطلب السابق السابقة سابق لمساق مساق في ال
what is are the a an for of course prerequisite prerequisites requirement requirements""".split())


def entity_key(q: str):
    """(intent, arabic tokens, latin tokens) of the COURSE the question is about, ignoring boilerplate words and
    the English gloss in parentheses. Two questions with the same key ask about the same course in the same way."""
    n = norm(q)
    intent = "prereq" if re.search(r"prerequisite|متطلب", n) else "other"
    toks = [t for t in n.split() if t not in _STOP]
    ar = frozenset(t for t in toks if re.search(r"[\u0600-\u06FF]", t))
    la = frozenset(t for t in toks if not re.search(r"[\u0600-\u06FF]", t))
    return intent, ar, la


def is_leak(q, tq):
    (i1, a1, l1), (i2, a2, l2) = entity_key(q), entity_key(tq)
    if i1 == i2 and ((a1 and a1 == a2) or (l1 and l1 == l2)):
        return 1.0                                    # same course, same kind of question
    return difflib.SequenceMatcher(None, norm(q), norm(tq)).ratio()


def drop_leaks(pairs, test_rows, threshold=0.9):
    """Remove SFT pairs that ask the same thing as a test question (same course + same intent, in either
    language, or near-identical text)."""
    kept, leaks = [], []
    for q, a in pairs:
        hit = None
        for r in test_rows:
            sc = is_leak(q, r["question"])
            if sc >= threshold and (hit is None or sc > hit[1]):
                hit = (r["id"], sc)
        (leaks if hit else kept).append((q, a, hit))
    return [(q, a) for q, a, _ in kept], leaks


def split(pairs, val_frac=0.15, seed=42):
    """Split by UNIQUE QUESTION so the same question never lands in both train and validation."""
    by_q = {}
    for q, a in pairs:
        by_q.setdefault(norm(q), []).append((q, a))
    keys = sorted(by_q)
    random.Random(seed).shuffle(keys)
    n_val = max(1, round(len(keys) * val_frac))
    val_keys = set(keys[:n_val])
    tr = [p for k in keys if k not in val_keys for p in by_q[k]]
    va = [p for k in keys if k in val_keys for p in by_q[k]]
    return tr, va


def prepare(sft_path, test_path, val_frac=0.15, seed=42, dedupe=True, extra=None, report_dir=None):
    pairs = read_sft(sft_path)
    n_raw = len(pairs)
    for e in ([extra] if isinstance(extra, str) else extra or []):
        pairs += read_sft(e)
    if dedupe:
        pairs = list(dict.fromkeys(pairs))
    pairs, leaks = drop_leaks(pairs, read_test(test_path))
    train, val = split(pairs, val_frac, seed)
    info = {"raw_pairs": n_raw, "after_dedupe_and_leak_filter": len(pairs), "leaked_removed": len(leaks),
            "train": len(train), "val": len(val)}
    if report_dir:
        Path(report_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(report_dir) / "leakage_report.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f); w.writerow(["sft_question", "sft_answer", "matched_test_id", "similarity"])
            for q, a, (i, r) in leaks:
                w.writerow([q, a, i, f"{r:.2f}"])
        (Path(report_dir) / "data_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return train, val, info


def write_messages_jsonl(pairs, out):
    from .chat import build_messages
    with open(out, "w", encoding="utf-8") as f:
        for q, a in pairs:
            f.write(json.dumps({"messages": build_messages(q, a)}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="data/sft_pairs.json")
    ap.add_argument("--test", default="tests/SEED-TEST-CSV.csv")
    ap.add_argument("--out", default="data/sft_messages.jsonl")
    ap.add_argument("--report_dir", default="results/phase3")
    a = ap.parse_args()
    tr, va, info = prepare(a.sft, a.test, report_dir=a.report_dir)
    write_messages_jsonl(tr + va, a.out)
    print(json.dumps(info, indent=2))
    print(f"wrote {a.out}; leakage details in {a.report_dir}/leakage_report.csv")
