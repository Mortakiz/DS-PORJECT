"""Load sft_pairs.json (string format) -> dedupe -> messages -> tokenized
with the model's own chat template, assistant-only labels, leak-free val split."""
import json, re
from datasets import Dataset
import p3_config as C


def load_pairs(path=C.SFT_JSON, dedupe=True):
    raw = json.load(open(path, encoding="utf-8"))
    seen, pairs = set(), []
    for s in raw:
        m = re.search(r"<\|user\|>(.*?)<\|assistant\|>(.*?)<\|end\|>", s, re.S)
        if not m:
            continue
        u, a = m.group(1).strip(), m.group(2).strip()
        key = (u, a)
        if dedupe and key in seen:
            continue
        seen.add(key)
        pairs.append({"messages": [
            {"role": "user",      "content": u},
            {"role": "assistant", "content": a},
        ]})
    return pairs


def build_tokenized(tok, pairs, max_length=C.MAX_LENGTH):
    def tok_one(ex):
        msgs = ex["messages"]
        full = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        enc  = tok(full, truncation=True, max_length=max_length)
        ids  = enc["input_ids"]
        labels = [-100] * len(ids)

        prev_len = 0
        for i, m in enumerate(msgs):
            prefix = tok.apply_chat_template(
                msgs[:i + 1], tokenize=False,
                add_generation_prompt=(m["role"] == "assistant"),
            )
            pids = tok(prefix, truncation=True, max_length=max_length)["input_ids"]
            if m["role"] == "assistant":
                for j in range(prev_len, min(len(pids), len(ids))):
                    labels[j] = ids[j]
            prev_len = len(pids)

        return {"input_ids": ids, "attention_mask": enc["attention_mask"], "labels": labels}

    ds = Dataset.from_list(pairs).map(tok_one, remove_columns=["messages"])
    n_val = max(1, int(len(ds) * C.VAL_FRACTION))
    sp = ds.train_test_split(test_size=n_val, seed=C.SEED)
    return sp["train"], sp["test"]


def load_test(path=C.TEST_CSV):
    import csv
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    out = []
    for i, r in enumerate(rows):
        q = r.get("question") or r.get("Question") or r.get("q")
        a = r.get("expected_answer") or r.get("answer") or r.get("expected") or ""
        s = r.get("source") or r.get("Source") or ""
        d = r.get("difficulty") or ""
        rid = r.get("id") or r.get("Id") or str(i)
        out.append({"id": rid, "question": q, "expected_answer": a,
                    "source": s, "difficulty": d})
    return out


def fewshot_examples(pairs, k=3):
    ar = [p for p in pairs if re.search(r"[\u0600-\u06FF]", p["messages"][0]["content"])]
    en = [p for p in pairs if not re.search(r"[\u0600-\u06FF]", p["messages"][0]["content"])]
    return (ar[:1] + en[:1] + ar[1:2] + en[1:2])[:k]


def render_prompt(tok, question, examples=None):
    msgs = []
    if examples:
        for ex in examples:
            msgs += ex["messages"]
    msgs.append({"role": "user", "content": question})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
