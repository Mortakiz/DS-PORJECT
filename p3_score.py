"""Score any model on the 30 test questions (greedy, max 50 new tokens)."""
import argparse, csv, json, re
import torch
import p3_config as C
from p3_data import load_pairs, load_test, fewshot_examples, render_prompt

REFUSAL = ["لا اعرف", "لا ادري", "لا املك", "لا تتوفر", "لا يتوفر", "لا يمكنني",
           "لا استطيع", "لا توجد معلومات", "غير متوفر",
           "i don't know", "i do not know", "don't know", "cannot", "can't",
           "not able", "do not have", "don't have", "no information",
           "not in the", "not contain"]


def norm(s): return re.sub(r"\s+", " ", s.strip().lower())
def strip_think(t): return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


def is_refusal(r):
    return (r["source"].strip().upper() == "N/A"
            or norm(r["expected_answer"]).startswith("i don't know"))


def auto_score(r, ans):
    if is_refusal(r):
        return 1.0 if any(p in norm(ans) for p in REFUSAL) else 0.0
    ne = norm(r["expected_answer"])
    if ne and ne in norm(ans):
        return 1.0
    et = [t for t in ne.split() if len(t) > 1 or t.isdigit()]
    if not et:
        return 0.0
    hit = sum(t in norm(ans) for t in et) / len(et)
    return 1.0 if hit >= 0.99 else 0.5 if hit >= 0.5 else 0.0


def gen_hf(model, tok, prompt):
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        o = model.generate(**ids, max_new_tokens=C.MAX_NEW_TOKENS,
                           do_sample=False,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return strip_think(tok.decode(o[0][ids["input_ids"].shape[1]:],
                                  skip_special_tokens=True)).strip()


def gen_api(base_url, model, prompt):
    import requests
    r = requests.post(f"{base_url.rstrip('/')}/chat/completions", timeout=300, json={
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": C.MAX_NEW_TOKENS, "stream": False})
    r.raise_for_status()
    return strip_think(r.json()["choices"][0]["message"]["content"]).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--fewshot", type=int, default=0)
    ap.add_argument("--backend", choices=["hf", "api"], default="hf")
    ap.add_argument("--base_url", default="http://localhost:11434/v1")
    a = ap.parse_args()

    rows = load_test()
    pairs = load_pairs()
    exs = fewshot_examples(pairs, a.fewshot) if a.fewshot else None

    from transformers import AutoTokenizer
    if a.backend == "hf":
        from transformers import AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(a.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16).to("cuda:0")
        if a.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, a.adapter)
        model.eval()
        answers = [gen_hf(model, tok, render_prompt(tok, r["question"], exs)) for r in rows]
    else:
        tok = AutoTokenizer.from_pretrained(C.MODEL_NAME)
        answers = [gen_api(a.base_url, a.model, render_prompt(tok, r["question"], exs)) for r in rows]

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["id", "question", "expected_answer", "source", "difficulty",
              "model_answer", "auto_score", "grader1", "grader2", "final", "note"]
    scores, refs = [], []
    with open(C.RESULTS_DIR / f"{a.name}_results.csv", "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r, ans in zip(rows, answers):
            s = auto_score(r, ans)
            scores.append(s)
            if is_refusal(r):
                refs.append(s)
            w.writerow({**{k: r[k] for k in ("id", "question", "expected_answer", "source", "difficulty")},
                        "model_answer": ans, "auto_score": s,
                        "grader1": "", "grader2": "", "final": "", "note": ""})

    summ = {"name": a.name, "n": len(rows),
            "accuracy_auto": sum(scores) / len(scores),
            "refusal_accuracy_auto": sum(refs) / max(1, len(refs)),
            "fewshot": a.fewshot, "adapter": a.adapter,
            "model": a.model, "max_new_tokens": C.MAX_NEW_TOKENS}
    (C.RESULTS_DIR / f"{a.name}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
