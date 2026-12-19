"""Score ANY model on the 30 test questions (greedy, same max length, same system prompt).

  python score_phase3.py --name zero_shot --backend hf --model Qwen/Qwen3-1.7B
  python score_phase3.py --name few_shot  --backend hf --model Qwen/Qwen3-1.7B --fewshot 3
  python score_phase3.py --name lora      --backend hf --model Qwen/Qwen3-1.7B --adapter outputs/adapters/lora
  python score_phase3.py --name qlora     --backend hf --model Qwen/Qwen3-1.7B --adapter outputs/adapters/qlora
  python score_phase3.py --name unsloth   --backend hf --model Qwen/Qwen3-1.7B --adapter outputs/adapters/unsloth
  python score_phase3.py --name merged16  --backend hf --model outputs/merged
  python score_phase3.py --name gguf      --backend api --base_url http://localhost:11434/v1 --model team-model

Writes results/phase3/<name>_results.csv (with an auto-score SUGGESTION and empty grader columns for
hand grading 1 / 0.5 / 0) and <name>_summary.json. Hand grading is what you report; see README.
"""
import argparse, csv, json, re, time
from pathlib import Path

from src.chat import build_messages, render_prompt
from src.config import load_cfg
from src.data import norm, read_test

REFUSAL_PHRASES = ["لا اعرف", "لا ادري", "لا املك", "لا تتوفر", "لا يتوفر", "لا يمكنني", "لا استطيع", "لا توجد معلومات",
                   "غير متوفر", "لا تحتوي", "i don t know", "i do not know", "don t know", "cannot", "can t",
                   "not able", "do not have", "don t have", "no information", "not in the", "not contain"]


def is_refusal_row(r):
    return r["source"].strip().upper() == "N/A" or norm(r["expected_answer"]).startswith("i don t know")


def strip_think(t):
    return re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()


def tokens(s):
    return [t for t in norm(s).split() if len(t) > 1 or t.isdigit()]


def auto_score(expected, answer, refusal):
    """A SUGGESTION only. refusal rows: 1 if the answer declines. Others: share of expected key tokens
    (digits/codes/words) found in the answer; all -> 1, >=half -> 0.5, else 0."""
    na = norm(answer)
    if refusal:
        return 1.0 if any(p in na for p in REFUSAL_PHRASES) else 0.0
    ne = norm(expected)
    if ne and ne in na:
        return 1.0
    et = list(dict.fromkeys(tokens(expected)))
    if not et:
        return 0.0
    hit = sum(t in na for t in et) / len(et)
    return 1.0 if hit >= 0.99 else 0.5 if hit >= 0.5 else 0.0


def generate_hf(model, tok, model_name, questions, max_new, fewshot=None):
    import torch
    outs = []
    for q in questions:
        prompt = render_prompt(tok, model_name, q, fewshot)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            o = model.generate(**ids, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None,
                               top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs.append(strip_think(tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)).strip())
    return outs


def generate_api(base_url, model, questions, max_new, fewshot=None):
    import requests
    outs, lat = [], []
    for q in questions:
        t0 = time.time()
        r = requests.post(f"{base_url.rstrip('/')}/chat/completions", timeout=300, json={
            "model": model, "messages": build_messages(q, None, fewshot) if fewshot else build_messages(q),
            "temperature": 0, "max_tokens": max_new, "stream": False})
        r.raise_for_status()
        outs.append(strip_think(r.json()["choices"][0]["message"]["content"]).strip()); lat.append(time.time() - t0)
    return outs, lat


def pick_fewshot(cfg, k):
    from src.data import prepare
    train, _, _ = prepare(cfg["sft_path"], cfg["test_path"], cfg["val_fraction"], cfg["seed"])
    ar = [p for p in train if re.search("[\u0600-\u06FF]", p[0])]
    en = [p for p in train if not re.search("[\u0600-\u06FF]", p[0])]
    picks = (ar[:1] + en[:1] + ar[1:2] + en[1:2])[:k]          # deterministic, from TRAIN pairs only
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backend", choices=["hf", "api"], default="hf")
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter"); ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--fewshot", type=int, default=0)
    ap.add_argument("--base_url", default="http://localhost:11434/v1")
    ap.add_argument("--config", default="config.yaml"); ap.add_argument("--out", default="results/phase3")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    rows = read_test(cfg["test_path"]); qs = [r["question"] for r in rows]
    fs = pick_fewshot(cfg, a.fewshot) if a.fewshot else None
    lat = None
    if a.backend == "hf":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(a.model)
        kw = dict(dtype=torch.float16, device_map={"": 0})
        if a.load_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
        m = AutoModelForCausalLM.from_pretrained(a.model, **kw)
        if a.adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, a.adapter)
        m.eval()
        answers = generate_hf(m, tok, cfg["model_name"], qs, cfg["max_new_tokens"], fs)
    else:
        answers, lat = generate_api(a.base_url, a.model, qs, cfg["max_new_tokens"], fs)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fields = ["id", "question", "expected_answer", "source", "difficulty", "model_answer", "auto_score",
              "grader1", "grader2", "final", "note"] + (["latency_s"] if lat else [])
    scores = []
    with open(out / f"{a.name}_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i, (r, ans) in enumerate(zip(rows, answers)):
            s = auto_score(r["expected_answer"], ans, is_refusal_row(r)); scores.append((s, is_refusal_row(r)))
            w.writerow({**{k: r[k] for k in ("id", "question", "expected_answer", "source", "difficulty")},
                        "model_answer": ans, "auto_score": s, "grader1": "", "grader2": "", "final": "", "note": "",
                        **({"latency_s": f"{lat[i]:.2f}"} if lat else {})})
    ref = [s for s, rf in scores if rf]
    summ = {"name": a.name, "n": len(scores), "graded_by": "auto (suggestion; hand-grade before reporting)",
            "accuracy": sum(s for s, _ in scores) / len(scores), "accuracy_excl_refusal":
            sum(s for s, rf in scores if not rf) / max(1, sum(not rf for _, rf in scores)),
            "refusal_accuracy": sum(ref) / max(1, len(ref)), "fewshot": a.fewshot, "adapter": a.adapter,
            "model": a.model, "max_new_tokens": cfg["max_new_tokens"]}
    if lat:
        summ["mean_latency_s"] = sum(lat) / len(lat)
    (out / f"{a.name}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
