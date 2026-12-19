"""Chat-template helpers. ONE place builds prompts for training, scoring and the Modelfile,
so every stage sees exactly the same format (template mismatch is the #1 deployment bug)."""

SYSTEM_PROMPT = (
    "You are a course-planning assistant for the JUST Data Science study plan. "
    "Answer only from the study plan and university regulations. "
    "If the answer is not in them, or the question is personal, say you don't know "
    "and point the student to the right office."
)

END_TOKEN = "<|im_end|>"  # ChatML end-of-turn (SmolLM2, Qwen3)


def template_kwargs(model_name: str) -> dict:
    """Qwen3 has a thinking mode; turn it off (the template then adds an empty <think></think>)."""
    return {"enable_thinking": False} if "qwen3" in model_name.lower() else {}


def build_messages(question, answer=None, fewshot=None, system=SYSTEM_PROMPT):
    msgs = [{"role": "system", "content": system}]
    for q, a in (fewshot or []):
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": question})
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def render_prompt(tok, model_name, question, fewshot=None):
    """Text the model sees up to (and including) the start of the assistant turn."""
    return tok.apply_chat_template(
        build_messages(question, None, fewshot), tokenize=False,
        add_generation_prompt=True, **template_kwargs(model_name))


def end_token(tok) -> str:
    return END_TOKEN if END_TOKEN in tok.get_vocab() else tok.eos_token


def encode_example(tok, model_name, question, answer, max_length):
    """Tokenise one SFT example; labels are -100 on everything except the answer (+ end token).
    Built from the model's OWN chat template, so loss is on assistant answers only."""
    prompt = render_prompt(tok, model_name, question)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer + end_token(tok), add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[:max_length]
    labels = ([-100] * len(p_ids) + a_ids)[:max_length]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}
