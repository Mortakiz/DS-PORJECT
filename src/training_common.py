"""Shared training / cost-measurement code for train_lora.py and train_unsloth.py."""
import json, math, time
from pathlib import Path


def dir_size_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


def build_datasets(tok, cfg, model_name, sft_path, test_path, report_dir, max_length):
    from datasets import Dataset
    from .chat import encode_example
    from .data import prepare
    extra = [x for x in (cfg.get("extra_pairs"), cfg.get("refusal_pairs") if cfg.get("add_refusals") else None) if x]
    train, val, info = prepare(sft_path, test_path, cfg["val_fraction"], cfg["seed"], extra=extra, report_dir=report_dir)
    enc = lambda pairs: Dataset.from_list([encode_example(tok, model_name, q, a, max_length) for q, a in pairs])
    train_ds, val_ds = enc(train), enc(val)
    ex = train_ds[0]                                   # sanity check: show exactly what is trained on
    print("FULL TEXT      :", repr(tok.decode(ex["input_ids"])))
    print("LOSS ON (answer):", repr(tok.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100])))
    print("longest example:", max(len(x) for x in train_ds["input_ids"]), "tokens (max_length =", max_length, ")")
    return train_ds, val_ds, info


def plan_steps(n_train, cfg):
    bs, ga, ep = cfg["per_device_batch_size"], cfg["grad_accum"], cfg["epochs"]
    per_epoch = max(1, math.ceil(n_train / (bs * ga)))
    total = per_epoch * ep
    eval_steps = max(1, min(cfg["eval_steps"], total // 6 or 1))
    if total < 50:
        print(f"\n!!! WARNING: only {total} optimizer steps in total ({n_train} train examples, effective batch "
              f"{bs*ga}). Time/memory comparisons will be noisy. Add more SFT pairs (see README, 'Data size').\n")
    return per_epoch, total, eval_steps


def make_args(cfg, out_dir, eval_steps, max_steps):
    from transformers import TrainingArguments
    return TrainingArguments(
        output_dir=str(out_dir), seed=cfg["seed"], data_seed=cfg["seed"],
        per_device_train_batch_size=cfg["per_device_batch_size"],
        per_device_eval_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        learning_rate=cfg["learning_rate"], warmup_ratio=cfg["warmup_ratio"],
        lr_scheduler_type="cosine", num_train_epochs=cfg["epochs"], max_steps=max_steps,
        fp16=True, bf16=False,                      # T4: fp16 only
        optim="adamw_torch",                        # same optimizer for every run
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps", eval_steps=eval_steps, save_strategy="steps", save_steps=eval_steps,
        logging_steps=max(1, eval_steps // 2), save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        report_to="none", remove_unused_columns=False,
    )


def run_and_record(run_name, trainer, model, tok, cfg, results_dir, adapter_root, data_info, extra=None):
    """Train, then write cost_<run>.json + log_<run>.json to results_dir and save the best adapter."""
    import torch
    t0 = time.time()
    trainer.train()
    wall = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    reserved = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else None
    ad_dir = Path(adapter_root) / run_name
    model.save_pretrained(ad_dir); tok.save_pretrained(ad_dir)       # best checkpoint (load_best_model_at_end)
    n_train, n_total = model.get_nb_trainable_parameters()
    evals = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
    cost = {"run": run_name, "trainable_params": n_train, "total_params": n_total,
            "trainable_pct": 100 * n_train / n_total, "peak_mem_allocated_gb": peak,
            "peak_mem_reserved_gb": reserved, "train_time_s": wall,
            "global_steps": trainer.state.global_step, "adapter_size_mb": dir_size_mb(ad_dir),
            "best_val_loss": min(evals) if evals else None,
            "best_checkpoint": trainer.state.best_model_checkpoint, "data": data_info, **(extra or {})}
    d = Path(results_dir); d.mkdir(parents=True, exist_ok=True)
    (d / f"cost_{run_name}.json").write_text(json.dumps(cost, indent=2), encoding="utf-8")
    (d / f"log_{run_name}.json").write_text(json.dumps(trainer.state.log_history, indent=2), encoding="utf-8")
    print(json.dumps(cost, indent=2))
    return cost, ad_dir


def push_adapter(ad_dir, repo_id, card_text):
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo_id, private=True, exist_ok=True)
    (Path(ad_dir) / "README.md").write_text(card_text, encoding="utf-8")
    api.upload_folder(folder_path=str(ad_dir), repo_id=repo_id)
    print("pushed ->", f"https://huggingface.co/{repo_id}")


def model_card(run, cfg, cost):
    return f"""---
base_model: {cfg['model_name']}
library_name: peft
tags: [lora, {'qlora' if '4bit' in run or run in ('qlora','unsloth') else 'lora'}, arabic]
---
# {run}
Adapter for the JUST study-plan assistant (course project, Phase 3).
- Base model: `{cfg['model_name']}` ({'4-bit NF4' if run != 'lora' else 'fp16'} during training)
- LoRA r={cfg['lora_r']}, alpha={cfg['lora_alpha']}, dropout={cfg['lora_dropout']}, all linear layers
- lr {cfg['learning_rate']}, effective batch {cfg['per_device_batch_size']*cfg['grad_accum']}, epochs {cfg['epochs']}, seed {cfg['seed']}
- Best validation loss: {cost['best_val_loss']}
- Trainable parameters: {cost['trainable_params']:,}
- Loss on assistant answers only; model's own chat template (thinking off for Qwen3).
"""
