"""Train LoRA (fp16) or QLoRA (4-bit NF4) with identical settings.
Only the base model loading precision changes between the two runs.

  !python p3_train.py --mode lora  --max_steps 60   # smoke test
  !python p3_train.py --mode qlora --max_steps 60   # smoke test
  !python p3_train.py --mode lora                   # full run
  !python p3_train.py --mode qlora                  # full run
"""
import argparse, json, os, time
import torch

import p3_config as C
from p3_data import load_pairs, build_tokenized

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["lora", "qlora"])
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--push", action="store_true")
a = ap.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("Need a GPU (Colab T4).")

torch.manual_seed(C.SEED)
torch.cuda.manual_seed_all(C.SEED)
torch.cuda.reset_peak_memory_stats()

# ---- tokenizer + data (identical for both runs) ----
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(C.MODEL_NAME)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

pairs = load_pairs()
train_ds, val_ds = build_tokenized(tok, pairs)
print(f"train={len(train_ds)} val={len(val_ds)}")

# ---- memory estimate (Chapter 2 math) ----
from p3_estimate import estimate_for_run
est = estimate_for_run(a.mode)
print("memory estimate:", json.dumps(est, indent=2))

# ---- model ----
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

if a.mode == "qlora":
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        C.MODEL_NAME, dtype=torch.float16,
        device_map={"": 0}, quantization_config=bnb,
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        C.MODEL_NAME, dtype=torch.float16,
    ).to("cuda:0")

mem_after_load = torch.cuda.max_memory_allocated() / 2**30
model.config.use_cache = False

if a.mode == "qlora":
    # Standard bitsandbytes requirement; not an experimental confound
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True
    )
else:
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()

# Identical adapter init across runs
torch.manual_seed(C.SEED)
torch.cuda.manual_seed_all(C.SEED)
model = get_peft_model(model, LoraConfig(
    r=C.LORA_R,
    lora_alpha=C.LORA_ALPHA,
    lora_dropout=C.LORA_DROPOUT,
    target_modules=C.TARGET_MODULES,
    task_type="CAUSAL_LM",
))
model.print_trainable_parameters()
n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_total     = sum(p.numel() for p in model.parameters())

# ---- trainer ----
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

out_dir = f"outputs/ckpt_{a.mode}"
os.makedirs(out_dir, exist_ok=True)
eval_steps = C.EVAL_STEPS if a.max_steps < 0 else min(C.EVAL_STEPS, a.max_steps)

args = TrainingArguments(
    output_dir=out_dir,
    per_device_train_batch_size=C.BATCH,
    per_device_eval_batch_size=C.BATCH,
    gradient_accumulation_steps=C.GRAD_ACCUM,
    num_train_epochs=C.EPOCHS,
    max_steps=a.max_steps if a.max_steps > 0 else -1,
    learning_rate=C.LR,
        warmup_steps=max(1, int(0.10 * (len(train_ds) // (C.BATCH * C.GRAD_ACCUM) * C.EPOCHS))),
    lr_scheduler_type="cosine",
    logging_steps=5,
    eval_strategy="steps",
    eval_steps=eval_steps,
    save_strategy="steps",
    save_steps=eval_steps,
    save_total_limit=2,
    load_best_model_at_end=(a.max_steps < 0),
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    fp16=True,
    bf16=False,
    report_to=[],
    remove_unused_columns=False,
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
)

t0 = time.time()
trainer.train()
wall = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 2**30

best_val = None
for h in trainer.state.log_history:
    if "eval_loss" in h:
        best_val = h["eval_loss"] if best_val is None else min(best_val, h["eval_loss"])

# ---- save adapter + cost table ----
ad_dir = C.ADAPTER_DIR / a.mode
ad_dir.mkdir(parents=True, exist_ok=True)
model.save_pretrained(ad_dir)
tok.save_pretrained(ad_dir)
adapter_mb = sum(p.stat().st_size for p in ad_dir.rglob("*") if p.is_file()) / 2**20

C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
cost = {
    "mode": a.mode,
    "model": C.MODEL_NAME,
    "trainable_params": n_trainable,
    "total_params": n_total,
    "trainable_pct": round(100 * n_trainable / n_total, 4),
    "peak_gpu_memory_gb": round(peak, 3),
    "mem_after_load_gb": round(mem_after_load, 3),
    "training_time_s": round(wall, 1),
    "adapter_size_mb": round(adapter_mb, 2),
    "best_val_loss": best_val,
    "steps": trainer.state.global_step,
    "memory_estimate": est,
    "seed": C.SEED,
    "lora_r": C.LORA_R,
    "lora_alpha": C.LORA_ALPHA,
    "lora_dropout": C.LORA_DROPOUT,
    "lr": C.LR,
    "batch": C.BATCH,
    "grad_accum": C.GRAD_ACCUM,
}
(C.RESULTS_DIR / f"cost_{a.mode}.json").write_text(json.dumps(cost, indent=2))
(C.RESULTS_DIR / f"log_{a.mode}.json").write_text(json.dumps(trainer.state.log_history, indent=2))
print(json.dumps(cost, indent=2))

if a.push:
    from huggingface_hub import HfApi
    repo = f"{C.HF_ORG}/{C.TEAM}-{a.mode}"
    HfApi().create_repo(repo, private=True, exist_ok=True)
    HfApi().upload_folder(folder_path=str(ad_dir), repo_id=repo, repo_type="model")
    print("pushed ->", repo)
