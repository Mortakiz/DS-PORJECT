"""Phase 3, Part B: the QLoRA run again, with Unsloth. Same model, data, rank, lr, batch size, steps.
Run in a FRESH runtime (Unsloth pins library versions). `import unsloth` must come before transformers/peft.

  python train_unsloth.py --max_steps 60
  python train_unsloth.py --push
"""
import argparse
from unsloth import FastLanguageModel          # noqa: E402  (must be first)
import torch
from transformers import DataCollatorForSeq2Seq, Trainer, set_seed

from src.config import load_cfg
from src.training_common import build_datasets, make_args, model_card, plan_steps, push_adapter, run_and_record

ap = argparse.ArgumentParser()
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--results_dir", default="results/phase3")
ap.add_argument("--adapter_root", default="outputs/adapters")
ap.add_argument("--run", default="unsloth")
ap.add_argument("--gc", default="unsloth", choices=["unsloth", "standard"],
                help="'unsloth' = Unsloth's own gradient checkpointing (its feature); 'standard' = same as Part A")
ap.add_argument("--dropout", type=float, default=None, help="default = config value (0.05) for a fair comparison; "
                "0.0 enables Unsloth's fastest path (report it as an extra row, not as the main comparison)")
ap.add_argument("--push", action="store_true")
a = ap.parse_args()

cfg = load_cfg(a.config)
set_seed(cfg["seed"])
torch.cuda.reset_peak_memory_stats()

model, tok = FastLanguageModel.from_pretrained(cfg["model_name"], max_seq_length=cfg["max_length"],
                                               dtype=torch.float16, load_in_4bit=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
mem_after_load = torch.cuda.max_memory_allocated() / 2**30
drop = cfg["lora_dropout"] if a.dropout is None else a.dropout
model = FastLanguageModel.get_peft_model(
    model, r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=drop,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing=("unsloth" if a.gc == "unsloth" else True), random_state=cfg["seed"])
model.print_trainable_parameters()

train_ds, val_ds, info = build_datasets(tok, cfg, cfg["model_name"], cfg["sft_path"], cfg["test_path"],
                                        a.results_dir, cfg["max_length"])
per_epoch, total, eval_steps = plan_steps(len(train_ds), cfg)
args = make_args(cfg, f"outputs/ckpt_{a.run}", eval_steps, a.max_steps)
args.gradient_checkpointing = False                 # Unsloth manages checkpointing itself
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
cost, ad_dir = run_and_record(a.run, trainer, model, tok, cfg, a.results_dir, a.adapter_root, info,
                              extra={"mem_after_load_gb": mem_after_load, "unsloth_gc": a.gc, "lora_dropout": drop,
                                     "max_steps_arg": a.max_steps})
if a.push:
    push_adapter(ad_dir, f"{cfg['hf_org']}/{cfg['team']}-qlora-unsloth", model_card("unsloth", cfg, cost))
