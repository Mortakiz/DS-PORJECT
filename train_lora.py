"""Phase 3, Part A: LoRA (fp16 base) and QLoRA (4-bit NF4 base). The ONLY difference is --load_in_4bit.

  python train_lora.py --run lora  --max_steps 60       # smoke test
  python train_lora.py --run lora
  python train_lora.py --run qlora --load_in_4bit
Restart the runtime between runs (or rely on the peak-memory reset below) so memory numbers belong to one run.
"""
import argparse
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq, Trainer, set_seed

from src.config import load_cfg
from src.training_common import build_datasets, make_args, model_card, plan_steps, push_adapter, run_and_record

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, choices=["lora", "qlora"])
ap.add_argument("--load_in_4bit", action="store_true")
ap.add_argument("--max_steps", type=int, default=-1, help="60 for the smoke test")
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--results_dir", default="results/phase3")
ap.add_argument("--adapter_root", default="outputs/adapters")
ap.add_argument("--push", action="store_true", help="push the adapter to the private HF org")
a = ap.parse_args()
assert (a.run == "qlora") == a.load_in_4bit, "qlora <=> --load_in_4bit (keep the two runs identical otherwise)"

cfg = load_cfg(a.config)
set_seed(cfg["seed"])
torch.cuda.reset_peak_memory_stats()

tok = AutoTokenizer.from_pretrained(cfg["model_name"])
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
train_ds, val_ds, info = build_datasets(tok, cfg, cfg["model_name"], cfg["sft_path"], cfg["test_path"],
                                        a.results_dir, cfg["max_length"])
per_epoch, total, eval_steps = plan_steps(len(train_ds), cfg)
print(f"train={len(train_ds)} val={len(val_ds)} steps/epoch={per_epoch} total={total} eval_every={eval_steps}")

kw = dict(dtype=torch.float16, device_map={"": 0})
if a.load_in_4bit:
    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], **kw)
mem_after_load = torch.cuda.max_memory_allocated() / 2**30

# Same preparation for both runs (we deliberately do NOT call prepare_model_for_kbit_training: it upcasts
# embeddings/norms to fp32 and would add a second difference besides 4-bit loading).
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
torch.manual_seed(cfg["seed"])                       # identical adapter initialisation in both runs
model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                                         lora_dropout=cfg["lora_dropout"], target_modules="all-linear",
                                         task_type="CAUSAL_LM"))
model.print_trainable_parameters()

args = make_args(cfg, f"outputs/ckpt_{a.run}", eval_steps, a.max_steps)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
cost, ad_dir = run_and_record(a.run, trainer, model, tok, cfg, a.results_dir, a.adapter_root, info,
                              extra={"mem_after_load_gb": mem_after_load, "max_steps_arg": a.max_steps})
if a.push:
    push_adapter(ad_dir, f"{cfg['hf_org']}/{cfg['team']}-{a.run}", model_card(a.run, cfg, cost))
