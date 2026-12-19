# Phase 3 report (4 pages max) - fill every TODO from results/phase3/*

## 1. Model choice
We fine-tuned **Qwen3-1.7B** (thinking off) because TODO: Arabic support (the plan and test set are mostly Arabic).
Rejected: SmolLM2-1.7B (weaker Arabic), SmolLM3-3B (LoRA fp16 too tight on a 16 GB T4). Baselines: zero-shot TODO%, 3-shot TODO%.

## 2. Training
Settings: r=16, alpha=32, dropout 0.05, all-linear; lr 2e-4, warmup 10%, effective batch 16 (2x8), TODO epochs,
max_length 512, loss on answers only, seed 42, fp16, best checkpoint by validation loss (every TODO steps).
Data: TODO raw pairs -> TODO after dedupe and leakage filter (TODO removed, see leakage_report.csv) -> TODO train / TODO val.

**Cost table** (paste results/phase3/cost_table.md; keep the *estimated* row, then the measured rows).
Memory estimate method: weights + adapter (fp32 weights, grads, Adam) + logits/loss + checkpointed activations (estimate_memory.py).
Estimate vs measured: TODO (where were we wrong, and why?).

Figure: results/phase3/loss_curves.png (training and validation loss, three runs).

## 3. Deployment
Merged into the 16-bit base (also for QLoRA). Converted with TODO (llama.cpp / Unsloth) to Q4_K_M: **TODO GB** (F16 was TODO GB).
App: TODO (Ollama/LM Studio). Speed: **TODO tokens/s**. Laptop: TODO CPU, TODO GB RAM, TODO GPU. Template/stop token: ChatML + empty think block, stop `<|im_end|>`.

## 4. Results
SCOREBOARD.md table (all rows, Phases 2 and 3). Graders: TODO and TODO agreed on TODO/30 first pass (per model).
**Error analysis** (best model): table of wrong answers with cause (format / missing knowledge / refusal error / forgetting / memorization).
LoRA vs QLoRA disagreements: TODO question ids (compare_runs.py disagree lora qlora). 16-bit vs GGUF disagreements: TODO ids.

**Reflection**
1. QLoRA vs LoRA: saved TODO GB (TODO%) and TODO min (TODO%). Estimates: TODO GB / TODO GB vs measured TODO / TODO.
2. Did 4-bit training / 4-bit deployment change answer quality? Evidence: question ids TODO.
3. Larger fine-tuned model vs Phase 2 and vs 3-shot. On 30 questions one question = 3.3 points, so differences under about TODO points are within noise (state how you judged this).
4. Ship: TODO, because TODO.

## 5. Unsloth
Install worked? TODO (else paste the error and what you tried). Speed TODO vs QLoRA (x faster/slower), memory TODO, quality TODO. Explanation: TODO. Note dropout 0.05 and Unsloth's own 4-bit weights.

## 6. Contributions
- TODO: one line per member
