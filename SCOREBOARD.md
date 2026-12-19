# Scoreboard

All Phase 3 models scored on the same 30 test questions (`tests/SEED-TEST-CSV.csv`), greedy decoding (temperature 0), max 50 new tokens.

| Phase | Model | Method | Accuracy | Refusal accuracy | Peak GPU memory | Training time |
|---|---|---|---|---|---|---|
| 2 | Small model (AraGPT2-base, 135M), base | No training | 0% | 0% | not recorded | not recorded |
| 2 | Small model + continued pretraining | Full fine-tuning | 0% | 0% | not recorded | not recorded |
| 2 | Small model + continued pretraining + SFT | Full fine-tuning | 0% | 0% | not recorded | not recorded |
| 3 | Larger model, zero-shot | No training | 15% (auto) | 33% (auto) | — | — |
| 3 | Larger model, 3-shot prompt | No training | 12% (auto) | 0% (auto) | — | — |
| 3 | Larger model + SFT | LoRA (16-bit base) | 10% (auto) | 0% (auto) | 3.60 GB | 1.8 min |
| 3 | Larger model + SFT | QLoRA (4-bit base) | 10% (auto) | 0% (auto) | 2.88 GB | 2.4 min |
| 3 | Larger model + SFT | QLoRA with Unsloth | not completed (see report) | — | — | — |
| 3 | Best model, Q4_K_M GGUF on a laptop | Local deployment | 12% (auto) | 0% (auto) | — | — |