## Phase 3: LoRA, QLoRA, Unsloth and local deployment

Model: **Qwen/Qwen3-1.7B** (thinking mode off). Chosen because the project is Arabic (see "Model choice" in the report).
All settings live in `config.yaml` under `phase3:`. HF org: `DS-PROJECT` (private).

### New files
| File | Purpose |
|---|---|
| `train_lora.py` | LoRA (16-bit base) and QLoRA (`--load_in_4bit`); the only difference between the two runs |
| `train_unsloth.py` | the QLoRA run again with Unsloth |
| `estimate_memory.py` | memory estimate to write down *before* training |
| `merge_and_convert.py` | merge adapter into the 16-bit base, check it, make Q4_K_M GGUF + Modelfile, upload |
| `scripts_build_llamacpp.sh` | builds llama.cpp (needed once, for the converter and `llama-quantize`) |
| `score.py` (+ `score_phase3.py`) | no args = your Phase 2 scorer unchanged; with args scores any Phase 3 model on the 30 questions (HF model, adapter, or a local Ollama/LM Studio API) |
| `make_scoreboard.py` | writes `SCOREBOARD.md`, `results/phase3/cost_table.md`, `loss_curves.png` |
| `compare_runs.py` | error-analysis sheets; lists answers that differ between two models |
| `src/` | `chat.py` (one place that builds prompts), `data.py` (messages format + leakage filter), `training_common.py` |
| `data/refusal_pairs.json` | optional extra refusal examples (`add_refusals: true`) |
| `notebooks/phase3_colab.ipynb` | the whole run, in order, for a free T4 |

### Reproduce (Colab T4)
Open `notebooks/phase3_colab.ipynb` and run it top to bottom. Order: data check -> memory estimate -> zero/3-shot
baselines -> 60-step smoke tests -> LoRA -> QLoRA -> Unsloth (fresh runtime) -> scoring -> merge + GGUF -> `make_scoreboard.py`.

### Design decisions (so the comparison is fair)
- **Same everything except 4-bit loading** for LoRA vs QLoRA: seed 42, same data/split, same adapter init, same optimizer
  (`adamw_torch`), same gradient checkpointing. We do *not* call `prepare_model_for_kbit_training` because it upcasts
  embeddings to fp32, which would add a second difference besides 4-bit.
- **Loss on answers only:** examples are built from the model's own chat template; prompt tokens get label -100
  (`src/chat.py::encode_example`). The training scripts print the exact tokens the loss covers.
- **Leakage filter:** SFT pairs whose question matches a test question (similarity >= 0.9) are removed before training
  (`results/phase3/leakage_report.csv`). Validation split is by *unique question*, never by repeated copy.
- **Unsloth** runs with LoRA dropout 0.05 like the other runs. Its fastest path needs dropout 0 (`--dropout 0`); report that
  as an extra row, not as the main comparison. Unsloth also loads its own 4-bit weights, which differ slightly from plain NF4.
- **Best checkpoint** = lowest validation loss (`load_best_model_at_end`).
- **fp16 on T4.** If Qwen3 gives `nan` loss in fp16 during the smoke test, switch `model_name` to `HuggingFaceTB/SmolLM2-1.7B-Instruct`
  (its Arabic is weaker) and say so in the report.

### Local deployment
1. `python merge_and_convert.py --adapter outputs/adapters/<best> --check 5 --convert --upload` (Colab)
2. Download `model-Q4_K_M.gguf` and `Modelfile` to the laptop, same folder.
3. Ollama: `ollama create team-model -f Modelfile` then `ollama run team-model --verbose` (prints tokens/second).
4. LM Studio: `lms import model-Q4_K_M.gguf`; in *My Models* check the prompt template is ChatML with the empty
   `<think></think>` block (see `Modelfile`); start the server in the *Developer* tab.
5. Score through the API (same temperature 0 and max length):
   `python score.py --name gguf --backend api --base_url http://localhost:11434/v1 --model team-model`
   (LM Studio: port 1234 and the model name shown in the Developer tab).
If the model rambles or never stops, the template or the stop token is the cause (the Modelfile stops on `<|im_end|>`).
No GPU is needed: a 1.7B Q4_K_M file runs on the CPU.

### Grading answers
`score_phase3.py` writes an `auto_score` *suggestion*. Two graders fill `grader1` and `grader2` (1 / 0.5 / 0), discuss
differences, and put the agreed value in `final`. `make_scoreboard.py` uses `final` and reports agreement; rows without
it are marked `(auto)`.

### Training data (changed from Phase 2 - please read)
- `src/plan_parser.py` turns `data/cpt/train.txt` + `val.txt` (the study-plan text, in that order) into `data/course_table.json/.csv`
  (96 courses; 31 with prerequisites; the credit-hours column is empty in the extracted text, so hours are not available).
- `verify_facts.py` checks the Phase 2 SFT facts against that table: **7 of the 15 courses were wrong** (`results/phase3/sft_fact_check.csv`).
- The Phase 2 file also had only 30 unique pairs (300 strings = each repeated 10 times) and half of them asked about courses
  that the test set asks about. So Phase 3 trains on **new pairs generated from the plan** (`src/build_sft_from_plan.py`,
  ~630 unique pairs: prerequisite, course code, mandatory/elective, "can I take A and B together", relation type, reverse lookup;
  several Arabic/English templates per fact). `data/sft_pairs.json` is kept unchanged for Phase 2 reproducibility.
- **Strict split:** the 20 courses that the 30 test questions ask about are left out of training entirely (`TESTED` in the generator),
  and `src.data` filters any remaining question that matches a test question. The test set therefore measures generalisation to
  courses the model has not seen; a closed-book model cannot know those facts, so expect low fact accuracy and report it honestly.
  Alternative (`--tested other_intents`): include facts about tested courses only through non-test question types, and label the
  resulting errors/successes as memorization in the error analysis. Decide as a team and state it in the report.
- `docs/test_set_check.csv` lists test questions whose expected answers disagree with the plan text. The questions stay unchanged.
