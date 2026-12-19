from pathlib import Path

MODEL_NAME = "Qwen/Qwen3-1.7B"
HF_ORG     = "DS-PROJECT"
TEAM       = "team"

SFT_JSON    = "data/sft_pairs.json"
TEST_CSV    = "tests/SEED-TEST-CSV.csv"
RESULTS_DIR = Path("results/phase3")
ADAPTER_DIR = Path("outputs/adapters")
MERGED_DIR  = Path("outputs/merged")
GGUF_DIR    = Path("outputs/gguf")

SEED           = 42
MAX_LENGTH     = 512
LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]
LR             = 2e-4
WARMUP_RATIO   = 0.10
BATCH          = 1
GRAD_ACCUM     = 4
EPOCHS         = 5
EVAL_STEPS     = 25
VAL_FRACTION   = 0.15
MAX_NEW_TOKENS = 50

GGUF_QUANT     = "Q4_K_M"
OLLAMA_NAME    = "team-model"
LLAMA_CPP_DIR  = "llama.cpp"
