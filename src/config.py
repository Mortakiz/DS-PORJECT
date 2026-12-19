"""Load config.yaml and expose Phase 3 keys at the top level with the names
the Phase 3 scripts expect."""
import yaml

_ALIAS = {
    # phase3-block name -> name used by train_lora.py / train_unsloth.py / merge_and_convert.py
    "per_device_batch_size": "per_device_train_batch_size",
    "grad_accum": "gradient_accumulation_steps",
    "epochs": "num_train_epochs",
    "sft_path": "sft_path",
    "test_path": "test_path",
}


def load_cfg(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    p3 = raw.pop("phase3", {}) or {}
    for k, v in p3.items():
        raw[_ALIAS.get(k, k)] = v

    # Phase 2 path aliases so old scripts keep working
    raw.setdefault("sft_path", raw.get("sft_data_file"))
    raw.setdefault("test_path", raw.get("test_data_file"))

    # Required Phase 3 keys — fail fast if missing
    for k in ("model_name", "seed", "lora_r", "lora_alpha", "lora_dropout",
              "learning_rate", "max_length", "sft_path", "test_path",
              "hf_org", "team", "gguf_quant", "max_new_tokens"):
        if k not in raw:
            raise KeyError(f"config.yaml missing required key: {k}")

    return raw