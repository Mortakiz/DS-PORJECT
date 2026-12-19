"""Phase 3, Part C: merge adapter -> 16-bit model -> GGUF F16 -> Q4_K_M -> Modelfile -> (optional) upload.

  python merge_and_convert.py --adapter DS-PROJECT/team-lora --check 5
  python merge_and_convert.py --adapter outputs/adapters/lora --convert --upload
Always merges into the 16-bit base, even for the QLoRA adapter.
"""
import argparse, subprocess, sys
from pathlib import Path

from src.chat import SYSTEM_PROMPT
from src.config import load_cfg

MODELFILE = '''FROM ./{gguf}
TEMPLATE """{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
{think}"""
SYSTEM """{system}"""
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER temperature 0
'''


def write_modelfile(path, gguf_name, model_name):
    # Qwen3 with thinking OFF: the chat template ends the generation prompt with an empty think block.
    think = "<think>\n\n</think>\n\n" if "qwen3" in model_name.lower() else ""
    Path(path).write_text(MODELFILE.format(gguf=gguf_name, think=think, system=SYSTEM_PROMPT), encoding="utf-8")


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd))); subprocess.run(cmd, check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="local folder or HF repo id")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--merged_dir", default="outputs/merged")
    ap.add_argument("--gguf_dir", default="outputs/gguf")
    ap.add_argument("--llama_cpp", default="llama.cpp")
    ap.add_argument("--check", type=int, default=0, help="compare merged vs adapter answers on N test questions")
    ap.add_argument("--convert", action="store_true")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    if not (Path(a.merged_dir) / "config.json").exists():
        base = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=torch.float16)
        merged = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
        merged.save_pretrained(a.merged_dir); tok.save_pretrained(a.merged_dir)
        print("merged ->", a.merged_dir)

    if a.check:
        from score_phase3 import generate_hf, read_test
        rows = read_test(cfg["test_path"])[: a.check]
        qs = [r["question"] for r in rows]
        base = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=torch.float16, device_map={"": 0})
        ad = PeftModel.from_pretrained(base, a.adapter).eval()
        out_ad = generate_hf(ad, tok, cfg["model_name"], qs, cfg["max_new_tokens"])
        del ad, base; torch.cuda.empty_cache()
        mg = AutoModelForCausalLM.from_pretrained(a.merged_dir, dtype=torch.float16, device_map={"": 0}).eval()
        out_mg = generate_hf(mg, tok, cfg["model_name"], qs, cfg["max_new_tokens"])
        same = sum(x == y for x, y in zip(out_ad, out_mg))
        for q, x, y in zip(qs, out_ad, out_mg):
            print(("SAME " if x == y else "DIFF ") + q[:60], "\n   adapter:", x[:100], "\n   merged :", y[:100])
        print(f"\nidentical answers: {same}/{len(qs)}  (small fp16 rounding differences are normal)")

    if a.convert:
        gg = Path(a.gguf_dir); gg.mkdir(parents=True, exist_ok=True)
        f16, q4 = gg / "model-F16.gguf", gg / f"model-{cfg['gguf_quant']}.gguf"
        sh([sys.executable, f"{a.llama_cpp}/convert_hf_to_gguf.py", a.merged_dir, "--outfile", str(f16), "--outtype", "f16"])
        sh([f"{a.llama_cpp}/build/bin/llama-quantize", str(f16), str(q4), cfg["gguf_quant"]])
        write_modelfile(gg / "Modelfile", q4.name, cfg["model_name"])
        write_modelfile("Modelfile", q4.name, cfg["model_name"])
        print(f"F16 {f16.stat().st_size/1e9:.2f} GB | {cfg['gguf_quant']} {q4.stat().st_size/1e9:.2f} GB")
        if a.upload:
            from huggingface_hub import HfApi
            repo = f"{cfg['hf_org']}/{cfg['team']}-gguf"
            api = HfApi(); api.create_repo(repo, private=True, exist_ok=True)
            api.upload_file(path_or_fileobj=str(q4), path_in_repo=q4.name, repo_id=repo)
            api.upload_file(path_or_fileobj=str(gg / "Modelfile"), path_in_repo="Modelfile", repo_id=repo)
            print("uploaded ->", f"https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
