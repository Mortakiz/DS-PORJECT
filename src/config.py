"""Load Phase 3 settings from config.yaml (section `phase3`)."""
from pathlib import Path
import yaml


def _find(p):
    p = Path(p)
    for c in (p, Path("tests") / p.name, Path(p.name)):
        if c.exists():
            return str(c)
    return str(p)


def load_cfg(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    c = cfg["phase3"] if "phase3" in cfg else cfg
    c["test_path"] = _find(c["test_path"])
    c["sft_path"] = _find(c["sft_path"])
    return c
