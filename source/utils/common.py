"""Small helpers shared by the scripts in source/core."""
import math
from pathlib import Path

import yaml

# <workspace>/source/utils/common.py -> workspace root is two levels above "source"
ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "source" / "config"
DEFAULT_MASTER = CONFIG_DIR / "cfg_synth.yml"


def abs_path(p):
    """Resolve a workspace-relative path to an absolute one (absolute paths pass through)."""
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_master(path=None):
    return load_yaml(path or DEFAULT_MASTER)


def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    k = min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))
    return s[k]


def describe(values, qs=(50, 90, 95, 99, 100)):
    return "  ".join(f"p{q}={pct(values, q):g}" for q in qs) if values else "(no data)"
