"""Small helpers shared by the scripts in source/service, source/adapters and source/utils."""
import math
import subprocess
from pathlib import Path

import yaml

# <workspace>/source/utils/common.py -> workspace root is two levels above "source"
ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "source" / "config"
DEFAULT_MASTER = CONFIG_DIR / "cfg_train.yml"
# PaddleOCR v3.7.0 checkout, git-ignored; PADDLEOCR_DIR, --paddleocr-dir or paths.paddleocr_dir override it
DEFAULT_PADDLEOCR_DIR = ROOT / "source" / "service" / "PaddleOCR"


def abs_path(p):
    """Resolve a workspace-relative path to an absolute one (absolute paths pass through)."""
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_master(path=None):
    return load_yaml(path or DEFAULT_MASTER)


def output_root(master):
    """Per-run checkpoints: <output_root>/<run>/ (and that run's exported model in <output_root>/<run>/inference/)."""
    return abs_path(master["paths"]["output_root"])


def reports_root(master):
    """Everything that is not a checkpoint: data checks, evaluations, probe logs, pictures, self-test work folders."""
    return abs_path(master["paths"].get("reports_root", "reports"))


def pretrained_dir(master):
    """Downloaded or hand-placed official weights and inference models."""
    return abs_path(master["paths"].get("pretrained_dir", "source/models/pretrained"))


def inference_dir(master, run):
    return output_root(master) / run / "inference"


# --------------------------------------------------------------------------- GPU
def gpu_memory_mib(gpu):
    """(used, total) MiB of one GPU via nvidia-smi, or (None, None) if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        used, total = [int(x) for x in out.stdout.strip().split(",")]
        return used, total
    except Exception:
        return None, None


def gpu_snapshot(gpu):
    """One informational line: index, name, used/total MiB. Never raises."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", str(gpu), "--query-gpu=index,name,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
        if out.returncode != 0:
            return f"nvidia-smi failed: {out.stderr.strip() or out.returncode}"
        idx, name, used, total = [x.strip() for x in out.stdout.strip().split(",")]
        return f"GPU {idx} {name}: {used} / {total} MiB used"
    except FileNotFoundError:
        return "nvidia-smi not found"
    except Exception as e:  # snapshot is informational only
        return f"nvidia-smi error: {e}"


# --------------------------------------------------------------------------- statistics
def pct(values, q):
    if not values:
        return float("nan")
    s = sorted(values)
    k = min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))
    return s[k]


def describe(values, qs=(50, 90, 95, 99, 100)):
    return "  ".join(f"p{q}={pct(values, q):g}" for q in qs) if values else "(no data)"
