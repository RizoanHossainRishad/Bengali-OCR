#!/usr/bin/env bash
# Environment check for PaddleOCR training. READ-ONLY: it never installs, upgrades or downloads anything.
#
# Usage:
#   ./source/adapters/paddleocr/setup_check.sh [--paddleocr-dir DIR] [--skip-run-check]   (run from the workspace root)
#
# Environment variables:
#   PYTHON          python executable to test (default: python3)
#   PADDLEOCR_DIR   PaddleOCR checkout (the folder that contains tools/train.py); default source/service/PaddleOCR (tag v3.7.0)
#
# Exit code: 0 if no FAIL line was printed, 1 otherwise. WARN lines do not fail the check.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${PYTHON:-python3}"
OCR_DIR="${PADDLEOCR_DIR:-$ROOT/source/service/PaddleOCR}"
RUN_CHECK=1
RECOMMENDED_TAG="v3.7.0"

while [ $# -gt 0 ]; do
  case "$1" in
    --paddleocr-dir)
      [ $# -ge 2 ] && [ -n "$2" ] || { echo "ERROR: --paddleocr-dir needs a directory argument" >&2; exit 2; }
      OCR_DIR="$2"; shift 2 ;;
    --skip-run-check) RUN_CHECK=0; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

FAILS=0
ok()   { printf '[ OK ] %s\n' "$*"; }
warn() { printf '[WARN] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*"; FAILS=$((FAILS + 1)); }

echo "== GPU =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,driver_version --format=csv,noheader | while IFS= read -r line; do ok "GPU $line"; done
else
  fail "nvidia-smi not found (NVIDIA driver missing?)"
fi

echo "== Python =="
if command -v "$PY" >/dev/null 2>&1; then
  ok "$("$PY" --version 2>&1) at $(command -v "$PY")"
else
  fail "python executable not found: $PY"
  exit 1
fi

echo "== PaddlePaddle =="
if "$PY" -c "import paddle" >/dev/null 2>&1; then
  ok "paddle $("$PY" -c 'import paddle; print(paddle.__version__)')"
  if "$PY" -c "import paddle,sys; sys.exit(0 if paddle.is_compiled_with_cuda() else 1)" 2>/dev/null; then
    ok "paddle is compiled with CUDA (cuda $("$PY" -c 'import paddle; print(paddle.version.cuda())' 2>/dev/null))"
  else
    fail "paddle is the CPU build; install paddlepaddle-gpu (see requirements-train.txt)"
  fi
  if [ "$RUN_CHECK" -eq 1 ]; then
    if "$PY" -c "import paddle; paddle.utils.run_check()" >/tmp/paddle_run_check.$$ 2>&1; then
      ok "paddle.utils.run_check() passed: $(tail -n 1 /tmp/paddle_run_check.$$)"
    else
      fail "paddle.utils.run_check() failed; last lines:"; tail -n 5 /tmp/paddle_run_check.$$ | sed 's/^/        /'
    fi
    rm -f /tmp/paddle_run_check.$$
  else
    warn "paddle.utils.run_check() skipped"
  fi
else
  fail "paddle is not importable in $PY (install paddlepaddle-gpu; not done by this script)"
fi

echo "== PaddleOCR source =="
if [ -z "$OCR_DIR" ]; then
  fail "PaddleOCR directory not set (use --paddleocr-dir or PADDLEOCR_DIR). Recommended tag: $RECOMMENDED_TAG"
elif [ ! -f "$OCR_DIR/tools/train.py" ]; then
  fail "$OCR_DIR/tools/train.py not found"
else
  ok "tools/train.py found in $OCR_DIR"
  if [ -e "$OCR_DIR/.git" ]; then
    ver="$(git -C "$OCR_DIR" describe --tags --match 'v[0-9]*' --always 2>/dev/null || echo unknown)"
    if [ "$ver" = "$RECOMMENDED_TAG" ]; then ok "PaddleOCR version $ver"; else warn "PaddleOCR version is '$ver'; this workflow was written against $RECOMMENDED_TAG"; fi
  else
    # No .git: git would walk up and describe the parent project instead, so do not ask it.
    warn "PaddleOCR checkout has no .git; version $RECOMMENDED_TAG is pinned, not verified"
  fi
  for f in configs/det/PP-OCRv5/PP-OCRv5_mobile_det.yml configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml tools/eval.py tools/export_model.py; do
    [ -f "$OCR_DIR/$f" ] && ok "$f" || fail "missing $f"
  done
fi

echo "== Python packages used by tools/train.py and this workflow =="
for mod in yaml:pyyaml PIL:Pillow cv2:opencv-python numpy:numpy shapely:shapely pyclipper:pyclipper skimage:scikit-image lmdb:lmdb rapidfuzz:rapidfuzz albumentations:albumentations tqdm:tqdm; do
  m="${mod%%:*}"; pkg="${mod##*:}"
  if "$PY" -c "import $m" >/dev/null 2>&1; then ok "$pkg"; else fail "$pkg is not importable (module '$m')"; fi
done

echo "== paddleocr pip package (only needed by source/service/infer_pipeline.py) =="
if "$PY" -c "import paddleocr" >/dev/null 2>&1; then ok "paddleocr $("$PY" -c 'import paddleocr; print(paddleocr.__version__)' 2>/dev/null)"; else warn "paddleocr is not importable (needed for inference only; recommended: pip install paddleocr==3.7.0)"; fi

echo "== Workspace =="
cd "$ROOT" || exit 1
for f in source/config/cfg_train.yml source/config/cfg_det.yml source/config/cfg_rec.yml source/service/train.py source/service/check_data.py source/utils/config/render_config.py; do
  [ -f "$f" ] && ok "$f" || fail "missing $f"
done
# Label files and dictionary are read from cfg_train.yml; they are expected to be missing until the data is ready.
"$PY" - <<'EOF'
import sys
from pathlib import Path
import yaml
m = yaml.safe_load(open("source/config/cfg_train.yml", encoding="utf-8"))
root = Path(".").resolve()
def p(x):
    x = Path(x).expanduser()
    return x if x.is_absolute() else root / x
items = [("det train labels", p(f)) for f in m["det"]["train_labels"]] + [("det val labels", p(f)) for f in m["det"]["val_labels"]]
items += [("rec train labels", p(f)) for f in m["rec"]["train_labels"]] + [("rec val labels", p(f)) for f in m["rec"]["val_labels"]]
items += [("rec dictionary", p(m["rec"]["dict_path"]))]
for name, path in items:
    print(("[ OK ] " if path.exists() else "[WARN] ") + f"{name}: {path}" + ("" if path.exists() else "  (not found yet)"))
import shutil
out = p(m["paths"]["output_root"])
probe = out
while not probe.exists():
    probe = probe.parent
free = shutil.disk_usage(probe).free / 2**30
print(("[ OK ] " if free > 20 else "[WARN] ") + f"free disk where output goes ({probe}): {free:.1f} GiB")
EOF

echo
if [ "$FAILS" -eq 0 ]; then echo "RESULT: no FAIL items."; exit 0; else echo "RESULT: $FAILS FAIL item(s)."; exit 1; fi
