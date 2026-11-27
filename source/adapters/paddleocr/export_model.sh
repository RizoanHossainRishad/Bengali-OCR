#!/usr/bin/env bash
# Export a trained checkpoint to PaddleOCR inference format using the repo's tools/export_model.py.
#
# Usage:
#   ./source/adapters/paddleocr/export_model.sh <det|rec> [best|latest|<checkpoint-prefix>] [run-name]   (from the workspace root)
#
#   best     -> <output_root>/<run-name>/best_accuracy        (default)
#   latest   -> <output_root>/<run-name>/latest
#   <prefix> -> any path to a checkpoint WITHOUT the ".pdparams" suffix
#   run-name -> output sub-folder used at training time (default: the stage name)
#
# Result: <output_root>/<run-name>/inference/  (model files + inference.yml); output_root is source/models by default
# PaddleOCR checkout: PADDLEOCR_DIR if set, else source/service/PaddleOCR (tag v3.7.0). Needs the rendered config that
# train.py wrote next to the checkpoints. Nothing is overwritten: an existing target folder aborts the export.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="${PYTHON:-python3}"
STAGE="${1:-}"
WHICH="${2:-best}"
RUN="${3:-$STAGE}"

if [ "$STAGE" != "det" ] && [ "$STAGE" != "rec" ]; then
  sed -n '2,13p' "$0"; exit 2
fi
PADDLEOCR_DIR="${PADDLEOCR_DIR:-$ROOT/source/service/PaddleOCR}"
[ -f "$PADDLEOCR_DIR/tools/export_model.py" ] || { echo "ERROR: $PADDLEOCR_DIR/tools/export_model.py not found" >&2; exit 1; }

OUT_ROOT="$("$PY" - "$ROOT" <<'EOF'
import sys
from pathlib import Path
import yaml
root = Path(sys.argv[1])
m = yaml.safe_load(open(root / "source" / "config" / "cfg_train.yml", encoding="utf-8"))
p = Path(m["paths"]["output_root"]).expanduser()
print(p if p.is_absolute() else (root / p).resolve())
EOF
)"

RUN_DIR="$OUT_ROOT/$RUN"
CFG="$RUN_DIR/rendered_config.yml"
case "$WHICH" in
  best)   CKPT="$RUN_DIR/best_accuracy" ;;
  latest) CKPT="$RUN_DIR/latest" ;;
  *)      CKPT="${WHICH%.pdparams}" ;;
esac
TARGET="$RUN_DIR/inference"

[ -f "$CFG" ] || { echo "ERROR: $CFG not found (run train.py for this stage first)" >&2; exit 1; }
[ -f "$CKPT.pdparams" ] || { echo "ERROR: checkpoint $CKPT.pdparams not found" >&2; exit 1; }
if [ -e "$TARGET" ] && [ -n "$(ls -A "$TARGET" 2>/dev/null)" ]; then
  echo "ERROR: $TARGET already exists and is not empty; move it or choose another run-name." >&2; exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
echo "exporting $CKPT -> $TARGET"
cd "$PADDLEOCR_DIR"
"$PY" tools/export_model.py -c "$CFG" \
  -o Global.pretrained_model="$CKPT" Global.checkpoints=null Global.save_inference_dir="$TARGET"
echo "done: $TARGET"
ls -la "$TARGET"
