#!/usr/bin/env python3
"""Run the exported detection + recognition models over a folder of images.

Writes, under --output:
    json/<image path>.json     one schema-1.0 JSON per image (boxes, text, confidence), see source/core/tools/schema/ocr_schema.py
    predictions.json           all images in one file (same per-image objects + the settings used)
    viz/<image path>.png       optional (--visualize): boxes, index numbers and, with --font, the recognized text

Run from the workspace root:
    python -m source.service.infer_pipeline --input path/to/test_images --output path/to/results
    python -m source.service.infer_pipeline --input imgs --output results --visualize --font /path/BengaliFont.ttf

Defaults: models are taken from <output_root>/det/inference and <output_root>/rec/inference (what source/adapters/paddleocr/export_model.sh writes).
The recognizer and detector run through the official `paddleocr` pipeline class (pip install paddleocr==3.7.0,
which needs PaddlePaddle). The PaddleOCR-specific code is limited to PaddleEngine below; any other OCR engine can
reuse run_pipeline() by supplying a callable `image_path -> [{"box", "text", "confidence"}]`.

Nothing is overwritten: if the output folder already holds results the script stops unless --overwrite is given.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image

from source.constants.ocr_constants import (
    DEFAULT_DET_MODEL_NAME,
    DEFAULT_REC_MODEL_NAME,
    IMAGE_EXTENSIONS,
)
from source.utils.common import DEFAULT_MASTER, abs_path, inference_dir, load_master
from source.core.tools.schema.ocr_schema import make_combined, make_item, make_record, write_json


class PaddleEngine:
    """Thin adapter over paddleocr.PaddleOCR using custom (fine-tuned, exported) det and rec models."""

    def __init__(self, det_dir, rec_dir, det_name, rec_name, device, det_params, rec_score_thresh):
        try:
            from paddleocr import PaddleOCR  # imported here so the rest of the module works without Paddle
        except ImportError as e:
            raise SystemExit("ERROR: the 'paddleocr' package is not installed (pip install paddleocr==3.7.0, "
                             "plus paddlepaddle-gpu). This script does not install anything.") from e
        # Document orientation, unwarping and text-line orientation are switched off: this pipeline evaluates
        # the fine-tuned det + rec models only, on already upright images.
        # det_params may also carry text_det_input_shape / text_rec_input_shape / text_recognition_batch_size; shapes
        # arrive as tuples (hashable, for the engine cache key) and PaddleOCR wants lists.
        det_params = {k: list(v) if isinstance(v, tuple) else v for k, v in det_params.items()}
        self.pipeline = PaddleOCR(
            text_detection_model_name=det_name,
            text_detection_model_dir=str(det_dir),
            text_recognition_model_name=rec_name,
            text_recognition_model_dir=str(rec_dir),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_rec_score_thresh=rec_score_thresh,  # 0.0 keeps every detected line
            device=device,
            **det_params,
        )

    def __call__(self, image_path):
        items = []
        for result in self.pipeline.predict(str(image_path)):
            data = result.json
            data = data.get("res", data)  # the documented printout nests everything under "res"
            polys, texts, scores = data["rec_polys"], data["rec_texts"], data["rec_scores"]
            for poly, text, score in zip(polys, texts, scores):
                items.append({"box": [[p[0], p[1]] for p in poly], "text": text, "confidence": score})
        return items


def list_images(root, recursive):
    root = Path(root)
    if root.is_file():
        return [root], root.parent
    pattern = "**/*" if recursive else "*"
    files = sorted(p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    return files, root


def check_output_free(out_dir, overwrite):
    existing = [out_dir / "predictions.json"] + ([out_dir / "json"] if (out_dir / "json").exists() else [])
    taken = [p for p in existing if p.exists() and (p.is_file() or any(p.iterdir()))]
    if taken and not overwrite:
        raise SystemExit(f"ERROR: {out_dir} already contains results ({', '.join(p.name for p in taken)}). "
                         "Choose another --output or pass --overwrite.")


def run_pipeline(engine, images, input_root, out_dir, engine_name, settings, visualize=False, font_path=None):
    """Run `engine` over `images`; write per-image JSON, predictions.json and optional visualizations.

    Returns (records, number_of_failed_images). A failing image is recorded with an "error" message and does
    not stop the run.
    """
    from source.utils.viz.ocr_viz import draw_items  # Pillow only; imported lazily

    records, failed = [], 0
    total = len(images)
    for n, path in enumerate(images, 1):
        rel = path.relative_to(input_root).as_posix()
        width = height = None
        items, error = [], None
        try:
            with Image.open(path) as im:
                width, height = im.size
            items = [make_item(it["box"], it["text"], it["confidence"]) for it in engine(path)]
        except Exception as e:  # one bad image must not stop the whole run
            error = f"{type(e).__name__}: {e}"
            failed += 1
        rec = make_record(rel, width, height, items, engine_name, error)
        records.append(rec)
        write_json(out_dir / "json" / f"{rel}.json", rec)
        if visualize and error is None:
            with Image.open(path) as im:
                canvas = draw_items(im, rec["items"], font_path=font_path)
            viz_path = out_dir / "viz" / f"{rel}.png"
            viz_path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(viz_path)
        print(f"[{n}/{total}] {rel}: " + (f"ERROR {error}" if error else f"{len(rec['items'])} lines"))
    write_json(out_dir / "predictions.json", make_combined(records, engine_name, settings))
    return records, failed


def parse_args(master):
    sd = master["det"]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="image file or folder of images")
    p.add_argument("--output", required=True, help="folder for json/, predictions.json and viz/")
    p.add_argument("--det-model-dir", default=str(inference_dir(master, "det")))
    p.add_argument("--rec-model-dir", default=str(inference_dir(master, "rec")))
    p.add_argument("--det-model-name", default=DEFAULT_DET_MODEL_NAME)
    p.add_argument("--rec-model-name", default=DEFAULT_REC_MODEL_NAME)
    p.add_argument("--device", default="gpu:0", help='e.g. "gpu:0" or "cpu"')
    p.add_argument("--limit-side-len", type=int, default=int(sd["eval_limit_side_len"]),
                   help="detector input size limit (default: same as the validation setting in cfg_train.yml)")
    p.add_argument("--limit-type", choices=["min", "max"], default=sd["eval_limit_type"])
    p.add_argument("--det-thresh", type=float, default=None, help="DB pixel threshold (library default if omitted)")
    p.add_argument("--det-box-thresh", type=float, default=None, help="DB box score threshold (library default if omitted)")
    p.add_argument("--unclip-ratio", type=float, default=None, help="DB box expansion ratio (library default if omitted)")
    p.add_argument("--rec-score-thresh", type=float, default=0.0, help="drop lines below this score (0.0 keeps all)")
    p.add_argument("--engine-name", default="paddleocr-finetuned", help="label stored in every JSON")
    p.add_argument("--no-recursive", action="store_true", help="do not look into sub-folders")
    p.add_argument("--max-images", type=int, default=None, help="process only the first N images (quick test)")
    p.add_argument("--visualize", action="store_true")
    p.add_argument("--font", default=None, help="TTF/OTF font with Bengali glyphs for the visualization text")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--config", default=str(DEFAULT_MASTER))
    return p.parse_args()


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_MASTER))
    master = load_master(pre.parse_known_args()[0].config)
    args = parse_args(master)

    in_path, out_dir = abs_path(args.input), abs_path(args.output)
    if not in_path.exists():
        raise SystemExit(f"ERROR: input not found: {in_path}")
    images, input_root = list_images(in_path, recursive=not args.no_recursive)
    if args.max_images:
        images = images[: args.max_images]
    if not images:
        raise SystemExit(f"ERROR: no images ({', '.join(IMAGE_EXTENSIONS)}) found in {in_path}")
    check_output_free(out_dir, args.overwrite)
    for label, d in (("detection", args.det_model_dir), ("recognition", args.rec_model_dir)):
        if not (Path(d) / "inference.yml").exists():
            raise SystemExit(f"ERROR: no exported {label} model at {d} (inference.yml missing). Run source/adapters/paddleocr/export_model.sh first.")

    det_params = {"text_det_limit_side_len": args.limit_side_len, "text_det_limit_type": args.limit_type}
    for key, value in (("text_det_thresh", args.det_thresh), ("text_det_box_thresh", args.det_box_thresh),
                       ("text_det_unclip_ratio", args.unclip_ratio)):
        if value is not None:
            det_params[key] = value
    settings = {"det_model_dir": str(args.det_model_dir), "rec_model_dir": str(args.rec_model_dir),
                "device": args.device, "rec_score_thresh": args.rec_score_thresh, **det_params}

    engine = PaddleEngine(args.det_model_dir, args.rec_model_dir, args.det_model_name, args.rec_model_name,
                          args.device, det_params, args.rec_score_thresh)
    records, failed = run_pipeline(engine, images, input_root, out_dir, args.engine_name, settings,
                                   visualize=args.visualize, font_path=args.font)
    print(f"done: {len(records)} images, {failed} failed -> {out_dir / 'predictions.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
