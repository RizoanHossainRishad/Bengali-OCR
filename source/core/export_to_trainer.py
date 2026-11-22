"""Copy one finished synthetic run into the training project's data folder, with checksums. Never overwrites.

A run lives in source/output/<run>/ (images, label files, manifest.json). It is copied to
<trainer data>/<label_prefix>/<run>/ where label_prefix comes from the manifest (default "synthetic"), so the image paths that
are already written inside the label files resolve relative to the trainer's data_dir without being rewritten.

Checks before anything is copied (any failure aborts with nothing written):
  - manifest.json exists and is a supported schema
  - the label files named in the manifest exist and match their recorded SHA-256
  - every image path in the label files points to a file of the run
  - the destination folder does not exist
The copy goes to "<dest>.partial" first and is renamed only after every file was re-read and its SHA-256 compared with the
source. The result holds export_checksums.sha256 (sha256sum format) for all copied files.

    python -m source.core.export_to_trainer --run synth_v1 [--trainer-data ../Paddle_OCR/source/data]
    python -m source.core.export_to_trainer --run-dir source/output/synth_v1 --trainer-data D:/somewhere/data
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from source.constants.ocr_constants import MANIFEST_NAME, MANIFEST_SCHEMA
from source.utils.common import abs_path

CHECKSUM_FILE = "export_checksums.sha256"
DEFAULT_TRAINER_DATA = "../Paddle_OCR/source/data"


class ExportError(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(run_dir):
    path = run_dir / MANIFEST_NAME
    if not path.exists():
        raise ExportError(f"{path} not found: not a finished run (or generated before manifests existed)")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ExportError(f"unsupported manifest schema {manifest.get('schema')!r} (this exporter reads {MANIFEST_SCHEMA})")
    return manifest


def verify_run(run_dir, manifest):
    """Raises ExportError unless the label files match the manifest and every referenced image exists."""
    labels = manifest.get("label_files_sha256") or {}
    if not labels:
        raise ExportError("the manifest lists no label files")
    prefix = manifest.get("label_prefix", "")
    root_in_labels = f"{prefix}/{manifest['run']}" if prefix else manifest["run"]
    for name, recorded in labels.items():
        path = run_dir / name
        if not path.exists():
            raise ExportError(f"label file {name} is listed in the manifest but missing")
        if sha256_file(path) != recorded:
            raise ExportError(f"label file {name} does not match the checksum in the manifest (edited after generation?)")
        for line in path.read_text(encoding="utf-8").splitlines():
            rel = line.split("\t", 1)[0]
            if not rel.startswith(root_in_labels + "/"):
                raise ExportError(f"{name}: image path {rel!r} does not start with {root_in_labels!r}")
            if not (run_dir / rel[len(root_in_labels) + 1:]).is_file():
                raise ExportError(f"{name}: image {rel!r} is missing from the run folder")


def export(run_dir, trainer_data):
    run_dir, trainer_data = Path(run_dir), Path(trainer_data)
    manifest = load_manifest(run_dir)
    verify_run(run_dir, manifest)
    prefix = manifest.get("label_prefix", "")
    dest = trainer_data / prefix / manifest["run"] if prefix else trainer_data / manifest["run"]
    if dest.exists():
        raise ExportError(f"{dest} already exists; nothing is overwritten (remove it yourself or export under another run name)")
    partial = dest.with_name(dest.name + ".partial")
    if partial.exists():
        raise ExportError(f"{partial} is left over from an interrupted export; remove it yourself and retry")
    files = sorted(p for p in run_dir.rglob("*") if p.is_file())
    partial.parent.mkdir(parents=True, exist_ok=True)
    sums = []
    try:
        for src in files:
            rel = src.relative_to(run_dir).as_posix()
            target = partial / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            digest = sha256_file(src)
            if sha256_file(target) != digest:
                raise ExportError(f"copy of {rel} does not match its source")
            sums.append((digest, rel))
        (partial / CHECKSUM_FILE).write_text("".join(f"{d}  {rel}\n" for d, rel in sums), encoding="utf-8", newline="\n")
        partial.rename(dest)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)  # only our own half-written copy
        raise
    return dest, len(sums), manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="run name under source/output/")
    g.add_argument("--run-dir", help="path of a run folder")
    ap.add_argument("--trainer-data", default=DEFAULT_TRAINER_DATA, help=f"the trainer's data folder (default {DEFAULT_TRAINER_DATA})")
    args = ap.parse_args()
    run_dir = abs_path(args.run_dir) if args.run_dir else abs_path("source/output") / args.run
    try:
        dest, n, manifest = export(run_dir, abs_path(args.trainer_data))
    except ExportError as e:
        sys.exit(f"ERROR: {e}")
    print(f"exported {n} files to {dest}")
    print(f"manifest: normalization={manifest['normalization']} unit={manifest['unit']} punct={manifest['punct']} seed={manifest['seed']}")
    print("Add to the trainer's source/config/cfg_train.yml (train_ratios must be <= 1.0 per file):")
    prefix = manifest.get("label_prefix", "")
    base = f"source/data/{prefix + '/' if prefix else ''}{manifest['run']}"
    for name in sorted(manifest["label_files_sha256"]):
        print(f"  {base}/{name}")


if __name__ == "__main__":
    main()
