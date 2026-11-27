"""Download a Hugging Face page-image dataset (columns "image" and "text") and export it for eval_pages.py.

Needs only pyarrow (no `datasets` package). Everything is written inside the workspace:

    <cache-dir>/<repo name>/<n>.parquet     the downloaded parquet file(s), kept so a rerun does not download again
    <out>/images/<row:05d>.<ext>            the ORIGINAL image bytes of each row (no re-encoding)
    <out>/gt.jsonl                          {"image": "images/00001.png", "text": "...", "row": 1}
    <out>/SOURCE.json                       repo, parquet file sizes and sha256, row count

Usage (from the workspace root):
    python -m source.service.export_hf_pages --repo swapnil7777/bangla-ocr-dataset \\
        --cache-dir source/data/hf_cache --out source/data/hf_pages
    python -m source.service.export_hf_pages --parquet FILE.parquet --out DIR      # offline: use a local parquet file

Safety: <out> must not exist (nothing is overwritten) and is written as <out>.partial first, renamed on success; a cached parquet whose size differs from the Hub's is an error,
never replaced silently. The download is a plain HTTPS GET of the Hub's converted-parquet file for config `default`,
split `train`.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

from source.utils.common import abs_path

USER_AGENT = {"User-Agent": "ocr-data-export/0.1"}
API = "https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}"


def _get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=USER_AGENT), timeout=60) as r:
        return json.load(r)


def download(url, dest):
    """Stream `url` to `dest`. An existing complete file is reused; a size mismatch is an error."""
    req = urllib.request.Request(url, headers=USER_AGENT)
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length") or 0)
        if dest.exists():
            if total and dest.stat().st_size != total:
                sys.exit(f"ERROR: {dest} exists with {dest.stat().st_size} bytes but the Hub reports {total}; "
                         "refusing to replace it. Move it away yourself and rerun.")
            print(f"reusing cached {dest} ({dest.stat().st_size} bytes)")
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")  # a leftover .part is this script's own unfinished download
        done, last = 0, 0
        with open(part, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if done - last >= 50 << 20:
                    print(f"  downloaded {done / 2**20:.0f} MiB" + (f" of {total / 2**20:.0f}" if total else ""), flush=True)
                    last = done
    if total and done != total:
        sys.exit(f"ERROR: download incomplete ({done} of {total} bytes); partial file kept as {part}")
    part.rename(dest)
    print(f"downloaded {dest} ({done} bytes)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def image_ext(data):
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    return None


def export(parquet_files, out, meta):
    """Write the export into <out>.partial and rename it to <out> only when every row succeeded."""
    if out.exists():
        sys.exit(f"ERROR: {out} already exists; refusing to touch it. Choose another --out or move it yourself.")
    final, out = out, out.with_name(out.name + ".partial")
    if out.exists():
        sys.exit(f"ERROR: {out} exists from an earlier failed run; inspect it and remove it yourself, then rerun.")
    (out / "images").mkdir(parents=True)
    row, counts = 0, {}
    with open(out / "gt.jsonl", "w", encoding="utf-8", newline="\n") as gt:
        for pf_path in parquet_files:
            pf = pq.ParquetFile(pf_path)
            names = pf.schema_arrow.names
            if "image" not in names or "text" not in names:
                sys.exit(f"ERROR: {pf_path} has columns {names}; need 'image' and 'text'")
            for batch in pf.iter_batches(batch_size=8, columns=["image", "text"]):
                for img, text in zip(batch.column("image").to_pylist(), batch.column("text").to_pylist()):
                    data = (img or {}).get("bytes")
                    if not data:
                        sys.exit(f"ERROR: row {row} has no image bytes (path-only image columns are not supported)")
                    ext = image_ext(data)
                    if ext is None:
                        sys.exit(f"ERROR: row {row}: unrecognised image format (first bytes {data[:8]!r})")
                    rel = f"images/{row:05d}{ext}"
                    (out / rel).write_bytes(data)
                    gt.write(json.dumps({"image": rel, "text": text if text is not None else "", "row": row},
                                        ensure_ascii=False) + "\n")
                    counts[ext] = counts.get(ext, 0) + 1
                    row += 1
    meta = dict(meta, rows=row, image_formats=counts)
    (out / "SOURCE.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    out.rename(final)
    print(f"exported {row} rows to {final} (image formats: {counts})")
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="swapnil7777/bangla-ocr-dataset")
    ap.add_argument("--config", default="default")
    ap.add_argument("--split", default="train")
    ap.add_argument("--cache-dir", default="source/data/hf_cache", help="where the parquet file is stored")
    ap.add_argument("--out", default="source/data/hf_pages", help="export folder (must not exist)")
    ap.add_argument("--parquet", action="append", default=None, help="use this local parquet file instead of downloading")
    args = ap.parse_args()
    out = abs_path(args.out)
    if out.exists():
        sys.exit(f"ERROR: {out} already exists; refusing to touch it.")
    if args.parquet:
        files = [abs_path(p) for p in args.parquet]
        for f in files:
            if not f.is_file():
                sys.exit(f"ERROR: {f} not found")
        meta = {"source": "local parquet"}
    else:
        urls = _get_json(API.format(repo=args.repo, config=args.config, split=args.split))
        print(f"{args.repo}: {len(urls)} parquet file(s) for {args.config}/{args.split}")
        cache = abs_path(args.cache_dir) / args.repo.split("/")[-1]
        files = []
        for n, url in enumerate(urls):
            dest = cache / f"{n}.parquet"
            download(url, dest)
            files.append(dest)
        meta = {"repo": args.repo, "config": args.config, "split": args.split}
    meta["parquet_files"] = [{"name": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)} for f in files]
    export(files, out, meta)


if __name__ == "__main__":
    main()
