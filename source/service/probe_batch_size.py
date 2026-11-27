#!/usr/bin/env python3
"""Find the largest batch size that trains without running out of GPU memory.

For each candidate batch size it runs `python -m source.service.train --stage <s> --smoke --batch-size <n>` (a few dozen
iterations on a subset of YOUR data, including one evaluation pass) and classifies the result:

    OK        exit code 0 and training iterations were logged
    OOM       non-zero exit and the output mentions an out-of-memory error  -> stop probing
    ERROR     any other failure (missing data, bad config, ...)             -> stop, shows the log tail

Run it on the machine you will train on. Real label files must exist (run source.service.check_data first).

    python -m source.service.probe_batch_size --stage rec          # run from the workspace root
    python -m source.service.probe_batch_size --stage det --candidates 2 4 8 12 16
    python -m source.service.probe_batch_size --stage rec --vram-budget-mib 7000   # pretend the card has ~7 GB

Caveats (read before trusting the number)
  * The GPU memory shown is what the process RESERVED (the Paddle allocator caches blocks), so it overstates
    what is strictly needed. An OOM is the reliable signal; the peak column is only a guide.
  * --vram-budget-mib lets you rehearse an 8 GB card on a bigger GPU: a candidate whose peak exceeds the
    budget counts as "too big". Because of the caching effect it errs on the safe side.
  * Recognition memory depends on image_width and max_text_length too; rerun after changing them.
  * Batch size is the only thing varied. AMP follows cfg_train.yml unless you pass --amp / --no-amp.
"""
import argparse
import re
import subprocess
import sys
import threading
import time

from source.constants.ocr_constants import OOM_REGEX, PROBE_CANDIDATES, TRAIN_LOG_MARKER
from source.utils.common import DEFAULT_MASTER, ROOT, gpu_memory_mib, load_master, reports_root

OOM_PATTERN = re.compile(OOM_REGEX, re.IGNORECASE)


class PeakSampler(threading.Thread):
    """Samples GPU memory every 0.5 s while the child process runs."""

    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu = gpu
        self.peak = 0
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            used, _ = gpu_memory_mib(self.gpu)
            if used is not None:
                self.peak = max(self.peak, used)
            time.sleep(0.5)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=3)


def probe_one(args, stage, bs, gpu, log_dir):
    runner = [sys.executable, str(args.train_script)] if args.train_script else [sys.executable, "-m", "source.service.train"]
    cmd = runner + ["--stage", stage, "--smoke", "--batch-size", str(bs),
                    "--smoke-samples", str(bs * args.samples_per_batch), "--run-name", f"probe_{stage}",
                    "--pretrained", "none", "--config", args.config,
                    "--opt", "Global.print_batch_step=1"]
    if args.paddleocr_dir:
        cmd += ["--paddleocr-dir", args.paddleocr_dir]
    if args.amp is not None:
        cmd += ["--amp" if args.amp else "--no-amp"]
    baseline, _ = gpu_memory_mib(gpu)
    sampler = PeakSampler(gpu)
    sampler.start()
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", cwd=str(ROOT))
    sampler.stop()
    output = proc.stdout + "\n" + proc.stderr
    log_path = log_dir / f"probe_{stage}_bs{bs}.log"
    log_path.write_text(output, encoding="utf-8")
    peak = max(0, sampler.peak - (baseline or 0)) if baseline is not None else None
    trained = TRAIN_LOG_MARKER in output
    if proc.returncode == 0 and trained:
        status = "OK"
    elif proc.returncode != 0 and OOM_PATTERN.search(output):
        status = "OOM"
    elif proc.returncode == 0:
        status = "ERROR"  # exited cleanly but never logged a training step
    else:
        status = "ERROR"
    return status, peak, time.time() - t0, log_path, output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["det", "rec"], required=True)
    ap.add_argument("--config", default=str(DEFAULT_MASTER))
    ap.add_argument("--candidates", type=int, nargs="+", default=None, help="batch sizes to try, ascending")
    ap.add_argument("--vram-budget-mib", type=int, default=None, help="treat a peak above this as too large")
    ap.add_argument("--samples-per-batch", type=int, default=6, help="smoke subset = batch * this (>= iterations per epoch)")
    ap.add_argument("--paddleocr-dir", default=None)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--train-script", default=None, help=argparse.SUPPRESS)  # test hook: run this script instead of source.service.train
    args = ap.parse_args()

    master = load_master(args.config)
    gpu = master["runtime"]["gpu"]
    log_dir = reports_root(master) / "probe_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    used, total = gpu_memory_mib(gpu)
    print(f"GPU {gpu}: {used} / {total} MiB used before probing")
    if total and total > 12000 and args.vram_budget_mib is None:
        print(f"WARNING: this GPU has {total} MiB. Results will NOT transfer to an 8 GB card. "
              "Run on the target machine, or pass --vram-budget-mib 7000 to rehearse the smaller card.")

    candidates = sorted(args.candidates or PROBE_CANDIDATES[args.stage])
    results = []
    print(f"\n{'batch':>6} {'status':>7} {'peak MiB':>9} {'seconds':>8}  log")
    for bs in candidates:
        status, peak, secs, log_path, output = probe_one(args, args.stage, bs, gpu, log_dir)
        over_budget = args.vram_budget_mib is not None and peak is not None and peak > args.vram_budget_mib
        shown = "OVER" if (status == "OK" and over_budget) else status
        print(f"{bs:>6} {shown:>7} {peak if peak is not None else 'n/a':>9} {secs:>8.0f}  {log_path}")
        if status == "ERROR":
            print("\nProbe stopped: the run failed for a reason other than out-of-memory. Last log lines:")
            print("\n".join("    " + l for l in output.strip().splitlines()[-15:]))
            return 2
        results.append((bs, status, peak, over_budget))
        if status == "OOM" or over_budget:
            break

    fitting = [bs for bs, st, _, over in results if st == "OK" and not over]
    if not fitting:
        print("\nNo candidate fit. Try smaller values with --candidates (e.g. 1 2 4), a smaller "
              "image_width / train_crop_size, or AMP (rec).")
        return 1
    largest = max(fitting)
    hit_limit = results[-1][1] == "OK" and not results[-1][3]
    safe = max(1, int(largest * 0.8))
    print(f"\nlargest batch that fit: {largest}" + (" (the largest candidate: nothing failed, so the true limit may be higher)" if hit_limit else ""))
    print(f"recommended batch_size for cfg_train.yml ({args.stage}.batch_size): {safe}  (80% of the largest, leaves headroom "
          "for longer lines, evaluation and fragmentation)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
