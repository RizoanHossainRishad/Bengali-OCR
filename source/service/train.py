#!/usr/bin/env python3
"""Single CLI wrapper around PaddleOCR's tools/train.py for Bengali + English OCR.

What it does
  1. Reads source/config/cfg_train.yml and the PaddleOCR stage template.
  2. Renders a complete PaddleOCR config into <output_root>/<run>/rendered_config.yml.
     Rendering happens in Python because `-o key=value` cannot edit items inside the
     `transforms` lists (image shapes, crop sizes, ...).
  3. Runs `python <paddleocr_dir>/tools/train.py -c <rendered config> [-o extra overrides]`.
     PaddleOCR source is never modified.

Run from the workspace root (the folder that contains `source/`):
  python -m source.service.train --stage rec --smoke     # tiny dry run on a subset of the real data
  python -m source.service.train --stage rec             # full run
  python -m source.service.train --stage rec --resume    # continue from <output_root>/rec/latest
  python -m source.service.train --stage rec --dry-run   # only render the config, run nothing
"""
import argparse
import os
import subprocess
import sys
import time
from importlib.util import find_spec
from pathlib import Path

import yaml

from source.constants.ocr_constants import CKPT_SUFFIXES, RECOMMENDED_PADDLEOCR_TAG
from source.utils.common import DEFAULT_MASTER, DEFAULT_PADDLEOCR_DIR, ROOT, abs_path, gpu_snapshot, load_yaml, pretrained_dir
from source.utils.config.render_config import ConfigError, render

# --------------------------------------------------------------------------- environment / running
def resolve_paddleocr_dir(args, master):
    # order: --paddleocr-dir, PADDLEOCR_DIR, paths.paddleocr_dir, the checkout inside this project
    raw = args.paddleocr_dir or os.environ.get("PADDLEOCR_DIR") or master["paths"].get("paddleocr_dir") or DEFAULT_PADDLEOCR_DIR
    d = abs_path(raw)
    if not (d / "tools" / "train.py").exists():
        raise ConfigError(f"{d}/tools/train.py not found; is this a PaddleOCR checkout?")
    return d


def paddleocr_version(d):
    # Without its own .git, `git -C` would walk up and report this project's commit, not PaddleOCR's.
    if not (Path(d) / ".git").exists():
        return f"{RECOMMENDED_PADDLEOCR_TAG}, pinned; checkout has no git metadata so this is not verified"
    try:
        # The "v[0-9]*" match skips unrelated tags such as api_sdk/go/v0.2.0 that PaddleOCR also publishes.
        out = subprocess.run(["git", "-C", str(d), "describe", "--tags", "--match", "v[0-9]*", "--always"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def check_no_overwrite(out_dir, args):
    """Never clobber existing checkpoints of a real run (smoke dirs are disposable)."""
    if args.smoke or args.resume or not out_dir.exists():
        return
    existing = [p.name for p in out_dir.iterdir() if p.suffix in CKPT_SUFFIXES]
    if existing:
        raise ConfigError(
            f"{out_dir} already contains checkpoints ({', '.join(sorted(existing)[:4])}...). "
            "PaddleOCR would overwrite them. Use --resume to continue, or --run-name <new-name> for a fresh run.")


def check_inputs(stage, config, master):
    problems = []
    for split in ("Train", "Eval"):
        for f in config[split]["dataset"]["label_file_list"]:
            if not Path(f).is_file():
                problems.append(f"missing {split.lower()} label file: {f}")
    if stage == "rec" and not abs_path(master["rec"]["dict_path"]).is_file():
        problems.append(f"missing dictionary: {abs_path(master['rec']['dict_path'])} (python -m source.service.check_data --build-dict)")
    return problems


def configure_wandb(env, dotenv_path):
    """Pass the API key only to the child process. With no key, write an offline run."""
    if not env.get("WANDB_API_KEY") and dotenv_path.is_file():
        for line in dotenv_path.read_text(encoding="utf-8-sig").splitlines():
            name, separator, value = line.partition("=")
            if separator and name.strip() == "WANDB_API_KEY":
                key = value.strip()
                if len(key) >= 2 and key[0] == key[-1] and key[0] in ("'", '"'):
                    key = key[1:-1]
                if key:
                    env["WANDB_API_KEY"] = key
                break
    env["WANDB_MODE"] = env.get("WANDB_MODE") or ("online" if env.get("WANDB_API_KEY") else "offline")
    env.update(WANDB_DISABLE_GIT="true", WANDB_DISABLE_CODE="true", WANDB_CONSOLE="off")


def run(cmd, cwd, env, log_path):
    """Run the command, stream output to the console and append it to the wrapper log."""
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, errors="replace")
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            return 130


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["det", "rec"], required=True)
    p.add_argument("--config", default=str(DEFAULT_MASTER), help="master config (default: source/config/cfg_train.yml)")
    p.add_argument("--smoke", action="store_true", help="tiny subset, a few dozen iterations, separate output folder")
    p.add_argument("--smoke-samples", type=int, default=None, help="override smoke train subset size")
    p.add_argument("--resume", action="store_true", help="continue from <output>/latest")
    p.add_argument("--pretrained", default=None, help="URL or local path to starting weights, or 'none'")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="force AMP on/off")
    p.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=None, help="override W&B logging from the config")
    p.add_argument("--paddleocr-dir", default=None)
    p.add_argument("--run-name", default=None, help="output sub-folder name (default: the stage name)")
    p.add_argument("--opt", action="append", default=[], metavar="KEY=VALUE",
                   help="extra PaddleOCR override passed through `-o` (repeatable), e.g. --opt Global.print_mem_info=false")
    p.add_argument("--dry-run", action="store_true", help="render the config and print the command, run nothing")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        if args.smoke and args.resume:
            raise ConfigError("--smoke and --resume cannot be combined")
        master = load_yaml(args.config)
        stage = args.stage
        out_root = abs_path(master["paths"]["output_root"])
        run_name = args.run_name or stage
        out_dir = out_root / (f"smoke_{run_name}" if args.smoke else run_name)
        check_no_overwrite(out_dir, args)

        config, info = render(stage, master, args, out_dir)
        problems = check_inputs(stage, config, master)
        if problems and not args.dry_run:
            raise ConfigError("cannot start:\n  " + "\n  ".join(problems))

        env = os.environ.copy()
        wandb_config = master.get("wandb", {})
        wandb_enabled = (stage == "rec" and wandb_config.get("enabled", False)) if args.wandb is None else args.wandb
        if wandb_enabled:
            if not args.dry_run and find_spec("wandb") is None:
                raise ConfigError("W&B is enabled but the SDK is missing. Install requirements.txt or use --no-wandb.")
            configure_wandb(env, ROOT / ".env")
            config["wandb"] = {"project": wandb_config.get("project", "paddle-ocr-rec"), "name": out_dir.name}
            if args.resume and env.get("WANDB_RUN_ID"):
                config["wandb"]["id"] = env["WANDB_RUN_ID"]

        out_dir.mkdir(parents=True, exist_ok=True)
        rendered = out_dir / "rendered_config.yml"
        with open(rendered, "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

        try:
            ocr_dir = resolve_paddleocr_dir(args, master)
        except ConfigError as e:
            if not args.dry_run:
                raise
            ocr_dir = None
            print(f"note (dry run): {e}")
        entrypoint = str(Path(__file__).with_name("wandb_train.py")) if wandb_enabled else "tools/train.py"
        cmd = [sys.executable, entrypoint, "-c", str(rendered)]
        if args.opt:
            cmd += ["-o"] + args.opt

        gpu = master["runtime"]["gpu"]
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        # Keep downloaded pretrained weights inside <pretrained_dir> instead of ~/.paddleocr
        env["PADDLE_OCR_BASE_DIR"] = str(pretrained_dir(master))

        print(f"stage={stage} smoke={args.smoke} resume={args.resume} amp={info['amp']} epochs={info['epochs']} batch={info['batch']}")
        print(f"{info['detail']}")
        print(f"pretrained: {info['pretrained']}")
        print(f"W&B: {env['WANDB_MODE']} ({config['wandb']['project']}/{out_dir.name})" if wandb_enabled else "W&B: off")
        print(f"rendered config: {rendered}")
        print(f"PaddleOCR: {ocr_dir} ({paddleocr_version(ocr_dir) if ocr_dir else 'n/a'})")
        for p in problems:
            print(f"note (dry run): {p}")
        print(f"[nvidia-smi] {gpu_snapshot(gpu)}")
        if args.dry_run:
            print("dry run: would execute: " + " ".join(cmd) + f"  (cwd={ocr_dir})")
            return 0

        log_path = out_dir / "train_wrapper.log"
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n"
                      f"[nvidia-smi] {gpu_snapshot(gpu)}\n")
        code = run(cmd, str(ocr_dir), env, log_path)
        print(f"exit code {code}; wrapper log: {log_path}; PaddleOCR log: {out_dir / 'train.log'}")
        return code
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
