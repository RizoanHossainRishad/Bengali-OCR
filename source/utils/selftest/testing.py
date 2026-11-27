"""Helpers for the self-tests (source/utils/selftest/selftest_*.py): a pass/fail counter, work folders and a test master config.

Work folders live in <reports_root>/selftest/<name>/ (inside the project, never in source/models). The pre-generated
synthetic pages that some tests need are read from <project root>/fixtures/ (see fixtures/README.md); this project never calls
a data generator.
"""
import shutil
from pathlib import Path

import yaml

from source.utils.common import DEFAULT_MASTER, ROOT

SELFTEST_ROOT = ROOT / "reports" / "selftest"
FIXTURES = ROOT / "fixtures"


class Checker:
    def __init__(self):
        self.failures, self.total = [], 0

    def check(self, cond, name, detail=""):
        self.total += 1
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        if not cond:
            self.failures.append(name)


def make_workdir(name):
    """A fresh folder under reports/selftest/. The caller removes it with remove_workdir."""
    SELFTEST_ROOT.mkdir(parents=True, exist_ok=True)
    work = SELFTEST_ROOT / name
    if work.exists():
        raise FileExistsError(f"{work} exists from an earlier run; remove it yourself and rerun")
    work.mkdir()
    return work


def remove_workdir(work):
    """Remove a work folder created by make_workdir, and only that: the path must sit directly under SELFTEST_ROOT."""
    work = Path(work).resolve()
    if work.parent != SELFTEST_ROOT.resolve():
        raise ValueError(f"refusing to remove {work}: not a direct child of {SELFTEST_ROOT}")
    shutil.rmtree(work)
    try:
        SELFTEST_ROOT.rmdir()  # only if now empty
    except OSError:
        pass


def make_master(work):
    """cfg_train.yml with every path pointed into `work`. Returns (master dict, config path)."""
    work = Path(work)
    m = yaml.safe_load(open(DEFAULT_MASTER, encoding="utf-8"))
    data = work / "data"
    m["paths"]["data_dir"] = str(data)
    m["paths"]["output_root"] = str(work / "models")
    m["paths"]["reports_root"] = str(work / "reports")
    m["paths"]["pretrained_dir"] = str(work / "pretrained")
    m["rec"]["dict_path"] = str(data / "rec_dict.txt")  # absent on purpose: tests must not depend on a dictionary you built
    path = work / "cfg.yml"
    path.write_text(yaml.safe_dump(m, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return m, path


def install_fixture(name, dest):
    """Copy fixtures/<name>/ to `dest` (which must not exist); returns dest."""
    src = FIXTURES / name
    if not src.is_dir():
        raise FileNotFoundError(f"fixture {src} is missing (see fixtures/README.md)")
    shutil.copytree(src, dest)
    return Path(dest)
