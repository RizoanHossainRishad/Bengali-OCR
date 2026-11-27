"""Fail if the two projects drift apart: shared files must be identical, and neither project may import the other.

Paddle_OCR (training) and Synthetic_data (data generation) share no code at import time. Two files exist as identical copies
and define what a label is, so they must never drift apart:

    source/utils/text/unicode_text.py          normalize_label() and the character classes
    source/constants/shared_constants.py  Bengali code points, nukta forms, punctuation sets, default punctuation policy, CTC steps
    source/utils/selftest/selftest_labels.py        the exact-value test of both files above (literal expected code points)

Checks:
  1. each shared file is byte-identical to the copy in the other project (found as a sibling folder, or through --other);
     a missing sibling is a FAILURE unless --allow-missing-other is given (then only the own files are checked)
  2. every `import source.x.y` / `from source.x.y import ...` in this project's source/ resolves to a file of THIS project
     (both projects use the package name `source`, so an import of a module that only the other project has cannot resolve),
     and no file refers to the other project's folder names in an import
The other project's files are read as bytes only; nothing is imported from it. This test file is itself identical in both
projects (checked as well).

    python -m source.utils.selftest.selftest_shared [--other PATH] [--allow-missing-other]
"""
import argparse
import ast
import hashlib
import sys
from pathlib import Path

SHARED_FILES = ("source/utils/text/unicode_text.py", "source/constants/shared_constants.py", "source/utils/selftest/selftest_labels.py")
ROOT = Path(__file__).resolve().parents[3]
SIBLINGS = {"Paddle_OCR": "Synthetic_data", "Synthetic_data": "Paddle_OCR"}
SKIP_DIRS = {"PaddleOCR", "__pycache__"}  # the vendored PaddleOCR checkout is not this project's code


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def project_files():
    for p in sorted((ROOT / "source").rglob("*.py")):
        if not (set(p.relative_to(ROOT).parts) & SKIP_DIRS):
            yield p


def source_imports(path):
    """[(module name, line)] of every import whose top-level package is `source` (absolute imports only)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(a.name, node.lineno) for a in node.names if a.name.split(".")[0] == "source"]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and node.module.split(".")[0] == "source":
            found.append((node.module, node.lineno))
            # `from source.utils import det_labels`: the imported names may be modules
            found += [(f"{node.module}.{a.name}", node.lineno) for a in node.names if (ROOT / node.module.replace(".", "/") / f"{a.name}.py").exists()]
    return found


def resolves(module):
    base = ROOT / module.replace(".", "/")
    return base.with_suffix(".py").is_file() or (base.is_dir() and (base / "__init__.py").is_file()) or base.is_dir()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--other", default=None, help="the other project's root (default: the sibling folder)")
    ap.add_argument("--allow-missing-other", action="store_true")
    args = ap.parse_args()
    other = Path(args.other).resolve() if args.other else ROOT.parent / SIBLINGS.get(ROOT.name, "")
    failures, total = [], 0

    def check(cond, name, detail=""):
        nonlocal total
        total += 1
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        if not cond:
            failures.append(name)

    print(f"shared files: {ROOT.name} vs {other}")
    for rel in SHARED_FILES:
        mine = ROOT / rel
        check(mine.is_file(), f"{rel} exists in this project")
        theirs = other / rel
        if not theirs.is_file():
            if args.allow_missing_other:
                print(f"  [SKIP] {rel}: other project's copy not found ({theirs})")
            else:
                check(False, f"{rel} exists in the other project", str(theirs))
            continue
        check(sha(mine) == sha(theirs), f"{rel} is byte-identical in both projects", f"{sha(mine)[:12]} vs {sha(theirs)[:12]}")
    me = ROOT / "source/utils/selftest/selftest_shared.py"
    them = other / "source/utils/selftest/selftest_shared.py"
    if them.is_file():
        check(sha(me) == sha(them), "this test file is byte-identical in both projects")

    print("isolation: every `source.*` import resolves inside this project")
    files, bad, other_names = 0, [], SIBLINGS.get(ROOT.name, "")
    for p in project_files():
        files += 1
        rel = p.relative_to(ROOT).as_posix()
        for module, line in source_imports(p):
            if not resolves(module):
                bad.append(f"{rel}:{line} imports {module}")
        text = p.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(n.split(".")[0] in (other_names, SIBLINGS.get(other_names, "")) and n.split(".")[0] != "source" for n in names if n):
                bad.append(f"{rel}:{node.lineno} imports from the other project's folder")
    check(not bad, f"{files} Python files: no import of a module this project does not have", "; ".join(bad[:4]))
    print(f"\n{total - len(failures)} of {total} checks passed" + (f"; FAILED: {failures}" if failures else ""))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
