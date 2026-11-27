"""Pre-flight check before a training run. Read-only: it never starts training and never ends a process.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m source.service.preflight

It prints free RAM, commit charge, free space on C: and H:, python.exe processes that belong to the project venvs, whether
PaddlePaddle sees the GPU, whether PADDLEOCR_DIR / PYTHONUTF8 are set, and whether the recognition data is present and passes
check_data. Exit code 0 = all checks passed (warnings allowed), 1 = at least one FAIL.

Hard stop thresholds (as agreed): commit charge above 85 % or free RAM below 3 GB.
Windows only (uses kernel32 / psapi through ctypes and PowerShell for the process list).
"""
import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import tempfile
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # Paddle_OCR/
COMMIT_FAIL_PCT = 85.0
FREE_RAM_FAIL_GB = 3.0
GIB = 1024 ** 3

FAILS = []
WARNS = []


def ok(msg):
    print(f"  [ OK ] {msg}")


def warn(msg):
    WARNS.append(msg)
    print(f"  [WARN] {msg}")


def fail(msg):
    FAILS.append(msg)
    print(f"  [FAIL] {msg}")


class _MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


class _PerfInfo(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("CommitTotal", ctypes.c_size_t), ("CommitLimit", ctypes.c_size_t),
                ("CommitPeak", ctypes.c_size_t), ("PhysicalTotal", ctypes.c_size_t), ("PhysicalAvailable", ctypes.c_size_t),
                ("SystemCache", ctypes.c_size_t), ("KernelTotal", ctypes.c_size_t), ("KernelPaged", ctypes.c_size_t),
                ("KernelNonpaged", ctypes.c_size_t), ("PageSize", ctypes.c_size_t), ("HandleCount", wintypes.DWORD),
                ("ProcessCount", wintypes.DWORD), ("ThreadCount", wintypes.DWORD)]


def memory_numbers():
    ms = _MemStatus()
    ms.dwLength = ctypes.sizeof(ms)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    pi = _PerfInfo()
    pi.cb = ctypes.sizeof(pi)
    ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb)
    page = pi.PageSize
    return {"ram_total": ms.ullTotalPhys, "ram_free": ms.ullAvailPhys,
            "commit_used": pi.CommitTotal * page, "commit_limit": pi.CommitLimit * page, "commit_peak": pi.CommitPeak * page}


def check_memory():
    print("Memory")
    m = memory_numbers()
    pct = 100.0 * m["commit_used"] / m["commit_limit"]
    print(f"  RAM: {m['ram_free'] / GIB:.2f} GB free of {m['ram_total'] / GIB:.1f} GB")
    print(f"  Commit charge: {m['commit_used'] / GIB:.1f} GB of {m['commit_limit'] / GIB:.1f} GB = {pct:.0f} % "
          f"(peak since boot {m['commit_peak'] / GIB:.1f} GB)")
    if pct > COMMIT_FAIL_PCT:
        fail(f"commit charge is {pct:.0f} % (limit {COMMIT_FAIL_PCT:.0f} %). Close programs or end leftover python.exe processes "
             "listed below, then run this check again. Training at this level fails with WinError 1455.")
    else:
        ok(f"commit charge {pct:.0f} % <= {COMMIT_FAIL_PCT:.0f} %")
    if m["ram_free"] / GIB < FREE_RAM_FAIL_GB:
        fail(f"free RAM is {m['ram_free'] / GIB:.2f} GB (minimum {FREE_RAM_FAIL_GB:.0f} GB). Close programs and run this check again.")
    else:
        ok(f"free RAM {m['ram_free'] / GIB:.2f} GB >= {FREE_RAM_FAIL_GB:.0f} GB")


def check_disks():
    print("Disk space")
    for d in ("C:\\", "H:\\"):
        try:
            u = shutil.disk_usage(d)
            print(f"  {d} {u.free / GIB:.1f} GB free of {u.total / GIB:.0f} GB")
        except OSError as e:
            warn(f"cannot read {d}: {e}")


def list_python_processes():
    """python.exe processes started from a project venv (and their children: a venv python.exe is a launcher that starts
    the base interpreter). Nothing is ended here."""
    print("python.exe processes from the project venvs")
    venvs = [ROOT / ".venv", ROOT.parent / "Synthetic_data" / ".venv"]
    prefixes = [str(v).lower() for v in venvs]
    cmd = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
           "Select-Object ProcessId,ParentProcessId,WorkingSetSize,CreationDate,ExecutablePath | ConvertTo-Json -Compress")
    try:
        out = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", cmd],
                             capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        warn(f"could not list processes: {e}")
        return
    rows = json.loads(out) if out else []
    if isinstance(rows, dict):
        rows = [rows]
    mine = {r["ProcessId"] for r in rows if (r.get("ExecutablePath") or "").lower().startswith(tuple(prefixes))}
    # the process running this very script (and its launcher/parent) is not "leftover"
    self_pids = {os.getpid(), os.getppid()}
    leftovers = [r for r in rows if (r["ProcessId"] in mine or r["ParentProcessId"] in mine) and r["ProcessId"] not in self_pids
                 and r["ParentProcessId"] not in self_pids]
    others = len(rows) - len([r for r in rows if r["ProcessId"] in mine or r["ParentProcessId"] in mine])
    if not leftovers:
        ok("none")
    else:
        warn(f"{len(leftovers)} python.exe process(es) from the project venvs are running (end them yourself if they are not wanted):")
        print("         PID    parent  memory MB  started                    executable")
        for r in sorted(leftovers, key=lambda r: r["ProcessId"]):
            started = str(r.get("CreationDate", ""))
            if started.startswith("/Date("):                      # PowerShell 5.1 JSON date form
                import datetime
                ms = int(started[6:started.index(")")].split("+")[0].split("-")[0])
                started = datetime.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S")
            print(f"         {r['ProcessId']:<6} {r['ParentProcessId']:<7} {r['WorkingSetSize'] / 1048576:>9.0f}  {started:<25}  {r.get('ExecutablePath')}")
    if others:
        print(f"  ({others} other python.exe process(es) not tied to the project venvs are ignored)")


def check_gpu():
    print("GPU")
    code = ("import paddle; assert paddle.device.is_compiled_with_cuda(), 'paddle is not a CUDA build'; "
            "n = paddle.device.cuda.device_count(); assert n >= 1, 'no CUDA device visible'; "
            "paddle.set_device('gpu:0'); x = paddle.ones([4, 4]); y = float((x @ x).sum()); "
            "print('paddle', paddle.__version__, '| devices', n, '|', paddle.device.cuda.get_device_name(0), '| matmul check', y)")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180, cwd=str(ROOT))
    except subprocess.TimeoutExpired:
        fail("PaddlePaddle did not answer within 180 s")
        return
    last = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("paddle ")]
    if r.returncode == 0 and last:
        ok(last[-1] + " (expected matmul check value 64.0)")
    else:
        fail("PaddlePaddle cannot use the GPU: " + (r.stderr.strip().splitlines() or ["no error text"])[-1])
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        print(f"  GPU memory in use (nvidia-smi): {smi}")
    except (OSError, subprocess.SubprocessError):
        warn("nvidia-smi not available")


def check_env():
    print("Environment")
    if os.environ.get("PYTHONUTF8") == "1":
        ok("PYTHONUTF8=1")
    else:
        fail('PYTHONUTF8 is not "1" in this shell. Run  $env:PYTHONUTF8 = "1"  (and  setx PYTHONUTF8 1  once) and start again.')
    pod = os.environ.get("PADDLEOCR_DIR")
    default = ROOT / "source" / "core" / "PaddleOCR"
    if pod and (Path(pod) / "tools" / "train.py").exists():
        ok(f"PADDLEOCR_DIR={pod}")
    elif pod:
        fail(f"PADDLEOCR_DIR={pod} has no tools\\train.py")
    elif (default / "tools" / "train.py").exists():
        warn(f"PADDLEOCR_DIR is not set; train.py falls back to {default}. Set it with  $env:PADDLEOCR_DIR = \"{default}\"")
    else:
        fail("PADDLEOCR_DIR is not set and the default checkout source\\core\\PaddleOCR is missing")


def check_data():
    print("Recognition data (rec10k_v1)")
    run = ROOT / "source" / "data" / "synthetic" / "rec10k_v1"
    needed = [run / "rec_train.txt", run / "rec_val.txt", run / "manifest.json", ROOT / "source" / "data" / "rec_dict.txt"]
    missing = [str(p.relative_to(ROOT)) for p in needed if not p.exists()]
    if missing:
        fail("missing: " + ", ".join(missing))
        return
    ok("rec_train.txt, rec_val.txt, manifest.json, rec_dict.txt present")
    tmp = tempfile.mkdtemp(prefix="preflight_check_")          # check_data writes a report; keep it out of the project
    try:
        r = subprocess.run([sys.executable, "-m", "source.service.check_data", "--stage", "rec", "--report-dir", tmp],
                           capture_output=True, text=True, timeout=900, cwd=str(ROOT), encoding="utf-8", errors="replace")
        tail = [ln for ln in (r.stdout.strip().splitlines() or [""])[-3:]]
        if r.returncode == 0:
            ok("check_data --stage rec passed")
        else:
            fail("check_data reported errors (exit code %d). Last lines: %s" % (r.returncode, " | ".join(tail)))
    except subprocess.TimeoutExpired:
        fail("check_data did not finish within 900 s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    if os.name != "nt":
        print("preflight.py supports Windows only", file=sys.stderr)
        return 2
    print(f"Pre-flight for {ROOT}\n")
    for step in (check_memory, check_disks, list_python_processes, check_gpu, check_env, check_data):
        step()
        print()
    if FAILS:
        print(f"PREFLIGHT FAILED ({len(FAILS)} problem(s)). Do not start training:")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print(f"PREFLIGHT PASSED ({len(WARNS)} warning(s)). Nothing was started or stopped by this script.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
