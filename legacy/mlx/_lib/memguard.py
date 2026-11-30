"""Run a job under a hard memory cap.

Usage: python memguard.py [--limit-gb 20] [--log FILE] -- cmd args...

Polls the process tree every 2 s. Memory = max(sum RSS, sum phys_footprint) over
the tree; phys_footprint (what Activity Monitor shows) includes Metal/GPU buffers
on Apple silicon, which RSS can miss. Kills the whole tree above the limit and
logs "MEMGUARD KILL". Exit code is the child's, or 137 on a kill.
"""
import argparse, ctypes, ctypes.util, datetime, os, signal, subprocess, sys, time
from pathlib import Path

import psutil

_libproc = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")


class _RUsageV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(20)]


def phys_footprint(pid: int) -> int:
    buf = _RUsageV2()
    if _libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:
        return 0
    return buf.f7  # ri_phys_footprint


def tree_mem(proc: psutil.Process) -> tuple[int, int]:
    rss = fp = 0
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0, 0
    for p in procs:
        try:
            rss += p.memory_info().rss
            fp += phys_footprint(p.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return rss, fp


def kill_tree(proc: psutil.Process):
    try:
        procs = proc.children(recursive=True) + [proc]
    except psutil.NoSuchProcess:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-gb", type=float, default=20.0)
    ap.add_argument("--log", default=str(Path(__file__).resolve().parent.parent / "memguard.log"))
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("no command")
    limit = int(a.limit_gb * 1024**3)
    child = subprocess.Popen(cmd)
    proc = psutil.Process(child.pid)
    peak = 0
    stamp = lambda: datetime.datetime.now().isoformat(timespec="seconds")
    while child.poll() is None:
        rss, fp = tree_mem(proc)
        cur = max(rss, fp)
        peak = max(peak, cur)
        if cur > limit:
            kill_tree(proc)
            msg = f"{stamp()} MEMGUARD KILL {cur/1024**3:.2f}GB > {a.limit_gb}GB cmd={' '.join(cmd)}"
            print(msg, file=sys.stderr, flush=True)
            with open(a.log, "a") as f:
                f.write(msg + "\n")
            child.wait()
            sys.exit(137)
        time.sleep(a.interval)
    with open(a.log, "a") as f:
        f.write(f"{stamp()} exit={child.returncode} peak={peak/1024**3:.2f}GB cmd={' '.join(cmd)[:300]}\n")
    print(f"[memguard] peak {peak/1024**3:.2f}GB exit {child.returncode}", file=sys.stderr)
    sys.exit(child.returncode)


if __name__ == "__main__":
    main()
