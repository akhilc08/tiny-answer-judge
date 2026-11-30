"""System-wide RAM watchdog for the overnight loop (runs alongside per-job memguard).

Every 10 s: logs system RAM and the total footprint of this loop's processes (anything
whose command line mentions experiments/finetune). Kills the largest such process if
(a) their combined footprint exceeds 20 GB, or (b) system available memory drops
below 3 GB. Appends one line per minute to sysmon.log, and every kill as SYSMON KILL.
"""
import datetime, sys, time
from pathlib import Path

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memguard import phys_footprint

LOG = Path(__file__).resolve().parent.parent / "sysmon.log"
LIMIT, MIN_AVAIL, GB = 20 * 1024**3, 3 * 1024**3, 1024**3
ME = psutil.Process().pid


def ours():
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.pid == ME:
                continue
            cl = " ".join(p.info["cmdline"] or [])
            if "experiments/finetune" in cl or "experiments/finetune" in p.cwd():
                out.append((max(p.memory_info().rss, phys_footprint(p.pid)), p, cl))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return out


def log(msg):
    with LOG.open("a") as f:
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} {msg}\n")


tick = 0
while True:
    vm = psutil.virtual_memory()
    procs = ours()
    total = sum(m for m, _, _ in procs)
    if procs and (total > LIMIT or vm.available < MIN_AVAIL):
        m, p, cl = max(procs, key=lambda x: x[0])
        if "memguard.py" in cl and len(procs) > 1:  # prefer the actual job over its guard
            m, p, cl = max([x for x in procs if "memguard.py" not in x[2]], key=lambda x: x[0])
        try:
            for c in p.children(recursive=True) + [p]:
                c.kill()
        except psutil.NoSuchProcess:
            pass
        log(f"SYSMON KILL ours={total/GB:.1f}GB avail={vm.available/GB:.1f}GB pid={p.pid} {m/GB:.1f}GB cmd={cl[:200]}")
    if tick % 6 == 0:
        log(f"used={(vm.total-vm.available)/GB:.1f}GB avail={vm.available/GB:.1f}GB ours={total/GB:.1f}GB n={len(procs)}")
    tick += 1
    time.sleep(10)
