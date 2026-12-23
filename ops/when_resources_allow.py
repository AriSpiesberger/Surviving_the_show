"""Run a heavy command only when the machine has room, and stop only it if room runs out.

Other projects' training jobs share this box and come first: running them out of RAM or disk kills
them, and the page file grows on the same drive. Waits for all three start limits to hold for ten
minutes; while running, stops the command's process tree if a floor is broken for a minute. A
stopped build resumes on re-run because models/v3.5/build.sh skips finished steps.

    python ops/when_resources_allow.py [--max-wait-hours 12] -- bash models/v3.5/build.sh

Exit 0 done, 98 never got room, 99 stopped on a floor, otherwise the command's own code.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time

import psutil

GB = 2**30


def room():
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    return vm.available / GB, (vm.available + sw.free) / GB, shutil.disk_usage("C:\\").free / GB


def main():
    i = sys.argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-wait-hours", type=float, default=12)
    ap.add_argument("--start-ram", type=float, default=22)
    ap.add_argument("--start-disk", type=float, default=30)
    ap.add_argument("--floor-ram", type=float, default=2)
    ap.add_argument("--floor-disk", type=float, default=8)
    a = ap.parse_args(sys.argv[1:i])
    cmd = sys.argv[i + 1:]
    t0, ok = time.time(), 0
    while ok < 20:
        ram, _, disk = room()
        ok = ok + 1 if ram >= a.start_ram and disk >= a.start_disk else 0
        if (time.time() - t0) / 3600 > a.max_wait_hours:
            print(f"[gate] no room after {a.max_wait_hours} h: RAM {ram:.1f} GB, disk {disk:.1f} GB", flush=True)
            return 98
        time.sleep(30)
    print(f"[gate] starting after {(time.time() - t0) / 60:.0f} min: RAM {ram:.1f} GB, disk {disk:.1f} GB", flush=True)
    p = subprocess.Popen(cmd)
    low = 0
    while p.poll() is None:
        ram, _, disk = room()
        low = low + 1 if ram < a.floor_ram or disk < a.floor_disk else 0
        if low >= 4:
            print(f"[gate] stopping: RAM {ram:.1f} GB, disk {disk:.1f} GB", flush=True)
            parent = psutil.Process(p.pid)
            for c in parent.children(recursive=True):
                c.kill()
            parent.kill()
            return 99
        time.sleep(15)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
