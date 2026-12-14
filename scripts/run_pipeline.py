# -*- coding: utf-8 -*-
"""Master orchestration for the full ARGF experiment pipeline.

It first waits for the currently running E1 process to finish (polling for
e1_summary.json), then runs the remaining experiments in dependency order,
each as a subprocess so its real, per-epoch output is streamed to the master
log. Every training step is cached, so re-running this script resumes rather
than repeats completed work. Nothing here fabricates results.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
PY = sys.executable

# (logical name, script filename, extra args) in dependency order
STAGES = [
    ("E2", "run_e2.py", []),
    ("E3", "run_e3.py", []),
    ("E4", "run_e4.py", []),
    ("E4_MOUSE", "run_e4_mouse.py", []),
    ("E4_REGION", "run_e4_region.py", []),
    ("E6", "run_e6.py", []),
    ("E5", "run_e5.py", []),
]


def wait_for_e1(log):
    marker = ROOT / "outputs" / "e1" / "e1_summary.json"
    while not marker.exists():
        msg = f"[{time.strftime('%H:%M:%S')}] waiting for E1 to finish...\n"
        log.write(msg); log.flush()
        time.sleep(120)
    log.write("E1 finished; starting downstream stages.\n"); log.flush()


def run_stage(name, script, args, log):
    cmd = [PY, str(SCRIPTS / script)] + args
    log.write(f"\n===== STAGE {name}: {' '.join(cmd)} =====\n"); log.flush()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        log.write(line); log.flush()
    proc.wait()
    log.write(f"===== STAGE {name} exit code {proc.returncode} =====\n"); log.flush()
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed with exit code {proc.returncode}")


def main():
    log_path = ROOT / "logs" / "pipeline_master.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        wait_for_e1(log)
        for name, script, args in STAGES:
            run_stage(name, script, args, log)
        log.write("\nALL STAGES COMPLETE.\n"); log.flush()
    print("PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
