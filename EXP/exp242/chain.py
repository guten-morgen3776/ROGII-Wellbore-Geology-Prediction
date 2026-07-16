#!/usr/bin/env python3
"""build 完了(Xy.parquet 出現 & サイズ安定)を待って run_cv → correlate を連鎖実行。
bash の sleep がこの環境の background で効かないため python(time.sleep は確実)で待つ。"""
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VENV = str(REPO / "EXP/exp008/.venv/bin/python")
PARQUET = REPO / "EXP/exp242/artifacts/full/Xy.parquet"
MAX_WAIT_MIN = 90


def wait_parquet():
    t0 = time.time()
    last = -1
    stable = 0
    while (time.time() - t0) < MAX_WAIT_MIN * 60:
        if PARQUET.exists():
            sz = PARQUET.stat().st_size
            if sz == last and sz > 0:
                stable += 1
                if stable >= 3:  # ~15s サイズ不変 = 書き込み完了
                    print(f"[chain] parquet ready ({sz/1e6:.0f}MB)", flush=True)
                    return True
            else:
                stable = 0
            last = sz
        time.sleep(5)
    print("[chain] TIMEOUT waiting parquet", flush=True)
    return False


def run(script, log):
    print(f"[chain] running {script} -> {log}", flush=True)
    with open(REPO / "EXP/exp242/logs" / log, "w") as f:
        rc = subprocess.call([VENV, "-u", str(REPO / "EXP/exp242" / script)], stdout=f, stderr=subprocess.STDOUT)
    print(f"[chain] {script} exit={rc}", flush=True)
    return rc


def main():
    if not wait_parquet():
        sys.exit(1)
    if run("run_cv.py", "cv.log") != 0:
        print("[chain] run_cv FAILED (see logs/cv.log)", flush=True)
        sys.exit(2)
    if run("correlate.py", "correlate.log") != 0:
        print("[chain] correlate FAILED (see logs/correlate.log)", flush=True)
        sys.exit(3)
    print("[chain] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
