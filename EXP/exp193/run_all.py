"""
exp193 候補スイープ駆動: 指定 config 群を順次 full-773 で回す(各 subprocess = run193.py)。
既に cv773_<cfg>.json がある config はスキップ(再開可)。

  python run_all.py mom0.99 mom0.95 mom0.90 mom0.80 revir_k01 revir_k05 rev0_k05 dhoriz noise_sqrtdm vn0.01 pn0.02

base は別途 run193.py base で先行実行済み前提。base persist が 15.9099 でなければ中止。
"""
import os
import sys
import json
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def base_ok():
    p = os.path.join(HERE, "cv773_base.json")
    if not os.path.isfile(p):
        print("base 未完了(cv773_base.json 無し)。base を先に完了させること。")
        return False
    d = json.load(open(p))
    per = d["pooled_persist"]
    print(f"base pooled_persist={per:.4f} (need 15.9099), base pooled_pf={d['pooled_pf']:.4f}")
    return abs(per - 15.9099) < 0.01


def main():
    cfgs = sys.argv[1:]
    if not cfgs:
        raise SystemExit("config 名を1つ以上指定")
    if not base_ok():
        raise SystemExit("base sanity 不成立 → 中止(集計バグの可能性)")
    procs = os.environ.get("PROCS", "8")
    for cfg in cfgs:
        jp = os.path.join(HERE, f"cv773_{cfg}.json")
        if os.path.isfile(jp):
            print(f"[skip] {cfg} 済")
            continue
        print(f"[run ] {cfg} ...", flush=True)
        log = os.path.join(HERE, f"run_{cfg}.log")
        with open(log, "w") as lf:
            rc = subprocess.call([sys.executable, os.path.join(HERE, "run193.py"),
                                  cfg, "--procs", procs], stdout=lf, stderr=subprocess.STDOUT)
        if rc == 0 and os.path.isfile(jp):
            d = json.load(open(jp))
            print(f"[done] {cfg}: pooled_pf={d['pooled_pf']:.4f}  ({d['time_s']:.0f}s)", flush=True)
        else:
            print(f"[FAIL] {cfg} rc={rc} (see {log})", flush=True)
    print("=== all done ===")


if __name__ == "__main__":
    main()
