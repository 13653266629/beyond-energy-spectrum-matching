"""对能量分层重训后的臂分组评测（analyze_grid，自由推演 300 步，同原论文口径）。

分组：
  r1_fno: R1 4 doses × 5 seeds（20 臂）  --kf 4 --knu 21 --windows 40
  r1_cnn: CNN2d R1 s0..2（3 臂）         同上
  r2_fno: R2 4 doses（18 臂）            --kf 5 --knu 20 --windows 40（带 [10,16]）
  r2_cnn: CNN2d R2 s0..2（3 臂）         同上
  r3_fno: R3 4 doses（4 臂）             --kf 6 --knu 20 --windows 20
对每组调用 analyze_grid.py 并把 JSON 写到 outputs/cf-strat-<group>.json。
"""
import argparse
import json
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = r"E:\venv_fno_cu124\Scripts\python.exe"
OUT = os.path.join(ROOT, "outputs")


def prefix(src):
    return "_strat_" + src.lstrip("_")


def groups():
    r1_dose = ["_spec2_lam0", "_spec2_lam0p003", "_spec2_lam0p01", "_spec2_lam0p03"]
    for d in ("lam0p003", "lam0p01", "lam0p03"):
        r1_dose += [f"_seed_{d}_s{s}" for s in range(1, 5)]
    r1_dose = [x for x in r1_dose] + ["_seed_l2_s1", "_seed_l2_s2", "_seed_l2_s3", "_seed_l2_s4"]
    r1_cnn = [f"_cf_cnn_R1_s{s}" for s in range(3)]
    r2_dose = []
    for pre, seeds in [("_r2dose_lam0_s", [0, 1, 2]),
                       ("_r2dose_lam0p003_s", [0, 1, 2, 3, 4]),
                       ("_r2dose_lam0p01_s", [0, 1, 2, 3, 4]),
                       ("_r2dose_lam0p03_s", [0, 1, 2, 3, 4])]:
        r2_dose += [pre + str(s) for s in seeds]
    r2_cnn = [f"_cf_cnn_R2_s{s}" for s in range(3)]
    r3 = ["_cf_r3_lam0", "_cf_r3_lam0p003", "_cf_r3_lam0p01", "_cf_r3_lam0p03"]
    return {
        "r1_fno": {"arms": [prefix(x) for x in r1_dose], "kf": 4, "knu": 21, "windows": 40},
        "r1_cnn": {"arms": [prefix(x) for x in r1_cnn], "kf": 4, "knu": 21, "windows": 40},
        "r2_fno": {"arms": [prefix(x) for x in r2_dose], "kf": 5, "knu": 20, "windows": 40},
        "r2_cnn": {"arms": [prefix(x) for x in r2_cnn], "kf": 5, "knu": 20, "windows": 40},
        "r3_fno": {"arms": [prefix(x) for x in r3], "kf": 6, "knu": 20, "windows": 20},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["r1_fno", "r1_cnn", "r2_fno", "r2_cnn", "r3_fno"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    G = groups()
    os.makedirs(OUT, exist_ok=True)
    for g in a.groups:
        spec = G[g]
        out_json = os.path.join(OUT, f"cf-strat-{g}.json")
        if os.path.exists(out_json) and not a.force:
            print(f"[skip] {g} -> {out_json}", flush=True)
            continue
        missing = [x for x in spec["arms"] if not os.path.exists(
            os.path.join(ROOT, "experiments", x, "model.pt"))]
        if missing:
            print(f"[wait] {g}: missing {len(missing)} models: {missing[:5]}", flush=True)
            continue
        cmd = [PY, os.path.join(ROOT, "analyze_grid.py"), "--arms"] + spec["arms"] + [
            "--kf", str(spec["kf"]), "--knu", str(spec["knu"]),
            "--windows", str(spec["windows"]), "--json", out_json]
        log = os.path.join(OUT, f"cf-strat-{g}.eval.log")
        t0 = time.time()
        print(f"[eval] {g}: {len(spec['arms'])} arms -> {out_json}", flush=True)
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"[done] {g} rc={rc} {((time.time()-t0)/60):.1f} min", flush=True)


if __name__ == "__main__":
    main()
