# -*- coding: utf-8 -*-
"""CF E11 · P1 独立复验队列（全新种子 20–25；R1/R2 × 对照/实验 = 24 臂）。

预注册：outputs/dir04-submission-package-pof/26-E11P1独立复验预注册-20261220.md
  - 对照：w_step=0；实验：w_step=2；配置从既有 P1 臂 config 原样复制，只改 seed / out
  - 新种子：20..25（与原 0–5 不重叠）
  - 判据：每状态单侧精确 Mann–Whitney（实验 > 对照），α=0.05；两状态都过才算确认复现

用法：
  E:\\PY\\python.exe cf_e11_queue.py --dry-run
  E:\\PY\\python.exe cf_e11_queue.py --start-at 01:15 --until 23:30
  E:\\PY\\python.exe cf_e11_queue.py --eval-only
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

ROOT = r"E:\OneDrive\Desktop\workbuddy\research\dir04"
PY = r"E:\venv_fno_cu124\Scripts\python.exe"   # E:\PY 的 torch.fft.rfft2 在 CUDA 上会崩
HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, "logs")
LOG = os.path.join(LOGDIR, "cf_e11_queue_20261220.log")
STATE = os.path.join(HERE, "outputs", "cf-e11-queue-state.json")
ENV = dict(os.environ)
ENV["PYTHONPATH"] = ROOT + ";" + os.path.join(ROOT, "supplementary", "repro_pack", "code")
ENV["PYTHONUTF8"] = "1"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SEEDS = [20, 21, 22, 23, 24, 25]
TEMPLATES = {
    ("r1", "c"): "_p1_det_r1_s0",
    ("r1", "w"): "_p1hi_det_r1_s0",
    ("r2", "c"): "_p1_det_r2_s0",
    ("r2", "w"): "_p1hi_det_r2_s0",
}
EXPECT_WS = {"c": 0.0, "w": 2.0}

MAP = [
    ("from_state", "--from-state"), ("init_from", "--init-from"), ("epochs", "--epochs"),
    ("n_train", "--n-train"), ("n_test", "--n-test"), ("n_save", "--n-save"),
    ("frame_stride", "--frame-stride"), ("win_gap", "--win-gap"), ("burn_in", "--burn-in"),
    ("modes", "--modes"), ("width", "--width"),
    ("pf_epochs", "--pf-epochs"), ("pf_k", "--pf-k"), ("pf_batch", "--pf-batch"),
    ("pf_lr_scale", "--pf-lr-scale"), ("pf_objective", "--pf-objective"),
    ("pf_stat_band", "--pf-stat-band"),
    ("pf_w_flux", "--pf-w-flux"), ("pf_w_mse", "--pf-w-mse"),
    ("pf_w_time", "--pf-w-time"), ("pf_w_flat", "--pf-w-flat"),
    ("pf_w_step", "--pf-w-step"), ("pf_rho_lag", "--pf-rho-lag"),
    ("seed", "--seed"),
]
BOOL_FLAGS = [("augment", "--augment"), ("pf_ckpt", "--pf-ckpt")]


def build(cfg: dict) -> list:
    a = []
    for k, flag in MAP:
        v = cfg.get(k)
        if v is None:
            continue
        a += [flag, str(v)]
    for k, flag in BOOL_FLAGS:
        if cfg.get(k):
            a.append(flag)
    return a


def load_templates():
    out = {}
    for key, arm in TEMPLATES.items():
        p = os.path.join(HERE, "experiments", arm, "metrics.json")
        if not os.path.exists(p):
            raise SystemExit("!! 模板臂缺失: " + p)
        out[key] = json.load(open(p, encoding="utf-8"))["config"]
        assert float(out[key].get("pf_w_step", 0.0)) == EXPECT_WS[key[1]], (arm, out[key].get("pf_w_step"))
    return out


def build_arms():
    tpl = load_templates()
    arms = []
    for tag in ("r1", "r2"):
        for kind in ("c", "w"):
            for s in SEEDS:
                cfg = copy.deepcopy(tpl[(tag, kind)])
                cfg["seed"] = s
                name = "_p1rep_%s_%s_s%d" % (tag, kind, s)
                arms.append({"group": tag, "kind": kind, "seed": s, "name": name,
                             "args": build(cfg) + ["--out", os.path.join(HERE, "experiments", name)]})
    return arms


EVALS = [
    ("r1", 4, "outputs/cf-e11-p1-rep-r1.json",
     ["_p1rep_r1_c_s%d" % s for s in SEEDS] + ["_p1rep_r1_w_s%d" % s for s in SEEDS]),
    ("r2", 5, "outputs/cf-e11-p1-rep-r2.json",
     ["_p1rep_r2_c_s%d" % s for s in SEEDS] + ["_p1rep_r2_w_s%d" % s for s in SEEDS]),
]


# ---------------------------------------------------------------- helpers

def log(msg):
    line = "[%s] %s" % (time.strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    try:
        os.makedirs(LOGDIR, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def keep_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:
        pass


def parse_hhmm(s):
    hh, mm = s.split(":")
    now = datetime.now()
    return now.replace(hour=int(hh), minute=int(mm), second=0, microsecond=0)


def gpu_free_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
        return int(out[0].strip())
    except Exception:
        return -1


def nature4_busy():
    ps = ("(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
          "$_.CommandLine -like '*nature4*' -and $_.CommandLine -notlike '*keep_awake*' } | Measure-Object).Count")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=60)
        return int((r.stdout or "0").strip().splitlines()[-1]) > 0
    except Exception:
        return False


def wait_for_gpu(need_mb):
    t0 = time.time()
    while True:
        keep_awake()
        if nature4_busy():
            log("    nature4 仍占 GPU，等它退出（已等 %.0f min）" % ((time.time() - t0) / 60))
            time.sleep(60)
            continue
        free = gpu_free_mb()
        if free < 0 or free >= need_mb:
            return True
        log("    等显存：free=%d MB < %d，30s 后重试" % (free, need_mb))
        time.sleep(30)


def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE, encoding="utf-8"))
        except Exception:
            pass
    return {"arms": {}, "evals": {}}


def save_state(st):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(st, open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


def another_instance():
    ps = ("(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
          "$_.CommandLine -like '*cf_e11_queue.py*' } | ForEach-Object { $_.ProcessId }) -join ' '")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=60)
        pids = [int(x) for x in (r.stdout or "").split() if x.strip().isdigit()]
        return any(p != os.getpid() for p in pids)
    except Exception:
        return False


def run_arm(arm, state, deadline, need_mb):
    name = arm["name"]
    out = os.path.join(HERE, "experiments", name)
    mp = os.path.join(out, "model.pt")
    if os.path.exists(mp):
        log("[skip] %s 已有 model.pt" % name)
        return "skip"
    left = (deadline - datetime.now()).total_seconds() / 60.0
    if left < 8:
        log("[late] %s 跳过：剩余 %.0f min < 8 min" % (name, left))
        return "late"
    wait_for_gpu(need_mb)
    arm_log = os.path.join(LOGDIR, name + ".train.log")
    cmd = [PY, "-u", "train.py"] + arm["args"]
    log("[run ] %s" % name)
    t0 = time.time()
    rc = None
    try:
        with open(arm_log, "a", encoding="utf-8", errors="replace") as lf:
            lf.write("\n===== %s | %s\n" % (time.strftime("%m-%d %H:%M:%S"), " ".join(cmd)))
            rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                env=ENV, timeout=max(1200, min(3 * 3600, left * 60 - 30))).returncode
    except subprocess.TimeoutExpired:
        log("    ⚠️ %s 超时被杀" % name)
        rc = -9
    except Exception as e:  # noqa: BLE001
        log("    ⚠️ %s 异常：%r" % (name, e))
        rc = -1
    dt = (time.time() - t0) / 60.0
    ok = os.path.exists(mp)
    state["arms"][name] = {"rc": rc, "min": round(dt, 1), "model": bool(ok),
                           "at": time.strftime("%m-%d %H:%M:%S")}
    log("[done] %s rc=%s %.1f min model.pt=%s  free=%s MB" % (name, rc, dt, ok, gpu_free_mb()))
    return "ok" if ok else "fail"


def run_eval(tag, kf, reljson, arms, state):
    jp = os.path.join(ROOT, reljson)
    if os.path.exists(jp):
        log("[skip-eval] %s 已有 %s" % (tag, reljson))
        return "skip"
    missing = [a for a in arms if not os.path.exists(os.path.join(HERE, "experiments", a, "model.pt"))]
    if missing:
        log("[eval-wait] %s 缺 %d 臂（%s...）→ 不评测" % (tag, len(missing), missing[:3]))
        return "incomplete"
    cmd = [PY, "analyze_grid.py", "--arms"] + arms + ["--kf", str(kf), "--knu", "21", "--json", jp]
    el = os.path.join(LOGDIR, "eval_e11_%s.log" % tag)
    log("[eval] %s: %d 臂 kf=%d" % (tag, len(arms), kf))
    t0 = time.time()
    with open(el, "w", encoding="utf-8", errors="replace") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                            env=ENV, timeout=3 * 3600).returncode
    state["evals"][tag] = {"rc": rc, "min": round((time.time() - t0) / 60.0, 1),
                           "arms": arms, "json": reljson}
    log("[eval-done] %s rc=%s %.1f min" % (tag, rc, (time.time() - t0) / 60.0))
    return "ok" if rc == 0 else "fail"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", default="01:15")
    ap.add_argument("--until", default="23:30")
    ap.add_argument("--need-mb", type=int, default=3200)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-wait", action="store_true")
    a = ap.parse_args()

    arms = build_arms()
    if a.dry_run:
        for x in arms:
            print(x["group"], x["name"], " ".join(x["args"][:6]), "...", " ".join(x["args"][-14:]))
        for ev in EVALS:
            print("EVAL", ev[0], ev[1], ev[2], ev[3][0], "...", len(ev[3]), "arms")
        return 0

    if not a.eval_only and another_instance():
        log("另一个 cf_e11_queue.py 实例在跑 → 本实例退出")
        return 0

    state = load_state()
    state["started"] = state.get("started") or time.strftime("%Y-%m-%d %H:%M:%S")
    state["py"] = PY
    keep_awake()
    log("== cf_e11_queue start: %d arms, start-at=%s, until=%s" % (len(arms), a.start_at, a.until))

    if not a.no_wait:
        start = parse_hhmm(a.start_at)
        if datetime.now() < start:
            log("等到 %s ..." % a.start_at)
            while datetime.now() < start:
                keep_awake()
                time.sleep(15)
        wait_for_gpu(a.need_mb)
        log("闸门通过：nature4 未占用，free=%s MB" % gpu_free_mb())

    deadline = parse_hhmm(a.until)
    if deadline <= datetime.now():
        deadline = deadline + timedelta(days=1)

    if not a.eval_only:
        for arm in arms:
            run_arm(arm, state, deadline, a.need_mb)
            save_state(state)
            if datetime.now() >= deadline:
                log("到达截止线 %s，停止" % a.until)
                break

    for ev in EVALS:
        run_eval(ev[0], ev[1], ev[2], ev[3], state)
        save_state(state)

    log("== cf_e11_queue end")
    return 0


if __name__ == "__main__":
    sys.exit(main())