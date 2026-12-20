# -*- coding: utf-8 -*-
"""CF P3 GPU 队列（E7 CNN2d 对照 / E9 R3 第三参考态 / E10 种子补齐）。

由 Windows 计划任务在 04:00 拉起；启动后：
  1) 等到 --start-at（默认 04:00）
  2) 等 nature4 的 python 进程全部退出（nature4 优先，GPU 让路）
  3) 等 GPU 空闲显存 >= --need-mb（默认 3200 MB）
  4) 逐臂训练（已有 experiments/<name>/model.pt 的臂跳过 = 断点续跑）
  5) 每组训完跑 analyze_grid 评测，json 落 outputs/

E7  CNN2d（纯 L2, w_spectral=0）: R1 × s0,s1,s2 + R2 × s0,s1,s2   （6 臂，--arch cnn）
E9  R3（kf=6, 12 train / 12 test 窗, seed 0）: λ ∈ {0, 0.003, 0.01, 0.03}（4 臂）
E10 种子补齐: R1 _seed_lam{0p003,0p01,0p03}_s3/s4（6）
              R2 _r2dose_lam{0p003,0p01,0p03}_s3/s4（6）          （12 臂）

用法：
  E:\\PY\\python.exe cf_p3_queue.py --dry-run            # 只打印命令
  E:\\PY\\python.exe cf_p3_queue.py --start-at 04:00 --until 23:30
  E:\\PY\\python.exe cf_p3_queue.py --only e7 --eval-only # 只评测
日志: logs/cf_p3_queue_20261219.log ；状态: outputs/cf-p3-queue-state.json
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta

ROOT = r"E:\OneDrive\Desktop\workbuddy\research\dir04"
# 2026-12-19 14:50：E:\PY\python.exe（torch 2.5.1+cu121）的 torch.fft.rfft2 在 CUDA 上 0xC0000005 崩
# （venv 的 torch 2.6.0+cu124 rfft2 正常）→ 剩余 E9/E10 臂 + 全部评测改用 venv python。
# 已完成的 6 个 E7 CNN2d 臂是 E:\PY 跑的（CNN 只用 conv，不碰 fft）。
PY = r"E:\venv_fno_cu124\Scripts\python.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, "logs")
LOG = os.path.join(LOGDIR, "cf_p3_queue_20261219.log")
STATE = os.path.join(HERE, "outputs", "cf-p3-queue-state.json")
ENV = dict(os.environ)
ENV["PYTHONPATH"] = ROOT + ";" + os.path.join(ROOT, "supplementary", "repro_pack", "code")
ENV["PYTHONUTF8"] = "1"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------------------------------------------------------- arm 定义
R1_STATE = os.path.join(ROOT, "data", "state_R1_N256.npz")
R2_STATE = os.path.join(ROOT, "data", "state_R2_N256.npz")
R3_STATE = os.path.join(ROOT, "data", "state_R3_N256.npz")


def _base_args(state, n_train=40, n_test=40, win_gap=12650, burn_in=10000,
               roll_steps=50, w_spectral=0.0, seed=0, arch="fno"):
    a = ["--N", "256", "--nu", "0.001", "--dt", "0.001",
         "--n-train", str(n_train), "--train-steps", "800",
         "--n-save", "51", "--n-test", str(n_test), "--test-steps", "4000",
         "--epochs", "20", "--batch", "8", "--lr", "0.001",
         "--width", "32", "--modes", "32", "--conserve", "none",
         "--roll-steps", str(roll_steps), "--augment", "--loss-band", "4,24",
         "--eval-mode", "onestep", "--from-state", state,
         "--frame-stride", "20", "--win-gap", str(win_gap), "--burn-in", str(burn_in),
         "--w-spectral", ("%g" % w_spectral), "--seed", str(seed), "--deterministic"]
    if arch != "fno":
        a += ["--arch", arch]
    return a


def build_arms():
    arms = []
    # E7: CNN2d × {R1, R2} × seeds 0,1,2（纯 L2）
    for st, tag in ((R1_STATE, "R1"), (R2_STATE, "R2")):
        for s in (0, 1, 2):
            arms.append({"group": "e7", "name": "_cf_cnn_%s_s%d" % (tag, s),
                         "args": _base_args(st, seed=s, arch="cnn",
                                            roll_steps=50 if tag == "R1" else 0)})
    # E9: R3 4 剂量（seed 0, roll 50 与 R1 dose 家族一致）
    for lam, tg in ((0.0, "0"), (0.003, "0p003"), (0.01, "0p01"), (0.03, "0p03")):
        arms.append({"group": "e9", "name": "_cf_r3_lam" + tg,
                     "args": _base_args(R3_STATE, n_train=12, n_test=12, win_gap=3000,
                                        burn_in=2000, roll_steps=50,
                                        w_spectral=lam, seed=0)})
    # E10: R1 / R2 剂量家族补 s3,s4
    for lam, tg in ((0.003, "0p003"), (0.01, "0p01"), (0.03, "0p03")):
        for s in (3, 4):
            arms.append({"group": "e10", "name": "_seed_lam%s_s%d" % (tg, s),
                         "args": _base_args(R1_STATE, roll_steps=50,
                                            w_spectral=lam, seed=s)})
            arms.append({"group": "e10", "name": "_r2dose_lam%s_s%d" % (tg, s),
                         "args": _base_args(R2_STATE, roll_steps=0,
                                            w_spectral=lam, seed=s)})
    return arms


EVALS = [
    ("e7_r1", 4, ["_cf_cnn_R1_s0", "_cf_cnn_R1_s1", "_cf_cnn_R1_s2"], "outputs/cf-e7-cnn-r1.json"),
    ("e7_r2", 5, ["_cf_cnn_R2_s0", "_cf_cnn_R2_s1", "_cf_cnn_R2_s2"], "outputs/cf-e7-cnn-r2.json"),
    ("e9_r3", 6, ["_cf_r3_lam0", "_cf_r3_lam0p003", "_cf_r3_lam0p01", "_cf_r3_lam0p03"], "outputs/cf-e9-r3.json"),
    ("e10_r1", 4, ["_seed_lam0p003_s3", "_seed_lam0p003_s4", "_seed_lam0p01_s3",
                   "_seed_lam0p01_s4", "_seed_lam0p03_s3", "_seed_lam0p03_s4"], "outputs/cf-e10-seeds-r1.json"),
    ("e10_r2", 5, ["_r2dose_lam0p003_s3", "_r2dose_lam0p003_s4", "_r2dose_lam0p01_s3",
                   "_r2dose_lam0p01_s4", "_r2dose_lam0p03_s3", "_r2dose_lam0p03_s4"], "outputs/cf-e10-seeds-r2.json"),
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
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # CONTINUOUS | SYSTEM_REQUIRED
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
    """nature4 的 python 进程是否还在（CommandLine 含 nature4，但排除 keep_awake 心跳进程）。"""
    ps = ("(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
          "$_.CommandLine -like '*nature4*' -and $_.CommandLine -notlike '*keep_awake*' } | Measure-Object).Count")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=60)
        return int((r.stdout or "0").strip().splitlines()[-1]) > 0
    except Exception:
        return False


def wait_for_gpu(need_mb):
    """等 nature4 退出 + GPU 显存够。返回 True/False。"""
    t0 = time.time()
    said = False
    while True:
        keep_awake()
        if nature4_busy():
            if not said or (time.time() - t0) % 600 < 31:
                log("    nature4 仍占 GPU，等它退出（已等 %.0f min）" % ((time.time() - t0) / 60))
            said = True
            time.sleep(60)
            continue
        free = gpu_free_mb()
        if free < 0 or free >= need_mb:
            return True
        log("    等显存：free=%d MB < %d，60s 后重试" % (free, need_mb))
        time.sleep(60)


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


# ---------------------------------------------------------------- run


def run_arm(arm, state, deadline, need_mb):
    name = arm["name"]
    out = os.path.join(ROOT, "experiments", name)
    mp = os.path.join(out, "model.pt")
    if os.path.exists(mp):
        log("[skip] %s 已有 model.pt" % name)
        return "skip"
    left = (deadline - datetime.now()).total_seconds() / 60.0
    if left < 8:
        log("[late] %s 跳过：剩余 %.0f min < 8 min" % (name, left))
        return "late"
    if not wait_for_gpu(need_mb):
        return "gpu"
    os.makedirs(LOGDIR, exist_ok=True)
    arm_log = os.path.join(LOGDIR, name + ".train.log")
    cmd = [PY, "train.py"] + arm["args"] + ["--out", out]
    log("[run ] %s" % name)
    t0 = time.time()
    rc = None
    try:
        with open(arm_log, "a", encoding="utf-8", errors="replace") as lf:
            lf.write("\n===== %s | %s\n" % (time.strftime("%m-%d %H:%M:%S"), " ".join(cmd)))
            rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                                env=ENV, timeout=max(1200, min(4 * 3600, left * 60 - 30))).returncode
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


def run_eval(ev, state):
    tag, kf, arms, reljson = ev
    jp = os.path.join(ROOT, reljson)
    if os.path.exists(jp):
        log("[skip-eval] %s 已有 %s" % (tag, reljson))
        return "skip"
    have = [a for a in arms if os.path.exists(os.path.join(ROOT, "experiments", a, "model.pt"))]
    if not have:
        log("[eval-skip] %s 无可用臂" % tag)
        return "none"
    cmd = [PY, "analyze_grid.py", "--arms"] + have + ["--kf", str(kf), "--knu", "21",
                                                      "--json", jp]
    el = os.path.join(LOGDIR, "eval_%s.log" % tag)
    log("[eval] %s: %d 臂 kf=%d" % (tag, len(have), kf))
    t0 = time.time()
    with open(el, "w", encoding="utf-8", errors="replace") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                            env=ENV, timeout=3 * 3600).returncode
    state["evals"][tag] = {"rc": rc, "min": round((time.time() - t0) / 60.0, 1),
                           "arms": have, "json": reljson}
    log("[eval-done] %s rc=%s %.1f min" % (tag, rc, (time.time() - t0) / 60.0))
    return "ok" if rc == 0 else "fail"


def another_instance():
    """是否已有另一个 cf_p3_queue.py 在跑（防止计划任务/补跑重复起第二个实例）。"""
    ps = ("(Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' -and "
          "$_.CommandLine -like '*cf_p3_queue.py*' } | ForEach-Object { $_.ProcessId }) -join ' '")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=60)
        pids = [int(x) for x in (r.stdout or "").split() if x.strip().isdigit()]
        return any(p != os.getpid() for p in pids)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-at", default="04:00", help="在哪一刻之后才开始（HH:MM，今天）")
    ap.add_argument("--until", default="23:30", help="截止线（HH:MM，今天）；过线跳过剩余臂")
    ap.add_argument("--only", default="", help="逗号分隔：e7,e9,e10")
    ap.add_argument("--need-mb", type=int, default=3200)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-wait", action="store_true", help="跳过 start-at / 等 nature4 闸门（手工在前台跑）")
    a = ap.parse_args()

    arms = build_arms()
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    if only:
        arms = [x for x in arms if x["group"] in only]
    if a.dry_run:
        for x in arms:
            print(x["group"], x["name"], " ".join(x["args"][:4]), "...", " ".join(x["args"][-16:]))
        for ev in EVALS:
            print("EVAL", ev[0], ev[1], ev[2])
        return 0

    if not a.eval_only and another_instance():
        log("另一个 cf_p3_queue.py 实例在跑 → 本实例退出（防重复）")
        return 0

    state = load_state()
    state["started"] = state.get("started") or time.strftime("%Y-%m-%d %H:%M:%S")
    state["py"] = PY
    state.setdefault("py_runs", []).append({"py": PY, "at": time.strftime("%m-%d %H:%M:%S")})
    keep_awake()
    log("== cf_p3_queue start: %d arms, only=%s, start-at=%s, until=%s" % (len(arms), only or "all",
                                                                           a.start_at, a.until))

    if not a.no_wait:
        start = parse_hhmm(a.start_at)
        if datetime.now() < start:
            log("等到 %s ..." % a.start_at)
            while datetime.now() < start:
                keep_awake()
                time.sleep(20)
        # 闸门：nature4 退出 + 显存够
        wait_for_gpu(a.need_mb)
        log("闸门通过：nature4 已退出，free=%s MB" % gpu_free_mb())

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

    # 评测：只评组内臂都已有 model.pt 的（或至少部分存在 → 仍评测已有部分）
    if not only:
        for ev in EVALS:
            run_eval(ev, state)
            save_state(state)
    else:
        for ev in EVALS:
            if any(x["group"] == ev[0].split("_")[0] for x in arms):
                run_eval(ev, state)
                save_state(state)

    log("== cf_p3_queue end")
    return 0


if __name__ == "__main__":
    sys.exit(main())