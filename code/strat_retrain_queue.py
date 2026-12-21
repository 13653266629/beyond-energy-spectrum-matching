"""P0-2 全量重训队列：读取既有实验的 metrics.json 配置，切换到能量分层缓存，重跑训练。

特点：
  - 不修改原实验目录；输出到 experiments/_strat_<原名>/；
  - 已存在 _strat_*/metrics.json 的臂自动跳过（断点续跑友好）；
  - 多 worker 并行（默认 2；每个 FNO 进程约 1.6 GB VRAM、~1.1 GB RAM）；
  - 每个臂单独日志到 outputs/dir04-audit-20261220/strat_retrain_logs/。
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = r"E:\venv_fno_cu124\Scripts\python.exe"
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(ROOT)), "outputs",
                       "dir04-audit-20261220", "strat_retrain_logs")

FLAG_TRUE = {"augment", "pf_ckpt", "pf_amp", "no_cache", "deterministic"}
PATH_OPTS = {"from_state": "--from-state", "init_from": "--init-from",
             "test_subset": "--test-subset", "data_cache": "--data-cache"}
NAME_MAP = {
    "N": "--N", "nu": "--nu", "dt": "--dt", "n_train": "--n-train",
    "train_steps": "--train-steps", "n_save": "--n-save", "n_test": "--n-test",
    "test_steps": "--test-steps", "epochs": "--epochs", "batch": "--batch",
    "lr": "--lr", "width": "--width", "modes": "--modes", "arch": "--arch",
    "conserve": "--conserve", "roll_steps": "--roll-steps",
    "pf_epochs": "--pf-epochs", "pf_k": "--pf-k", "pf_batch": "--pf-batch",
    "pf_lr_scale": "--pf-lr-scale", "pf_objective": "--pf-objective",
    "pf_w_flux": "--pf-w-flux", "pf_w_mse": "--pf-w-mse",
    "pf_stat_band": "--pf-stat-band", "pf_w_time": "--pf-w-time",
    "pf_rho_lag": "--pf-rho-lag", "pf_w_flat": "--pf-w-flat",
    "pf_w_step": "--pf-w-step", "frame_stride": "--frame-stride",
    "win_gap": "--win-gap", "burn_in": "--burn-in",
    "data_ckpt_every": "--data-ckpt-every", "w_spectral": "--w-spectral",
    "w_flux": "--w-flux", "loss_band": "--loss-band",
    "eval_mode": "--eval-mode", "seed": "--seed",
}


def build_cmd(cfg: dict, out_dir: str, data_cache: str) -> list[str]:
    cmd = [PY, os.path.join(ROOT, "train.py")]
    for k, flag in NAME_MAP.items():
        if k in cfg and cfg[k] is not None:
            cmd += [flag, str(cfg[k])]
    for k in FLAG_TRUE:
        if cfg.get(k):
            cmd.append("--" + k.replace("_", "-"))
    # deterministic false 需要显式 --no-deterministic（argparse 默认 True）
    if cfg.get("deterministic") is False:
        cmd.append("--no-deterministic")
    if cfg.get("test_subset"):
        cmd += ["--test-subset", str(cfg["test_subset"])]
    if cfg.get("from_state"):
        cmd += ["--from-state", str(cfg["from_state"])]
    if cfg.get("init_from"):
        cmd += ["--init-from", str(cfg["init_from"])]
    # 仅重写数据缓存与输出目录；其余参数逐字来自原实验配置
    # 跳过训练期 onestep 监控评测（每臂约 18 min CPU）：主判决读数统一由
    # analyze_grid.py / eval_free.py 的自由推演评测给出（见论文 Methods/Limitations）。
    return cmd + ["--skip-eval", "--data-cache", data_cache, "--out", out_dir]


def run_one(job: dict, lock: threading.Lock) -> dict:
    src = os.path.join(ROOT, "experiments", job["source"])
    new_name = "_strat_" + job["source"].lstrip("_")
    out_dir = os.path.join(ROOT, "experiments", new_name)
    met = os.path.join(out_dir, "metrics.json")
    if os.path.exists(met) and os.path.exists(os.path.join(out_dir, "model.pt")):
        return {"source": job["source"], "status": "skip_done"}
    os.makedirs(LOG_DIR, exist_ok=True)
    log = os.path.join(LOG_DIR, new_name + ".train.log")
    with open(os.path.join(src, "metrics.json"), encoding="utf-8") as f:
        cfg = json.load(f)["config"]
    cfg.update(job.get("overrides", {}))
    cmd = build_cmd(cfg, out_dir, job["data_cache"])
    t0 = time.time()
    with lock:
        print(f"[{time.strftime('%H:%M:%S')}] start {job['source']} -> {new_name}", flush=True)
    env = os.environ.copy(); env["PYTHONUNBUFFERED"] = "1"
    with open(log, "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
    dt = time.time() - t0
    ok = rc == 0 and os.path.exists(met)
    with lock:
        print(f"[{time.strftime('%H:%M:%S')}] {'DONE' if ok else 'FAIL rc=%s' % rc} "
              f"{job['source']} {dt/60:.1f} min", flush=True)
    return {"source": job["source"], "status": "done" if ok else f"fail_rc{rc}",
            "seconds": round(dt, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    with open(a.manifest, encoding="utf-8") as f:
        jobs = json.load(f)
    lock = threading.Lock()
    results = []

    def _keep_awake():
        try:
            while True:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
                time.sleep(60)
        except Exception:
            pass

    threading.Thread(target=_keep_awake, daemon=True).start()
    # 按 manifest 顺序取任务；线程池并发，结果按完成记录
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_one, j, lock) for j in jobs]
        for fu in futs:
            results.append(fu.result())
    summary = {"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "results": results}
    with open(a.manifest.replace(".json", ".result.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("ALL DONE", summary, flush=True)


if __name__ == "__main__":
    main()
