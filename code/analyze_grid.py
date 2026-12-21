"""取舍前沿：**一次自由推演**同时算出四项读数，并画成 SVG。

为什么单独写
------------
`analyze_pf.py` / `diag_free_activity.py` / `diag_free_temporal.py` 各自跑一遍自由推演，
三个加起来是 3 倍成本。本脚本一次跑完，同时给出：

  1) 空间：M4_free（能谱偏差）、M5_free（通量偏差）——口径与 eval_free 完全一致
  2) 时间：rho(Delta)，Delta <= max_lag（模型一步 = 一帧距 = 20 求解器步，与真值相邻帧可直接比）
  3) 步长：相邻帧相对变化（再除真值）
  4) 间歇性：平坦度 F = <(w-<w>)^4> / <(w-<w>)^2>^2

**为什么要一起看**：实测这四项之间是取舍（买平坦度就赔通量），
任何只报其中一项的评测都会把"换了一个维度去变差"读成"变好"。

用法
----
  python analyze_grid.py --arms _axb_spec_0 _pfs_wf0.3 _gridB_s0 --kf 4 --knu 21
  python analyze_grid.py --arms ... --svg ../outputs/dir04-frontier.svg --json logs/grid.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from models import FNO2d, CNN2d                                 # noqa: E402
from train import radial_flux_t, radial_spectrum_t              # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# 真值地板（采样下限）。R1 = 0.0329 / 0.0250；R2 = 0.0300 / 0.0236
# 真值参考。平坦度是**四次矩，对稀有事件极敏感**：实测 R1 的 tr=7.35 / te=8.26 /
# tr+te=7.80，**逐窗 std 约 3.0、范围 [3.3, 19]**。旧值 6.31 是"只取 10 窗"的低估。
FLOOR_M4, FLOOR_M5 = 0.0329, 0.0250
FLOOR_FLAT = 7.80            # tr+te 全帧；参考态的平坦度本身散布很大，比它时要带误差棒
FLOOR_FLAT_STD = 3.00        # 逐窗 std，用于判显著性（SE = std/sqrt(40) ≈ 0.47）


def _flat(f: torch.Tensor) -> float:
    """平坦度（峰度）。**先乘再 clamp**——先 clamp 再平方会在 float32 下溢成 0。"""
    x = f.flatten()
    x = x - x.mean()
    m2 = (x ** 2).mean()
    m4 = (x ** 4).mean()
    return float(m4 / (m2 * m2).clamp_min(1e-30))


def _rho(windows: list, max_lag: int) -> list:
    """**按窗口分组**算 rho(Delta)。绝不能把窗口首尾相接：跨窗假配对会不对称地压低它。"""
    out = []
    for d in range(max_lag + 1):
        num, den = 0.0, 0.0
        for seq in windows:
            if len(seq) - d <= 0:
                continue
            xs = []
            for f in seq:
                a = f.flatten()
                xs.append(a - a.mean())
            for t in range(len(xs) - d):
                a, b = xs[t], xs[t + d]
                num += float((a * b).sum())
                den += float(a.norm() * b.norm()) + 1e-30
        out.append(num / max(den, 1e-30))
    return out


def _load(arm: str):
    ck = torch.load(os.path.join(HERE, "experiments", arm, "model.pt"),
                    map_location=DEV, weights_only=False)
    cfg = ck["config"]
    key = (f"win_{os.path.basename(cfg['from_state']).replace('.npz', '')}"
           f"_ntr{cfg['n_train']}_nte{cfg['n_test']}_sv{cfg['n_save']}"
           f"_fs{cfg['frame_stride']}_gap{cfg['win_gap']}_bi{cfg['burn_in']}.npz")
    if cfg.get("data_cache"):
        key = cfg["data_cache"]   # 绝对路径；os.path.join(HERE,'data',abs) 在 Windows 下返回 abs
    return key, cfg, ck


def measure(arm: str, free_steps: int, n_win: int, kf: int, knu: int,
            max_lag: int, guard: float = 100.0) -> dict:
    key, cfg, ck = _load(arm)
    scale = float(ck["scale"])
    d = np.load(os.path.join(HERE, "data", key))
    tr, te = d["tr"], d["te"]
    kmax = int(cfg["N"]) // 2
    lo, hi = max(2 * kf, 2), max(2 * kf + 1, min(int(0.8 * knu), kmax))

    # 参照统计（与 eval_free 同口径：先对窗内帧平均、再对窗平均）
    ea = np.zeros(kmax + 1)
    pa = np.zeros(kmax + 1)
    n_ref = 0
    with torch.no_grad():
        for seq in (tr, te):
            for i in range(seq.shape[0]):
                x = torch.from_numpy(seq[i] / scale).to(DEV).unsqueeze(1)
                ea += radial_spectrum_t(x).mean(0).cpu().numpy()[:kmax + 1]
                pa += radial_flux_t(x).mean(0).cpu().numpy()[:kmax + 1]
                n_ref += 1
    ek_ref, pz_ref = ea / n_ref, pa / n_ref

    if cfg.get("arch", "fno") == "cnn":
        model = CNN2d(width=cfg["width"], depth=6).to(DEV)
    else:
        model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4).to(DEV)
    model.load_state_dict(ck["model"])
    model.eval()

    n_burn = int(free_steps * 0.5)
    ek_a = np.zeros(kmax + 1)
    pz_a = np.zeros(kmax + 1)
    wins, steps, flats = [], [], []
    n_ok = 0
    for i in range(min(n_win, te.shape[0])):
        f = torch.from_numpy(te[i:i + 1, :1] / scale).to(DEV)
        se = np.zeros(kmax + 1)
        sp = np.zeros(kmax + 1)
        rels, fl, seqf = [], [], []
        m = 0
        blew = False
        with torch.no_grad():
            for t in range(free_steps):
                f2 = model(f)
                if not bool(torch.isfinite(f2).all()) or float(f2.abs().max()) > guard:
                    blew = True
                    break
                rels.append(float((f2 - f).abs().mean()) / (float(f.abs().mean()) + 1e-30))
                if t >= n_burn:
                    se += radial_spectrum_t(f2)[0].cpu().numpy()[:kmax + 1]
                    sp += radial_flux_t(f2)[0].cpu().numpy()[:kmax + 1]
                    fl.append(_flat(f2))
                    seqf.append(f2)
                    m += 1
                f = f2
        if blew or m == 0:
            continue
        ek_a += se / m
        pz_a += sp / m
        wins.append(seqf)
        steps.append(float(np.mean(rels)))
        flats.append(float(np.mean(fl)))
        n_ok += 1

    total = min(n_win, te.shape[0])
    if n_ok == 0:
        return {"arm": arm, "alive": 0, "n": total, "M4": None, "M5": None,
                "rho8": None, "step": None, "flat": None, "lo": lo, "hi": hi}

    ek, pz = ek_a / n_ok, pz_a / n_ok
    band = slice(lo, hi + 1)
    valid = (ek_ref[band] > 1e-8 * ek_ref.max()) & (ek[band] > 0)
    m4 = (float(np.mean(np.abs(np.log(ek[band][valid]) - np.log(ek_ref[band][valid]))))
          if valid.any() else float("nan"))
    denom = float(np.sqrt(np.mean(pz_ref[band] ** 2)))
    m5 = float(np.mean(np.abs(pz[band] - pz_ref[band])) / max(denom, 1e-30))

    # ---- 2.1 带外偏差（2026-10-07 加）：低波数 k<lo 与高波数 k>hi ----
    # 用途：验证「带内 vs 带外」盲区是否系统性存在（原文只有 1 例）。
    def _logdev(sl):
        v = (ek_ref[sl] > 1e-8 * ek_ref.max()) & (ek[sl] > 0)
        if not v.any():
            return float("nan")
        return float(np.mean(np.abs(np.log(ek[sl][v]) - np.log(ek_ref[sl][v]))))

    m4_out_lo = _logdev(slice(1, lo))
    m4_out_hi = _logdev(slice(hi + 1, kmax + 1))
    ratio_lo = (m4_out_lo / m4) if (m4 and m4 == m4 and m4 > 0) else float("nan")
    ratio_hi = (m4_out_hi / m4) if (m4 and m4 == m4 and m4 > 0) else float("nan")

    return {"arm": arm, "alive": n_ok, "n": total, "M4": m4, "M5": m5,
            "rho8": _rho(wins, max_lag)[min(8, max_lag)],
            "step": float(np.mean(steps)), "flat": float(np.mean(flats)),
            "lo": lo, "hi": hi,
            "M4_out_lo": m4_out_lo, "M4_out_hi": m4_out_hi,
            "ratio_lo": ratio_lo, "ratio_hi": ratio_hi}


def truth_ref(arm_for_key: str, max_lag: int) -> dict:
    """真值自身的步长 / rho(8) / 平坦度（取相邻帧）。M4/M5 对真值无意义，留 nan。"""
    key, cfg, ck = _load(arm_for_key)
    scale = float(ck["scale"])
    te = np.load(os.path.join(HERE, "data", key))["te"]
    wins, steps, flats = [], [], []
    for i in range(te.shape[0]):
        x = torch.from_numpy(te[i] / scale).to(DEV).unsqueeze(1)
        seq = [x[t:t + 1] for t in range(x.shape[0])]
        wins.append(seq)
        for t in range(len(seq) - 1):
            a, b = seq[t], seq[t + 1]
            steps.append(float((b - a).abs().mean()) / (float(a.abs().mean()) + 1e-30))
        for t in range(len(seq) // 2, len(seq)):
            flats.append(_flat(seq[t]))
    n = te.shape[0]
    return {"arm": "[真值·相邻帧]", "alive": n, "n": n, "M4": float("nan"),
            "M5": float("nan"), "rho8": _rho(wins, max_lag)[min(8, max_lag)],
            "step": float(np.mean(steps)), "flat": float(np.mean(flats))}


def _svg(rows: list, path: str) -> None:
    """散点：x = M5 / 地板，y = rho(8)；点色按平坦度偏离真值的程度。

    ⚠️ 真值 ρ(8) **从 rows 里取**（真值行），不要写死常量——否则改了数据以后图上那条
    参考线会悄悄对不上。旧版写死过 0.878，就是这种坑。
    """
    pts = [r for r in rows if isinstance(r.get("M4"), float) and r["M4"] == r["M4"]]
    TR_RHO = next((float(r["rho8"]) for r in rows
                   if str(r.get("arm", "")).startswith("[真值") and r.get("rho8") is not None),
                  0.881)
    W, H = 780, 560
    L, R, T, B = 88, 276, 54, 68
    pw, ph = W - L - R, H - T - B
    xs = [r["M5"] / FLOOR_M5 for r in pts] or [1.0]
    ys = [r["rho8"] for r in pts] or [0.0]
    x1 = max(max(xs) * 1.18, 3.0)
    y0, y1 = min(min(ys) - 0.22, -0.12), 1.06

    def sx(v):
        return L + (v / x1) * pw

    def sy(v):
        return T + ph - (v - y0) / (y1 - y0) * ph

    s = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" '
         f'role="img" aria-label="space-time-intermittency frontier">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="26" font-family="sans-serif" font-size="14" font-weight="500" '
         f'fill="#2C2C2A">取舍前沿：空间（通量） vs 时间（自相关）；颜色 = 间歇性偏离</text>',
         f'<text x="{L}" y="43" font-family="sans-serif" font-size="11" fill="#5F5E5A">'
         f'左下角 = 两项都好。真值：x=1.0、y={TR_RHO:.3f}、平坦度 {FLOOR_FLAT:.2f}'
         f'（±{FLOOR_FLAT_STD:.1f} 逐窗散布）</text>']
    for gx in np.linspace(0, x1, 6):
        s.append(f'<line x1="{sx(gx):.1f}" y1="{T}" x2="{sx(gx):.1f}" y2="{T + ph}" stroke="#EFEDE8"/>')
        s.append(f'<text x="{sx(gx):.1f}" y="{T + ph + 16}" text-anchor="middle" '
                 f'font-family="sans-serif" font-size="10" fill="#888780">{gx:.0f}x</text>')
    for gy in np.linspace(y0, y1, 6):
        s.append(f'<line x1="{L}" y1="{sy(gy):.1f}" x2="{L + pw}" y2="{sy(gy):.1f}" stroke="#EFEDE8"/>')
        s.append(f'<text x="{L - 8}" y="{sy(gy) + 3:.1f}" text-anchor="end" '
                 f'font-family="sans-serif" font-size="10" fill="#888780">{gy:.2f}</text>')
    s.append(f'<line x1="{L}" y1="{T + ph}" x2="{L + pw}" y2="{T + ph}" stroke="#B4B2A9"/>')
    s.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{T + ph}" stroke="#B4B2A9"/>')
    s.append(f'<text x="{L + pw / 2:.0f}" y="{H - 26}" text-anchor="middle" '
             f'font-family="sans-serif" font-size="12" fill="#2C2C2A">'
             f'M5_free / floor (flux deviation, left is better)</text>')
    s.append(f'<text x="22" y="{T + ph / 2:.0f}" text-anchor="middle" font-family="sans-serif" '
             f'font-size="12" fill="#2C2C2A" '
             f'transform="rotate(-90 22 {T + ph / 2:.0f})">'
             f'rho(8) (temporal autocorrelation, up is better)</text>')
    s.append(f'<line x1="{L}" y1="{sy(TR_RHO):.1f}" x2="{L + pw}" y2="{sy(TR_RHO):.1f}" '
             f'stroke="#1D9E75" stroke-dasharray="5 4"/>')
    for i, r in enumerate(pts):
        x, y = sx(r["M5"] / FLOOR_M5), sy(r["rho8"])
        dev = abs(r["flat"] - FLOOR_FLAT) / FLOOR_FLAT
        c = "#1D9E75" if dev < 0.15 else ("#EF9F27" if dev < 0.45 else "#E24B4A")
        s.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{c}" fill-opacity="0.85" '
                 f'stroke="#ffffff" stroke-width="1.5"/>')
        s.append(f'<text x="{x + 11:.1f}" y="{y + 4:.1f}" font-family="sans-serif" '
                 f'font-size="10" fill="#2C2C2A">{i + 1}</text>')
    lx = L + pw + 20
    s.append(f'<text x="{lx}" y="{T + 4}" font-family="sans-serif" font-size="11" '
             f'font-weight="500" fill="#2C2C2A">flatness vs truth</text>')
    for k, (lab, col) in enumerate([("< 15%", "#1D9E75"), ("15-45%", "#EF9F27"),
                                    ("> 45%", "#E24B4A")]):
        yy = T + 22 + k * 18
        s.append(f'<circle cx="{lx + 6}" cy="{yy - 4}" r="6" fill="{col}"/>')
        s.append(f'<text x="{lx + 18}" y="{yy}" font-family="sans-serif" font-size="10" '
                 f'fill="#5F5E5A">{lab}</text>')
    s.append(f'<text x="{lx}" y="{T + 96}" font-family="sans-serif" font-size="11" '
             f'font-weight="500" fill="#2C2C2A">index -> arm</text>')
    for k, r in enumerate(pts):
        s.append(f'<text x="{lx}" y="{T + 112 + k * 14}" font-family="sans-serif" '
                 f'font-size="9" fill="#5F5E5A">{k + 1}  {r["arm"][:24]}</text>')
    s.append('</svg>')
    d0 = os.path.dirname(path)
    if d0:
        os.makedirs(d0, exist_ok=True)
    open(path, "w", encoding="utf-8").write("\n".join(s))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--free-steps", dest="free_steps", type=int, default=300)
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--kf", type=int, default=4)
    ap.add_argument("--knu", type=int, default=21)
    ap.add_argument("--max-lag", dest="max_lag", type=int, default=8)
    ap.add_argument("--svg", type=str, default="")
    ap.add_argument("--json", type=str, default="")
    ap.add_argument("--from-json", dest="from_json", type=str, default="",
                    help="直接从已保存的 JSON 重画 SVG，**不重跑自由推演**（省 20+ 分钟）")
    a = ap.parse_args()

    if a.from_json:
        rows = json.load(open(a.from_json, encoding="utf-8"))
        for r in rows:
            for k in ("M4", "M5", "rho8", "step", "flat"):
                if isinstance(r.get(k), str) and r[k] not in ("nan",):
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        r[k] = None
        if a.svg:
            _svg(rows, a.svg)
            print(f"svg (from json) -> {a.svg}")
        return 0

    tr = truth_ref(a.arms[0], a.max_lag)
    rows = [tr] + [measure(x, a.free_steps, a.windows, a.kf, a.knu, a.max_lag)
                   for x in a.arms]

    band = next((f"[{r['lo']},{r['hi']}]" for r in rows if r.get("lo")), "?")
    print("=" * 100)
    print(f"frontier | free-run {a.free_steps} steps | band {band}")
    print(f"truth: step {tr['step']:.5f}   rho(8)={tr['rho8']:+.3f}   flat {tr['flat']:.2f}")
    print("=" * 100)
    print(f"{'arm':<26}{'alive':>8}{'M4/floor':>10}{'M5/floor':>11}"
          f"{'step/truth':>11}{'rho(8)':>9}{'flatness':>10}")
    print("-" * 100)
    for r in rows:
        if r.get("alive", 0) == 0:
            print(f"{r['arm']:<26}{'0/' + str(r.get('n', '?')):>8}   ** all diverged **")
            continue
        alive = f"{r['alive']}/{r['n']}"
        if r["M4"] != r["M4"]:
            print(f"{r['arm']:<26}{alive:>8}{'-':>10}{'-':>11}"
                  f"{r['step'] / tr['step']:>11.2f}{r['rho8']:>9.3f}{r['flat']:>10.2f}")
            continue
        print(f"{r['arm']:<26}{alive:>8}"
              f"{r['M4'] / FLOOR_M4:>10.1f}{r['M5'] / FLOOR_M5:>11.1f}"
              f"{r['step'] / tr['step']:>11.2f}{r['rho8']:>9.3f}{r['flat']:>10.2f}")
    print("-" * 100)
    print("truth is 1.00 / rho(8)=%.3f / F=%.2f on those axes. No single axis means 'better'."
          % (tr["rho8"], tr["flat"]))
    print("画图：改用 plot_grid_matrix.py（矩阵 + 格内散布），散点会误导（格内散布 >= 格间差异）。")
    if a.svg:
        _svg(rows, a.svg)
        print(f"svg -> {a.svg}")
    if a.json:
        d0 = os.path.dirname(a.json)
        if d0:
            os.makedirs(d0, exist_ok=True)
        json.dump(rows, open(a.json, "w", encoding="utf-8"),
                  indent=2, ensure_ascii=False, default=str)
        print(f"json -> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
