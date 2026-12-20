"""CFS 项目的五个评测指标 —— 论文的核心测量仪器。

统一约定
--------
- 输入一律是实空间涡量场序列，形状 [T, N, N]。
- 所有指标都满足一条恒等性质：**真值当预测 ⇒ 指标恰为 0**。
  `tests/test_metrics_identity.py` 只用这一条做单元测试，这是本模块唯一
  但最强的正确性检查（M0.5 第 2 步）。
- 波数 k 按整数半径分箱（周期域 [0, 2π)²）。

五个指标（对应 M0 方案第 3.2 节）
--------------------------------
M1 短期相对误差   rel_l2_series
M2 不变量漂移率   invariant_series / invariant_drift
M3 漂移谱 D(k)    drift_spectrum       ← 本项目独创仪器（SQ1 的全部答案）
M4 能谱偏差       spectrum_deviation
M5 谱通量偏差     flux_deviation       ← 分离假说的主战场（SQ2/SQ3）
"""

from __future__ import annotations

import numpy as np

from solver2d import SpectralNS2D, SolverConfig

_EPS = 1e-30
_SIM_CACHE: dict[int, SpectralNS2D] = {}


# ------------------------------------------------------------------ 内部

def _sim(N: int) -> SpectralNS2D:
    """复用求解器的谱算符，避免在指标里重复实现 FFT/去混叠逻辑。"""
    if N not in _SIM_CACHE:
        _SIM_CACHE[N] = SpectralNS2D(SolverConfig(N=N))
    return _SIM_CACHE[N]


def _put(sim: SpectralNS2D, field: np.ndarray) -> None:
    w = np.fft.fft2(np.asarray(field, dtype=np.float64))
    w[0, 0] = 0.0                     # 与求解器一致：零模不参与
    sim.omega_hat = w.astype(np.complex128)


def _spectrum(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sim = _sim(field.shape[-1])
    _put(sim, field)
    return sim.radial_spectrum()


def _flux(field: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sim = _sim(field.shape[-1])
    _put(sim, field)
    return sim.spectral_flux()


def _invariants(field: np.ndarray) -> tuple[float, float]:
    sim = _sim(field.shape[-1])
    _put(sim, field)
    return sim.energy(), sim.enstrophy()


def _log_dev(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """对数偏差 |ln a - ln b|；任一方非正时返回 nan（该壳层不可比）。

    调用方按有效壳层做 nan 感知的平均。"两侧都非正"同样记 nan：
    语义上确实没有可比信息，硬塞一个 0 或一个大数都会污染聚合值。
    恒等情形 a == b 时，所有正壳层给出精确的 0。
    """
    la = np.where(a > 0, np.log(np.maximum(a, _EPS)), np.nan)
    lb = np.where(b > 0, np.log(np.maximum(b, _EPS)), np.nan)
    return np.abs(la - lb)


def _valid_shells(*specs: np.ndarray, rel: float = 1e-8) -> np.ndarray:
    """标出"能量还有意义"的壳层。

    谱比较必须设动态范围下限：高于 ~1e-8 倍峰值以上的壳层才有数值意义，
    否则真值已在机器噪声水平，比值会给出 1e2 量级的假偏差。
    参考量取参与比较的各谱的逐壳层最大值——只要**任一方**在该壳层有
    可辨能量，这个壳层就要参与比较（模型在某处完全不給能量必须被罚）。
    """
    if not specs:
        return np.zeros(0, dtype=bool)
    ref = np.max(np.vstack([np.asarray(s) for s in specs]), axis=0)
    peak = float(np.max(ref)) if ref.size else 0.0
    if peak <= 0:
        return np.zeros_like(ref, dtype=bool)
    return ref > rel * peak


def _log_slope(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """对 ln y 做最小二乘，返回 (斜率, R²)。y <= 0 的点被剔除。"""
    ok = y > 0
    if ok.sum() < 3:
        return float("nan"), float("nan")
    tt, ly = t[ok], np.log(y[ok])
    A = np.vstack([tt, np.ones_like(tt)]).T
    sol, res, *_ = np.linalg.lstsq(A, ly, rcond=None)
    pred = A @ sol
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - ly.mean()) ** 2))
    return float(sol[0]), (1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"))


# ------------------------------------------------------- M1 短期相对误差

def rel_l2_series(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """逐帧相对 L2 误差 ||pred - truth|| / ||truth||，返回 [T]。"""
    T = pred.shape[0]
    p = np.asarray(pred, dtype=np.float64).reshape(T, -1)
    g = np.asarray(truth, dtype=np.float64).reshape(T, -1)
    return np.linalg.norm(p - g, axis=1) / np.maximum(np.linalg.norm(g, axis=1), _EPS)


# ------------------------------------------------------- M2 不变量漂移率

def invariant_series(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """整条序列的 E(t) 与 Z(t)。"""
    E = np.empty(len(seq))
    Z = np.empty(len(seq))
    for i, f in enumerate(seq):
        E[i], Z[i] = _invariants(f)
    return E, Z


def invariant_drift(times: np.ndarray, E: np.ndarray, Z: np.ndarray) -> dict:
    """不变量漂移率：d lnE/dt、d lnZ/dt，以及窗口内相对变化量。"""
    sE, rE = _log_slope(np.asarray(times), np.asarray(E))
    sZ, rZ = _log_slope(np.asarray(times), np.asarray(Z))
    return {
        "dlnE_dt": sE, "dlnZ_dt": sZ, "r2_E": rE, "r2_Z": rZ,
        "rel_change_E": float(E[-1] / E[0] - 1.0) if E[0] > 0 else float("nan"),
        "rel_change_Z": float(Z[-1] / Z[0] - 1.0) if Z[0] > 0 else float("nan"),
    }


# ------------------------------------------------------------ M3 漂移谱

def drift_spectrum(pred_seq: np.ndarray, truth_seq: np.ndarray,
                   floor_rel: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """D(k) = mean_t | ln E_pred(k,t) - ln E_gt(k,t) |，返回 (ks, D)。

    这是本项目独创的仪器：把"守恒量守住了但物理错了"这类失败，
    按波数定位到具体的尺度区间。k 从 1 开始（零模无意义）。

    动态范围：只在 E_gt 或 E_pred 至少一方高于 floor_rel × 峰值 的壳层上
    统计（逐帧判定）。否则真值落到机器噪声水平时会给出虚假的巨大偏差。
    """
    ks = None
    dsum: np.ndarray | None = None
    dcnt: np.ndarray | None = None
    n = 0
    for pf, tf in zip(pred_seq, truth_seq):
        ks, Ep = _spectrum(pf)
        _, Eg = _spectrum(tf)
        a, b = Ep[1:], Eg[1:]
        d = _log_dev(a, b)
        valid = _valid_shells(a, b, rel=floor_rel) & ~np.isnan(d)
        d = np.where(valid, d, 0.0)
        v = valid.astype(np.float64)
        dsum = d if dsum is None else dsum + d
        dcnt = v if dcnt is None else dcnt + v
        n += 1
    if dsum is None:
        return np.arange(1), np.zeros(1)
    D = np.divide(dsum, np.maximum(dcnt, 1.0), out=np.zeros_like(dsum),
                  where=dcnt > 0)
    return ks[1:], D


# ------------------------------------------------------------ M4 能谱偏差

def spectrum_deviation(pred_seq: np.ndarray, truth_seq: np.ndarray,
                       k_band: tuple[int, int] | None = None,
                       floor_rel: float = 1e-8) -> dict:
    """时间平均能谱 E(k) 的对数偏差。

    先对时间取平均再比较（单帧谱太噪，比对单帧没有意义），并设动态范围下限。
    """
    Ep, Eg, n = None, None, 0
    ks = None
    for pf, tf in zip(pred_seq, truth_seq):
        ks, a = _spectrum(pf)
        _, b = _spectrum(tf)
        Ep = a if Ep is None else Ep + a
        Eg = b if Eg is None else Eg + b
        n += 1
    Ep, Eg = Ep / max(n, 1), Eg / max(n, 1)
    a, b = Ep[1:], Eg[1:]
    d = _log_dev(a, b)
    valid = _valid_shells(a, b, rel=floor_rel) & ~np.isnan(d)
    dev = np.where(valid, d, 0.0)
    kk = ks[1:]
    m = valid.copy()
    if k_band:
        m = m & (kk >= k_band[0]) & (kk <= k_band[1])
    band_mean = float(dev[m].mean()) if m.any() else float("nan")
    return {"ks": kk, "E_pred": a, "E_gt": b, "dev": dev,
            "valid": valid, "n_valid": int(valid.sum()),
            "band_mean": band_mean}


# ------------------------------------------------------------ M5 谱通量偏差

def flux_deviation(pred_seq: np.ndarray, truth_seq: np.ndarray,
                   k_band: tuple[int, int] | None = None) -> dict:
    """时间平均拟涡能谱通量 Π_Z(k) 的对比与偏差。

    单帧通量极噪，必须做时间平均；这是论文主图（"横轴波数、纵轴通量，
    真值一条线、模型一条线"）的原始函数。

    偏差归一化用**真值通量的 RMS**而不是 Σ|Π_Z|：
    通量沿波数有正负抵消，用绝对值之和作分母会在分子分母同时趋零时
    给出 1e12 量级的假偏差（这个坑正是单元测试第一次跑出来时发现的）。
    """
    Pz, Tz, n = None, None, 0
    ks = None
    for pf, tf in zip(pred_seq, truth_seq):
        ks, _, a = _flux(pf)
        _, _, b = _flux(tf)
        Pz = a if Pz is None else Pz + a
        Tz = b if Tz is None else Tz + b
        n += 1
    Pz, Tz = Pz / max(n, 1), Tz / max(n, 1)
    if k_band:
        m = (ks >= k_band[0]) & (ks <= k_band[1])
    else:
        m = np.ones_like(ks, dtype=bool)
    if m.any():
        denom = float(np.sqrt(np.mean(Tz[m] ** 2)))
        rel_dev = float(np.mean(np.abs(Pz[m] - Tz[m])) / max(denom, _EPS))
    else:
        rel_dev = float("nan")
    return {"ks": ks, "PiZ_pred": Pz, "PiZ_gt": Tz, "rel_dev": rel_dev}


# ---------------------------------------------------------------- 汇总

def evaluate_all(pred_seq: np.ndarray, truth_seq: np.ndarray, times: np.ndarray,
                 k_band: tuple[int, int] | None = None) -> dict:
    """一次性算出五个指标，返回可直接 json.dump 的 dict。"""
    times = np.asarray(times, dtype=np.float64)
    E_p, Z_p = invariant_series(pred_seq)
    E_g, Z_g = invariant_series(truth_seq)

    m1 = rel_l2_series(pred_seq, truth_seq)
    d_p = invariant_drift(times, E_p, Z_p)
    d_g = invariant_drift(times, E_g, Z_g)
    ks3, D = drift_spectrum(pred_seq, truth_seq)
    m4 = spectrum_deviation(pred_seq, truth_seq, k_band)
    m5 = flux_deviation(pred_seq, truth_seq, k_band)

    return {
        "M1_short_horizon": {
            "rel_l2_mean": float(np.mean(m1)),
            "rel_l2_median": float(np.median(m1)),
            "rel_l2_final": float(m1[-1]),
            "rel_l2_series": [float(v) for v in m1],
        },
        "M2_invariant_drift": {
            "pred": d_p, "truth": d_g,
            "delta_dlnE_dt": d_p["dlnE_dt"] - d_g["dlnE_dt"],
            "delta_dlnZ_dt": d_p["dlnZ_dt"] - d_g["dlnZ_dt"],
        },
        "M3_drift_spectrum": {
            "ks": [int(v) for v in ks3],
            "D": [float(v) for v in D],
            "peak_k": int(ks3[int(np.argmax(D))]) if D.size else 0,
            "max_D": float(np.max(D)) if D.size else 0.0,
        },
        "M4_spectrum_deviation": {
            "ks": [int(v) for v in m4["ks"]],
            "dev": [float(v) for v in m4["dev"]],
            "band_mean": m4["band_mean"],
            "n_valid": m4["n_valid"],
        },
        "M5_flux_deviation": {
            "ks": [int(v) for v in m5["ks"]],
            "PiZ_pred": [float(v) for v in m5["PiZ_pred"]],
            "PiZ_gt": [float(v) for v in m5["PiZ_gt"]],
            "rel_dev": m5["rel_dev"],
        },
    }
