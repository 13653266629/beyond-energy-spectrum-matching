"""The five evaluation metrics — the core measurement instruments of this study.

Conventions
-----------
- Inputs are always real-space vorticity sequences with shape [T, N, N].
- Every metric satisfies one identity: **truth as prediction => metric is exactly 0**.
  The unit tests use only this property as the module's sole (but strongest)
  correctness check.
- Wavenumbers k are binned by integer radius (periodic domain [0, 2*pi)^2).

The five metrics
----------------
M1 short-horizon relative error   rel_l2_series
M2 invariant drift rate           invariant_series / invariant_drift
M3 drift spectrum D(k)            drift_spectrum       <- instrument developed for this study
M4 spectrum deviation             spectrum_deviation
M5 spectral-flux deviation        flux_deviation       <- the main battleground of the decoupling hypothesis
"""

from __future__ import annotations

import numpy as np

from solver2d import SpectralNS2D, SolverConfig

_EPS = 1e-30
_SIM_CACHE: dict[int, SpectralNS2D] = {}


# ------------------------------------------------------------------ internals

def _sim(N: int) -> SpectralNS2D:
    """Reuse the solver's spectral operators so that FFT/dealiasing logic is not
    re-implemented inside the metrics."""
    if N not in _SIM_CACHE:
        _SIM_CACHE[N] = SpectralNS2D(SolverConfig(N=N))
    return _SIM_CACHE[N]


def _put(sim: SpectralNS2D, field: np.ndarray) -> None:
    w = np.fft.fft2(np.asarray(field, dtype=np.float64))
    w[0, 0] = 0.0                     # same convention as the solver: zero mode excluded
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
    """Log deviation |ln a - ln b|; nan when either side is non-positive
    (that shell is not comparable).

    The caller averages over valid shells in a nan-aware way. "Both sides
    non-positive" is also recorded as nan: semantically there is no comparable
    information, and forcing in a 0 or a large number would poison the aggregate.
    In the identity case a == b every positive shell yields exactly 0.
    """
    la = np.where(a > 0, np.log(np.maximum(a, _EPS)), np.nan)
    lb = np.where(b > 0, np.log(np.maximum(b, _EPS)), np.nan)
    return np.abs(la - lb)


def _valid_shells(*specs: np.ndarray, rel: float = 1e-8) -> np.ndarray:
    """Mark the shells where "energy is still meaningful".

    Spectral comparisons need a dynamic-range floor: only shells above
    ~1e-8 times the peak carry numerical meaning; otherwise the reference sits
    at machine-noise level and the ratio produces spurious deviations of order
    1e2. The reference used here is the per-shell maximum across all spectra
    under comparison — if **either side** has discernible energy in a shell,
    that shell must take part (a model that puts no energy somewhere must be
    penalized for it).
    """
    if not specs:
        return np.zeros(0, dtype=bool)
    ref = np.max(np.vstack([np.asarray(s) for s in specs]), axis=0)
    peak = float(np.max(ref)) if ref.size else 0.0
    if peak <= 0:
        return np.zeros_like(ref, dtype=bool)
    return ref > rel * peak


def _log_slope(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least squares against ln y; returns (slope, R^2). Points with y <= 0 are dropped."""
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


# ------------------------------------------------------- M1 short-horizon relative error

def rel_l2_series(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-frame relative L2 error ||pred - truth|| / ||truth||; returns [T]."""
    T = pred.shape[0]
    p = np.asarray(pred, dtype=np.float64).reshape(T, -1)
    g = np.asarray(truth, dtype=np.float64).reshape(T, -1)
    return np.linalg.norm(p - g, axis=1) / np.maximum(np.linalg.norm(g, axis=1), _EPS)


# ------------------------------------------------------- M2 invariant drift rate

def invariant_series(seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E(t) and Z(t) over the whole sequence."""
    E = np.empty(len(seq))
    Z = np.empty(len(seq))
    for i, f in enumerate(seq):
        E[i], Z[i] = _invariants(f)
    return E, Z


def invariant_drift(times: np.ndarray, E: np.ndarray, Z: np.ndarray) -> dict:
    """Invariant drift rates: d lnE/dt, d lnZ/dt, plus in-window relative changes."""
    sE, rE = _log_slope(np.asarray(times), np.asarray(E))
    sZ, rZ = _log_slope(np.asarray(times), np.asarray(Z))
    return {
        "dlnE_dt": sE, "dlnZ_dt": sZ, "r2_E": rE, "r2_Z": rZ,
        "rel_change_E": float(E[-1] / E[0] - 1.0) if E[0] > 0 else float("nan"),
        "rel_change_Z": float(Z[-1] / Z[0] - 1.0) if Z[0] > 0 else float("nan"),
    }


# ------------------------------------------------------------ M3 drift spectrum

def drift_spectrum(pred_seq: np.ndarray, truth_seq: np.ndarray,
                   floor_rel: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """D(k) = mean_t | ln E_pred(k,t) - ln E_gt(k,t) |; returns (ks, D).

    This is the instrument developed for this study: it localizes a failure
    of the form "the invariant is conserved but the physics is wrong" to the
    specific scale bands where it occurs. k starts at 1 (the zero mode is
    meaningless).

    Dynamic range: statistics are accumulated only on shells where at least
    one of E_gt / E_pred exceeds floor_rel x peak (decided per frame).
    Otherwise, when the reference drops to machine-noise level, the result
    contains spurious huge deviations.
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


# ------------------------------------------------------------ M4 spectrum deviation

def spectrum_deviation(pred_seq: np.ndarray, truth_seq: np.ndarray,
                       k_band: tuple[int, int] | None = None,
                       floor_rel: float = 1e-8) -> dict:
    """Log deviation of the time-averaged spectrum E(k).

    Average over time *first*, then compare (a single-frame spectrum is too
    noisy for a meaningful comparison), with a dynamic-range floor applied.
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


# ------------------------------------------------------------ M5 spectral-flux deviation

def flux_deviation(pred_seq: np.ndarray, truth_seq: np.ndarray,
                   k_band: tuple[int, int] | None = None) -> dict:
    """Comparison and deviation of the time-averaged enstrophy flux Pi_Z(k).

    A single-frame flux is extremely noisy; time averaging is mandatory. This
    is the function behind the paper's main-figure panels (wavenumber on the
    x-axis, flux on the y-axis, one line for the reference and one for the model).

    The deviation is normalized by the **RMS of the reference flux**, not by
    sum |Pi_Z|: the flux has positive and negative parts that cancel along k,
    and using a sum of absolute values as the denominator yields spurious
    deviations of order 1e12 when numerator and denominator both tend to zero
    (a trap first exposed by the unit test).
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


# ---------------------------------------------------------------- aggregate

def evaluate_all(pred_seq: np.ndarray, truth_seq: np.ndarray, times: np.ndarray,
                 k_band: tuple[int, int] | None = None) -> dict:
    """Compute all five metrics at once; returns a dict ready for json.dump."""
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
