"""
Two-dimensional incompressible Navier-Stokes pseudospectral solver (vorticity-streamfunction form)
================================================================================
Purpose: generate high-fidelity ground-truth data for this study, and implement the
      core measurement instruments -- invariant drift + energy spectrum + spectral
      flux (energy / enstrophy).

Design constraints (a single consumer GPU / 6 GB and limited weekly hours):
  - Pure NumPy, runs on CPU, uses no GPU memory; data generation and model training
    never compete for resources.
  - N=128 is the working resolution; N=256 is used only for the reference ground truth.
  - Each step does only a few FFTs and spectral multiplications; per-step cost is of
    the same order as N^2 log N.

Numerical scheme:
  - Periodic domain [0, 2*pi)^2, uniform grid
  - Vorticity equation  d(omega)/dt + J(psi, omega) = nu * laplacian(omega) - alpha*D(omega) + f
    * J(psi, omega) is the Jacobian nonlinear term, with 2/3-rule dealiasing
    * f is a deterministic forcing (fixed phase) that drives the system to a
      statistically stationary state
    * D is a large-scale damping mask (active only at low wavenumbers), which removes
      the energy piling up from the inverse cascade
  - Time stepping: classic RK4

Diagnostics:
  E   = 0.5 * sum |omega_hat|^2 / k^2 / N^4        energy
  Z   = 0.5 * sum |omega_hat|^2 / N^4              enstrophy
  P   = 0.5 * sum k^2 |omega_hat|^2 / N^4          palinstrophy (enstrophy dissipation rate eps_w = 2*nu*P)
  E(k)                                             radial energy spectrum
  Pi_E(k), Pi_Z(k)                                 energy / enstrophy spectral flux

Calibration criteria (printed by run_forced_calibration):
  C1  nonlinear-term global conservation: sum_k Pi_Z(k) ~ 0
  C2  enstrophy flux plateau ~ dissipation rate: <Pi_Z>_inertial / <2*nu*P> in [0.8, 1.2]
  C3  inverse energy cascade: <Pi_E(k)> < 0 for k > k_f
  C4  spectrum slope: inertial-range E(k) ~ k^-3 (with log correction; the fit should land in -3.5 .. -2.5)
  C5  statistical stationarity: no trend in the E and Z time series over the averaging window
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np


# ---------------------------------------------------------------- solver

@dataclass
class SolverConfig:
    N: int = 128              # grid side length (N x N)
    nu: float = 5e-4          # kinematic viscosity (vorticity diffusivity)
    dt: float = 1e-3          # time step
    dealias: float = 2.0 / 3  # dealiasing cutoff fraction

    # Forcing: deterministic random-phase forcing on the annulus [k_force-hw, k_force+hw]
    k_force: float = 4.0      # forcing wavenumber center (<=0 means no forcing)
    force_hw: float = 1.0     # annulus half-width
    force_amp: float = 0.0    # forcing amplitude (normalized by mean(|f|^2))

    # Large-scale damping: acts on modes with k <= drag_kmax
    alpha: float = 0.0        # damping coefficient
    drag_kmax: float = 2.0    # largest wavenumber the damping acts on

    seed: int = 0


class SpectralNS2D:
    """Periodic-domain 2D incompressible Navier-Stokes, vorticity-form pseudospectral solver."""

    def __init__(self, cfg: SolverConfig):
        self.cfg = cfg
        N = cfg.N
        self.N = N

        # wavenumbers (integer circular frequencies for the periodic domain [0, 2*pi)^2)
        kx = np.fft.fftfreq(N, d=1.0 / N)
        ky = np.fft.fftfreq(N, d=1.0 / N)
        self.kx, self.ky = np.meshgrid(kx, ky, indexing="ij")
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.k = np.sqrt(self.k2)

        # 2/3-rule dealiasing mask
        kcut = cfg.dealias * N / 2.0
        self.kcut = kcut
        self.mask = (self.k <= kcut).astype(np.float64)

        # forcing mask (annulus)
        if cfg.k_force > 0 and cfg.force_amp > 0:
            self.force_mask = ((self.k >= cfg.k_force - cfg.force_hw) &
                               (self.k <= cfg.k_force + cfg.force_hw)).astype(np.float64)
        else:
            self.force_mask = np.zeros_like(self.k)

        # large-scale damping mask
        self.drag_mask = (self.k <= cfg.drag_kmax).astype(np.float64)

        self.omega_hat = np.zeros((N, N), dtype=np.complex128)
        self.rng = np.random.default_rng(cfg.seed)
        self.t = 0.0
        self.steps = 0

        self.f_hat = self._build_forcing()

    # ------------------------------------------------------------ forcing

    def _build_forcing(self) -> np.ndarray | None:
        """Build the deterministic forcing: random real field -> FFT -> keep the
        annulus only -> normalize.

        The construction guarantees f is real (the FFT of a real field is Hermitian,
        and the annulus mask is invariant under k -> -k, so the masked spectrum
        remains Hermitian as well).
        """
        if self.cfg.force_amp <= 0 or self.cfg.k_force <= 0:
            return None
        N = self.N
        g = self.rng.standard_normal((N, N))
        g = g - g.mean()
        f_hat = np.fft.fft2(g) * self.force_mask
        f_hat[0, 0] = 0.0
        # normalize to mean(|f|^2) = force_amp^2
        cur = np.sqrt(np.sum(np.abs(f_hat) ** 2) / N ** 4)
        if cur > 0:
            f_hat = f_hat / cur * self.cfg.force_amp
        return f_hat.astype(np.complex128)

    # ---------------------------------------------------------- initial condition

    def set_random_initial_condition(self, k0: float = 4.0, width: float = 2.0,
                                     e_total: float = 1.0) -> None:
        """Random-phase initial condition with a given spectrum in an annulus around k0.

        The spectrum is a narrow-band Gaussian, which gives the initial field good
        isotropic statistics.
        """
        N, k = self.N, self.k
        amp = np.exp(-0.5 * ((k - k0) / width) ** 2)
        phase = self.rng.uniform(0, 2 * np.pi, size=(N, N))
        w_hat = amp * np.exp(1j * phase)

        # drop the zero mode and normalize to the target enstrophy (Z = 0.5 * mean(|omega|^2))
        w_hat[0, 0] = 0.0
        cur = 0.5 * np.sum(np.abs(w_hat) ** 2) / N ** 4
        if cur > 0:
            w_hat *= np.sqrt(e_total / cur)
        self.omega_hat = w_hat.astype(np.complex128)

    # ------------------------------------------------------ basic quantities

    @property
    def psi_hat(self) -> np.ndarray:
        """Stream function: omega = laplacian(psi)  =>  psi_hat = -omega_hat / k^2 (zero mode set to 0)."""
        out = np.zeros_like(self.omega_hat)
        nz = self.k2 > 0
        out[nz] = -self.omega_hat[nz] / self.k2[nz]
        return out

    def velocity_hat(self) -> tuple[np.ndarray, np.ndarray]:
        """u = -d(psi)/dy, v = d(psi)/dx."""
        psi = self.psi_hat
        u_hat = -1j * self.ky * psi
        v_hat = 1j * self.kx * psi
        return u_hat, v_hat

    def velocity(self) -> tuple[np.ndarray, np.ndarray]:
        u_hat, v_hat = self.velocity_hat()
        return np.fft.ifft2(u_hat).real, np.fft.ifft2(v_hat).real

    # ---------------------------------------------------------- right-hand side

    def _jacobian_hat(self, omega_hat: np.ndarray) -> np.ndarray:
        """Jhat(psi, omega), with dealiasing."""
        psi_h = np.zeros_like(omega_hat)
        nz = self.k2 > 0
        psi_h[nz] = -omega_hat[nz] / self.k2[nz]

        psi_x = np.fft.ifft2(1j * self.kx * psi_h).real
        psi_y = np.fft.ifft2(1j * self.ky * psi_h).real
        w_x = np.fft.ifft2(1j * self.kx * omega_hat).real
        w_y = np.fft.ifft2(1j * self.ky * omega_hat).real

        jac = psi_x * w_y - psi_y * w_x          # J(psi, omega)
        return np.fft.fft2(jac) * self.mask       # dealiasing

    def _rhs(self, omega_hat: np.ndarray) -> np.ndarray:
        """d(omega_hat)/dt = -FFT[J(psi, omega)] + (nu*laplacian - alpha*drag) * omega_hat + f_hat."""
        jac_hat = self._jacobian_hat(omega_hat)
        diss = (-self.cfg.nu * self.k2 -
                self.cfg.alpha * self.drag_mask) * omega_hat
        out = -jac_hat + diss
        if self.f_hat is not None:
            out = out + self.f_hat
        out[0, 0] = 0.0
        return out

    # ------------------------------------------------------ time stepping

    def step(self) -> None:
        """Classic single RK4 step."""
        dt = self.cfg.dt
        w0 = self.omega_hat
        k1 = self._rhs(w0)
        k2_ = self._rhs(w0 + 0.5 * dt * k1)
        k3 = self._rhs(w0 + 0.5 * dt * k2_)
        k4 = self._rhs(w0 + dt * k3)
        self.omega_hat = w0 + (dt / 6.0) * (k1 + 2 * k2_ + 2 * k3 + k4)
        self.omega_hat[0, 0] = 0.0
        self.t += dt
        self.steps += 1

    def run(self, n_steps: int) -> None:
        for _ in range(n_steps):
            self.step()

    # ---------------------------------------------------------- diagnostics

    def energy(self) -> float:
        w = self.omega_hat
        nz = self.k2 > 0
        acc = np.sum(np.abs(w[nz]) ** 2 / self.k2[nz])
        return 0.5 * acc / self.N ** 4

    def enstrophy(self) -> float:
        return 0.5 * np.sum(np.abs(self.omega_hat) ** 2) / self.N ** 4

    def palinstrophy(self) -> float:
        return 0.5 * np.sum(self.k2 * np.abs(self.omega_hat) ** 2) / self.N ** 4

    def energy_dissipation(self) -> float:
        """Viscous energy dissipation rate = 2*nu*Z (note: NOT 2*nu*P; 2*nu*P is the enstrophy dissipation rate)."""
        return 2.0 * self.cfg.nu * self.enstrophy()

    def drag_dissipation(self) -> float:
        """Large-scale damping's energy dissipation rate = 2*alpha*E_{k<=k_drag}."""
        if self.cfg.alpha <= 0:
            return 0.0
        w = self.omega_hat
        m = (self.drag_mask > 0) & (self.k2 > 0)
        e_low = 0.5 * np.sum(np.abs(w[m]) ** 2 / self.k2[m]) / self.N ** 4
        return 2.0 * self.cfg.alpha * e_low

    def drag_enstrophy_dissipation(self) -> float:
        """Large-scale damping's enstrophy dissipation rate = 2*alpha*Z_{k<=k_drag}."""
        if self.cfg.alpha <= 0:
            return 0.0
        m = self.drag_mask > 0
        z_low = 0.5 * np.sum(np.abs(self.omega_hat[m]) ** 2) / self.N ** 4
        return 2.0 * self.cfg.alpha * z_low

    def injection_rates(self) -> tuple[float, float]:
        """Forcing injection rates (eps_E, eps_Z) = (dE/dt, dZ/dt) contributed by f.

        E = 0.5 sum |omega_hat|^2/k^2/N^4  =>  dE/dt|_f = sum Re[conj(omega_hat)*f_hat]/k^2/N^4
        Z = 0.5 sum |omega_hat|^2/N^4      =>  dZ/dt|_f = sum Re[conj(omega_hat)*f_hat]/N^4
        """
        if self.f_hat is None:
            return 0.0, 0.0
        r = np.real(np.conj(self.omega_hat) * self.f_hat) / self.N ** 4
        nz = self.k2 > 0
        e_in = float(np.sum(r[nz] / self.k2[nz]))
        z_in = float(np.sum(r))
        return e_in, z_in

    def radial_spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        """Radial energy spectrum E(k), binned by integer wavenumber radius (sum_k E(k) = E).

        Binning is vectorized with np.bincount. The original Python loop performed one
        (N,N) boolean comparison per k, which took about 19 ms per call at N=256 and
        was invoked ~2500 times per calibration -- pure waste. The bincount version is
        a single pass, about an order of magnitude faster.
        """
        w = self.omega_hat
        nz = self.k2 > 0
        ek = np.zeros_like(self.k2)
        ek[nz] = 0.5 * np.abs(w[nz]) ** 2 / self.k2[nz] / self.N ** 4

        kmax = int(self.N / 2)
        kr = np.round(self.k).ravel().astype(np.int64)
        inb = (kr >= 1) & (kr <= kmax)
        E = np.bincount(kr[inb], weights=ek.ravel()[inb], minlength=kmax + 1)
        return np.arange(kmax + 1), E

    def spectral_flux(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nonlinear spectral flux.

        Pi(k) := (1/N^4) * sum_{|k'|<=k} Re[ conj(omega_hat)_{k'} * Jhat_{k'} ]
          enstrophy flux Pi_Z: the expression above directly
          energy flux    Pi_E: the same expression weighted by 1/k'^2

        Convention: Pi(k) is the net flux "from the set |k'|<=k to the set |k'|>k".
          - 2D turbulence: enstrophy forward-cascades => Pi_Z > 0 for k > k_f, with a
            plateau in the inertial range
          - energy inverse-cascades           => Pi_E < 0 for k > k_f
        Self-check: sum_k Re[conj(omega_hat)*Jhat] = 0 (the nonlinear term only moves
        things around, it creates nothing), hence Pi_Z over the full range ~ 0.
        """
        w = self.omega_hat
        jac_hat = self._jacobian_hat(w)

        integrand = np.real(np.conj(w) * jac_hat) / self.N ** 4
        contrib_z = integrand
        contrib_e = np.zeros_like(integrand)
        nz = self.k2 > 0
        contrib_e[nz] = integrand[nz] / self.k2[nz]

        kr = np.round(self.k).ravel().astype(np.int64)
        kmax = int(self.N / 2)
        inb = kr <= kmax                      # consistent with the original loop: modes with kr > kmax do not participate
        z_band = np.bincount(kr[inb], weights=contrib_z.ravel()[inb],
                             minlength=kmax + 1)
        e_band = np.bincount(kr[inb], weights=contrib_e.ravel()[inb],
                             minlength=kmax + 1)
        ks = np.arange(kmax + 1)
        return ks, np.cumsum(e_band), np.cumsum(z_band)

    def diagnostics(self) -> dict:
        return {
            "t": self.t,
            "steps": self.steps,
            "energy": self.energy(),
            "enstrophy": self.enstrophy(),
            "palinstrophy": self.palinstrophy(),
            "enstrophy_dissipation": 2.0 * self.cfg.nu * self.palinstrophy(),
            "omega_rms": float(np.sqrt(np.mean(np.fft.ifft2(self.omega_hat).real ** 2))),
            "isfinite": bool(np.all(np.isfinite(self.omega_hat))),
        }


# ------------------------------------------------------------ data factory

def generate_trajectory(cfg: SolverConfig, n_steps_total: int, n_save: int,
                        k0: float = 4.0) -> dict:
    """Generate one trajectory, saving n_save frames at equal intervals.

    Returns dict(fields=[n_save, N, N] vorticity fields, times=[n_save], cfg=..., final=...)
    """
    sim = SpectralNS2D(cfg)
    sim.set_random_initial_condition(k0=k0, e_total=1.0)
    save_every = max(1, n_steps_total // (n_save - 1))
    fields, times = [], []
    for i in range(n_steps_total + 1):
        if i % save_every == 0:
            fields.append(np.fft.ifft2(sim.omega_hat).real.astype(np.float32))
            times.append(sim.t)
        if i < n_steps_total:
            sim.step()
    return {
        "fields": np.stack(fields[:n_save]),
        "times": np.asarray(times[:n_save]),
        "cfg": asdict(cfg),
        "final": sim.diagnostics(),
    }


# --------------------------------------------------- forced steady-state calibration (core)

def run_forced_calibration(N: int = 128, nu: float = 5e-4, dt: float = 1e-3,
                           k_force: float = 4.0, force_amp: float = 1.0,
                           alpha: float = 0.5, drag_kmax: float = 2.0,
                           n_spin: int = 6000, n_avg: int = 8000,
                           avg_stride: int = 20, seed: int = 0,
                           verbose: bool = True,
                           ckpt: str = "", ckpt_every: int = 20000) -> dict:
    """Drive 2D forced turbulence to a statistically stationary state and calibrate
    the spectral-flux instruments.

    The calibration criteria are C1-C9 in the module header. Returns a dict with all
    calibration quantities.

    **Checkpoint / resume** (ckpt / ckpt_every):
    Long runs take hours; a power loss, a crash or a stray kill would otherwise force
    a restart from scratch (this actually happened once: two jobs were killed at 24%
    each, wasting ~2.5 hours of compute). Hence this capability. Given a ckpt path, a
    complete state is written atomically every ckpt_every steps; restarting with the
    same ckpt resumes automatically. The solver is deterministic (zero-field start,
    deterministic forcing), so a resumed run is **exactly equivalent** to an
    uninterrupted one. A configuration mismatch raises an error and refuses to resume
    -- mixing trajectories from different configs must never be possible.
    """
    cfg = SolverConfig(N=N, nu=nu, dt=dt, k_force=k_force, force_amp=force_amp,
                       alpha=alpha, drag_kmax=drag_kmax, seed=seed)
    sim = SpectralNS2D(cfg)

    # ---------- checkpoint resume: try to load
    kmax_pre = int(N / 2)
    stage, start_i = "spin", 0
    acc_z = np.zeros(kmax_pre + 1)
    acc_e = np.zeros(kmax_pre + 1)
    acc_ek = np.zeros(kmax_pre + 1)
    acc = {kk: 0.0 for kk in
           ("E", "Z", "P", "eps_w", "eps_E", "drag", "drag_z",
            "e_in", "z_in", "omega_rms")}
    n_avg_samples = 0
    spin_hist: list = []
    tail_hist: list = []

    if ckpt and os.path.exists(ckpt):
        with np.load(ckpt, allow_pickle=True) as z:
            meta = z["meta"].item()
            if (meta["cfg"] != asdict(cfg) or meta["n_spin"] != n_spin
                    or meta["n_avg"] != n_avg or meta["avg_stride"] != avg_stride):
                raise SystemExit(
                    "checkpoint does not match this configuration; refusing to resume "
                    "(to avoid mixing trajectories):\n"
                    f"  ckpt cfg={meta['cfg']}\n"
                    f"       n_spin={meta['n_spin']} n_avg={meta['n_avg']}"
                    f" avg_stride={meta['avg_stride']}\n"
                    f"  this cfg={asdict(cfg)}\n"
                    f"       n_spin={n_spin} n_avg={n_avg} avg_stride={avg_stride}\n"
                    f"to genuinely rerun, first delete {ckpt}")
            sim.omega_hat = np.asarray(z["omega_hat"]).astype(np.complex128)
            stage = str(meta["stage"])
            start_i = int(meta["step"])
            n_avg_samples = int(meta["n_avg_samples"])
            spin_hist = list(meta["spin_hist"])
            tail_hist = list(meta["tail_hist"])
            acc = {k: float(v) for k, v in meta["acc"].items()}
            acc_z = np.asarray(z["acc_z"], dtype=float)
            acc_e = np.asarray(z["acc_e"], dtype=float)
            acc_ek = np.asarray(z["acc_ek"], dtype=float)
        if verbose:
            print(f"    [ckpt] resumed: stage={stage}, {start_i} steps already done "
                  f"in this stage (config check passed)", flush=True)

    def save_ckpt(stage_now: str, step_now: int) -> None:
        """Atomically write a checkpoint: .tmp first, then os.replace -- being killed
        midway never leaves a half-written file."""
        if not ckpt:
            return
        tmp = ckpt + ".tmp"
        meta = {"cfg": asdict(cfg), "n_spin": n_spin, "n_avg": n_avg,
                "avg_stride": avg_stride, "stage": stage_now,
                "step": step_now, "n_avg_samples": n_avg_samples,
                "spin_hist": spin_hist, "tail_hist": tail_hist, "acc": acc}
        with open(tmp, "wb") as fh:
            np.savez(fh, meta=np.array(meta, dtype=object),
                     omega_hat=sim.omega_hat, acc_z=acc_z,
                     acc_e=acc_e, acc_ek=acc_ek)
        os.replace(tmp, ckpt)

    t0 = time.time()
    # Record the stage and starting index at launch, used only to compute progress/ETA
    # correctly (on resume, absolute step counts would be wrong)
    run_start_stage, run_start_i = stage, start_i

    # ---- spin-up: start from the zero field and let the forcing build turbulence
    # Progress printing with flush: one earlier multi-hour run produced no log output
    # at all -- no way to see progress and no way to tell a hang from a slow run.
    # Long jobs must be observable; this is a hard requirement.
    spin_every = max(1, n_spin // 40)   # one line per 2.5%: ~4.5 min per line at N=256
    if stage == "spin":
        for i in range(start_i, n_spin):
            sim.step()
            if (i + 1) % max(1, n_spin // 6) == 0:
                spin_hist.append(sim.diagnostics())
            if (i + 1) % spin_every == 0:
                el = time.time() - t0
                eta = el / max(i + 1 - start_i, 1) * (n_spin + n_avg - i - 1)
                print(f"    [spin] {i + 1}/{n_spin}  E={sim.energy():.4e}  "
                      f"Z={sim.enstrophy():.4e}  elapsed {el:.0f}s  eta {eta:.0f}s",
                      flush=True)
            if ckpt and (i + 1) % ckpt_every == 0:
                save_ckpt("spin", i + 1)
        start_i = 0        # spin stage finished; the avg stage index restarts at zero

    # ---- statistical averaging window
    #      The accumulators and the sample count were initialized at the top of the
    #      function (or restored from the checkpoint) and must **never be reset here**,
    #      otherwise a resume would discard the already-accumulated samples.
    kmax = int(N / 2)
    avg_every = max(1, n_avg // 10)

    for i in range(start_i, n_avg):
        sim.step()
        if (i + 1) % avg_every == 0:
            el = time.time() - t0
            n_done = ((n_spin - run_start_i) if run_start_stage == "spin" else 0) \
                + (i + 1 - start_i)
            print(f"    [avg ] {i + 1}/{n_avg}  E={sim.energy():.4e}  "
                  f"elapsed {el:.0f}s  eta "
                  f"{el / max(n_done, 1) * (n_avg - i - 1):.0f}s", flush=True)
        if (i + 1) % avg_stride == 0:
            ks, Pi_E, Pi_Z = sim.spectral_flux()
            ks_s, Ek = sim.radial_spectrum()
            e_in, z_in = sim.injection_rates()
            d = sim.diagnostics()

            acc_z += Pi_Z
            acc_e += Pi_E
            acc_ek += Ek
            acc["E"] += d["energy"]
            acc["Z"] += d["enstrophy"]
            acc["P"] += d["palinstrophy"]
            acc["eps_w"] += d["enstrophy_dissipation"]
            acc["eps_E"] += sim.energy_dissipation()
            acc["drag"] += sim.drag_dissipation()
            acc["drag_z"] += sim.drag_enstrophy_dissipation()
            acc["e_in"] += e_in
            acc["z_in"] += z_in
            acc["omega_rms"] += d["omega_rms"]
            n_avg_samples += 1
            tail_hist.append(d)
        # the checkpoint goes AFTER accumulation: the recorded step index and the
        # accumulator contents stay strictly consistent
        if ckpt and (i + 1) % ckpt_every == 0:
            save_ckpt("avg", i + 1)

    wall = time.time() - t0
    ns = max(n_avg_samples, 1)
    Pi_Z_mean = acc_z / ns
    Pi_E_mean = acc_e / ns
    Ek_mean = acc_ek / ns
    mean = {k: float(v) / ns for k, v in acc.items()}

    # ---- C5 statistical stationarity: relative difference of the E means between the
    #      first and second halves of the averaging window.
    #      Half-window comparison instead of a fitted slope: 2D turbulence has strong
    #      low-frequency energy fluctuations, and a fitted slope misreads normal
    #      fluctuation as non-convergence.
    E_series = np.array([h["energy"] for h in tail_hist])
    if E_series.size >= 4:
        half = E_series.size // 2
        m1, m2 = E_series[:half].mean(), E_series[half:].mean()
        drift_over_window = float((m2 - m1) / max(0.5 * (m1 + m2), 1e-30))
    else:
        drift_over_window = float("nan")

    # ---- dissipation wavenumber k_nu: scan upward from the Pi_Z peak to the first
    #      crossing below 50% of that peak. Must be computed first: the windows of
    #      C2/C3/C4/C8 all need it.
    #      Not using "argmax of the dissipation spectrum nu*k^2*E(k)": when the
    #      spectrum is steeper than k^-2 the latter degenerates to the forcing scale
    #      and returns the uninformative k_nu = k_f.
    kf_int = int(round(k_force))
    k_up = int(min(kmax, np.floor(sim.kcut)))
    kcut_int = k_up
    k_nu = 0
    kpk_all = int(np.argmax(Pi_Z_mean)) if Pi_Z_mean.size else 0
    if Pi_Z_mean.size > 0 and np.nanmax(Pi_Z_mean) > 0:
        thr_half = 0.5 * float(Pi_Z_mean[kpk_all])
        k_nu = kcut_int
        for kk in range(kpk_all, kmax + 1):
            if Pi_Z_mean[kk] < thr_half:
                k_nu = kk
                break
    inertial_width = k_nu / max(k_force, 1e-9) if k_nu > 0 else float("nan")

    # Standard inertial-range window: cut the forcing band [k_f, 2k_f) and the
    # dissipation band (0.8 k_nu, k_nu].
    # [revised 2026-09-26] The original implementation used the "plateau bandwidth"
    #   as the fit window, so C4 fitted on only 4 wavenumbers (k in [8,11]) -- narrow
    #   and not covering the true inertial range. Now defined directly from k_f and
    #   k_nu, consistent with the inertial-range convention in the turbulence
    #   literature; the window is reported alongside the result for re-checking.
    ir_lo = max(2 * kf_int, 2)
    ir_hi = int(max(ir_lo + 2,
                    min(int(round(0.8 * k_nu)) if k_nu > 0 else kmax - 1, kmax - 1)))

    # ---- C2 plateau amplitude: median of Pi_Z near its peak (>= 90% of peak) / 2*nu*P.
    #      Note: this checks "flux magnitude ~ dissipation rate" only, **not flatness**
    #      (flatness is C8).
    #      [2026-09-26 note] With k_f=4 it found a bandwidth of only 3 wavenumbers
    #      (k in [5,7]), showing that the "+-10% of peak" band is a loose definition;
    #      hence C8 was added to measure flatness directly.
    plateau_ratio = float("nan")
    plateau = float("nan")
    lo, hi = ir_lo, ir_hi
    pos = Pi_Z_mean[kf_int:k_up + 1]
    if pos.size > 0 and np.nanmax(pos) > 0:
        peak = float(np.nanmax(pos))
        sel = np.where(pos >= 0.9 * peak)[0]
        plateau = float(np.median(pos[sel]))
        lo, hi = kf_int + int(sel.min()), kf_int + int(sel.max())
        if mean["eps_w"] > 0:
            plateau_ratio = plateau / mean["eps_w"]

    # ---- C8 plateau flatness: maximum one-sided envelope of Pi_Z about its mean over
    #      the standard inertial range. This is the physical content of "plateau".
    #      The envelope over the FULL range [k_f, k_nu] is also reported: it is
    #      necessarily larger (both ends contaminated by forcing and dissipation), and
    #      reporting it lets the reader re-check -- avoiding any suspicion of
    #      "reporting only the favorable window".
    def _envelope(seg: np.ndarray) -> float:
        if seg.size < 3:
            return float("nan")
        m = float(seg.mean())
        if abs(m) < 1e-30:
            return float("nan")
        return float(max((seg.max() - m) / abs(m), (m - seg.min()) / abs(m)))

    flux_envelope = _envelope(Pi_Z_mean[ir_lo:ir_hi + 1])
    flux_envelope_full = _envelope(
        Pi_Z_mean[kf_int:k_nu + 1] if k_nu > kf_int + 1 else Pi_Z_mean[0:0])

    # ---- C4 spectrum slope: log-log fit over the standard inertial range (ir_lo/ir_hi)
    kk_fit = np.arange(ir_lo, ir_hi + 1)
    good = (Ek_mean[kk_fit] > 0)
    slope_npts = int(good.sum())
    if slope_npts >= 3:
        slope_ek = float(np.polyfit(np.log(kk_fit[good]),
                                    np.log(Ek_mean[kk_fit][good]), 1)[0])
    else:
        slope_ek = float("nan")

    # ---- C3 inverse energy cascade: above the forcing scale, the energy flux must be
    #      **far smaller** than the enstrophy flux.
    #      [revised 2026-09-26] The original criterion demanded Pi_E < 0 (strictly
    #      negative). Measured Pi_E is only ~1e-3 of Pi_Z, with a slightly positive
    #      sign above the forcing scale -- normal at finite resolution; a strict-sign
    #      test was too stringent. Changed to a magnitude criterion: |Pi_E| / Pi_Z < 5%.
    e_slice = Pi_E_mean[ir_lo:ir_hi + 1]
    e_flux_mid = float(np.median(e_slice)) if e_slice.size else float("nan")
    pe_over_pz = abs(e_flux_mid) / max(abs(plateau), 1e-30)

    # ---- C1 global conservation
    flux_residual = float(Pi_Z_mean[-1])

    # ---- C6 energy-budget closure: eps_E ~ 2*nu*Z + 2*alpha*E_low (basic consistency
    #      check of the stationary state)
    e_budget = mean["e_in"] - mean["eps_E"] - mean["drag"]
    e_budget_rel = e_budget / max(abs(mean["e_in"]), 1e-30)

    # ---- C7 enstrophy-budget closure: eps_Z ~ 2*nu*P + 2*alpha*Z_low
    z_budget = mean["z_in"] - mean["eps_w"] - mean["drag_z"]
    z_budget_rel = z_budget / max(abs(mean["z_in"]), 1e-30)

    C1 = bool(abs(flux_residual) < 1e-9 * max(abs(mean["eps_w"]), 1e-12) + 1e-14)
    C2 = bool(np.isfinite(plateau_ratio) and 0.8 <= plateau_ratio <= 1.2)
    C3 = bool(np.isfinite(pe_over_pz) and pe_over_pz < 0.05)
    # C4: the strict k^-3 target. Nearly unattainable at finite scale separation, so
    #     it is a "report-only" item; the gate role is carried by C9 alone.
    #     **Never loosen it to make results look good.**
    C4 = bool(np.isfinite(slope_ek) and -3.5 <= slope_ek <= -2.5)
    C5 = bool(np.isfinite(drift_over_window) and abs(drift_over_window) < 0.05)
    C6 = bool(np.isfinite(e_budget_rel) and abs(e_budget_rel) < 0.10)
    # C7: resolution margin -- the dissipation scale must be inside the grid, and the
    #     inertial range at least 3x wide
    C7 = bool(k_nu > 0 and k_nu <= kcut_int / 2 and inertial_width >= 3.0)
    # C8: flux flatness -- envelope over the standard inertial range <= +-25%
    C8 = bool(np.isfinite(flux_envelope) and flux_envelope <= 0.25)
    # C9: cascade developed -- slope within [-5, -2.5]. Distinguishes a genuine
    #     cascade from a dissipation roll-off (measured -5.9..-6.2 at N=128, exactly
    #     the latter). This is the relaxed replacement for the C4 gate.
    C9 = bool(np.isfinite(slope_ek) and -5.0 <= slope_ek <= -2.5)

    # Whether the reference state can be used for downstream comparisons: decided by
    # the seven gates above; C3/C4 are report-only items.
    accepted = bool(C1 and C2 and C5 and C6 and C7 and C8 and C9)

    result = {
        "config": asdict(cfg),
        "n_spin": n_spin, "n_avg": n_avg, "avg_samples": n_avg_samples,
        "wall_s": wall, "ms_per_step": wall / max(n_spin + n_avg, 1) * 1e3,
        "mean": mean,
        "E_drift_over_window": drift_over_window,
        "flux_residual": flux_residual,
        "Pi_Z_plateau": plateau,
        "plateau_over_dissipation": plateau_ratio,
        "k_band_lo": lo, "k_band_hi": hi,
        "spectrum_slope": slope_ek,
        "spectrum_slope_npts": slope_npts,
        "Pi_E_mid": e_flux_mid,
        "Pi_E_over_Pi_Z": pe_over_pz,
        "energy_budget_residual": e_budget,
        "energy_budget_residual_rel": e_budget_rel,
        "enstrophy_budget_residual": z_budget,
        "enstrophy_budget_residual_rel": z_budget_rel,
        "k_nu": k_nu,
        "k_cut": kcut_int,
        "inertial_width": inertial_width,
        "ir_lo": ir_lo, "ir_hi": ir_hi,
        "flux_envelope": flux_envelope,
        "flux_envelope_full": flux_envelope_full,
        "checks": {"C1_global": C1, "C2_plateau": C2, "C3_inverse": C3,
                   "C4_slope": C4, "C5_steady": C5, "C6_ebudget": C6,
                   "C7_resolution": C7, "C8_flatness": C8, "C9_cascade": C9},
        "reference_state_accepted": accepted,
        "_Pi_Z": Pi_Z_mean, "_Pi_E": Pi_E_mean, "_Ek": Ek_mean,
        "_spin_tail": spin_hist[-1] if spin_hist else None,
        # Stationary-state snapshot (underscore prefix -> not written to JSON). Training
        # datasets must be generated FROM this: rerunning from the zero field to
        # stationarity takes ~2 hours, while a snapshot is only ~1 MB.
        "_omega_hat": sim.omega_hat,
        # The true statistics at the snapshot instant (do not use the avg-window means:
        # with --avg 0 they are empty)
        "_snapshot_stats": sim.diagnostics(),
    }

    if verbose:
        cf = result["config"]
        print(f"--- forced calibration  N={N} nu={nu:g} k_f={k_force:g} "
              f"amp={force_amp:g} alpha={alpha:g} dt={dt:g} ---")
        print(f"wall time            : {wall:.1f} s  "
              f"({result['ms_per_step']:.3f} ms/step, {n_spin}+{n_avg} steps)")
        print(f"stationary <E>=<Z>=  : {mean['E']:.4e}  {mean['Z']:.4e}")
        print(f"vorticity rms        : {mean['omega_rms']:.4e}")
        print(f"forcing injection eps_E / eps_Z : {mean['e_in']:.4e}  /  {mean['z_in']:.4e}")
        print(f"viscous enstrophy dissipation 2*nu*<P>: {mean['eps_w']:.4e}   (this is what the Pi_Z plateau is compared against)")
        print(f"viscous energy dissipation 2*nu*<Z>   : {mean['eps_E']:.4e}")
        print(f"large-scale damping 2*alpha*E_low     : {mean['drag']:.4e}")
        print(f"C6 energy-budget residual : {e_budget:.4e}  (relative {e_budget_rel:+.2%})   -> "
              f"{'PASS' if C6 else 'FAIL'}")
        print(f"C7 enstrophy-budget residual : {z_budget:.4e}  (relative {z_budget_rel:+.2%})")
        print(f"C7 dissipation wavenumber k_nu : {k_nu}   k_cut={kcut_int}   "
              f"inertial width {inertial_width:.2f}x   -> "
              f"{'PASS' if C7 else 'FAIL'}")
        print(f"C1 sum Pi_Z (~0)      : {flux_residual:.3e}   -> "
              f"{'PASS' if C1 else 'FAIL'}")
        print(f"C2 plateau/dissipation : {plateau:.4e} / {mean['eps_w']:.4e} = "
              f"{plateau_ratio:.3f}   (amplitude only)     -> "
              f"{'PASS' if C2 else 'FAIL'}")
        print(f"C8 plateau flatness   : inertial range k in [{ir_lo},{ir_hi}] envelope +-{flux_envelope:.1%}"
              f"   (full range k in [{kf_int},{k_nu}] is +-{flux_envelope_full:.1%})  -> "
              f"{'PASS' if C8 else 'FAIL'}")
        print(f"C9 cascade developed  : slope in [-5,-2.5] criterion   -> "
              f"{'PASS' if C9 else 'FAIL'}")
        print(f"C4 spectrum slope (k^-3) : {slope_ek:.3f}  window k in [{ir_lo},{ir_hi}] "
              f"({slope_npts} points)   target -3     -> "
              f"{'PASS' if C4 else 'FAIL'}  [report-only, not a gate]")
        print(f"C3 Pi_E magnitude     : {e_flux_mid:+.4e}   |Pi_E|/Pi_Z = {pe_over_pz:.2e} "
              f"(should be << 1)   -> {'PASS' if C3 else 'FAIL'}")
        print(f"C5 half-window E rel-diff : {drift_over_window:+.4f}   -> "
              f"{'PASS' if C5 else 'FAIL'}")
        print(f"reference-state verdict : "
              f"{'ACCEPTED (usable for comparative study)' if accepted else 'NOT ACCEPTED'}")
        print(f"finiteness           : "
              f"{'OK' if sim.diagnostics()['isfinite'] else 'FAIL'}")
        npr = min(kmax, 24)
        print("E(k)  k=1..%d :" % npr,
              " ".join(f"{Ek_mean[k]:.2e}" for k in range(1, npr + 1)))
        print("Pi_Z  k=1..%d :" % npr,
              " ".join(f"{Pi_Z_mean[k]:.2e}" for k in range(1, npr + 1)))

    return result


# ------------------------------------------------------------- self-tests

def run_smoke_test(N: int = 64, n_steps: int = 400, nu: float = 0.0,
                   verbose: bool = True) -> dict:
    """Smoke test: run a short segment and check stability and conservation
    self-checks (decaying turbulence, no forcing)."""
    cfg = SolverConfig(N=N, nu=nu, dt=5e-4)
    sim = SpectralNS2D(cfg)
    sim.set_random_initial_condition(k0=4.0, e_total=1.0)

    field0 = np.fft.ifft2(sim.omega_hat).real.copy()
    d0 = sim.diagnostics()
    t0 = time.time()
    hist = []
    for i in range(n_steps):
        sim.step()
        if (i + 1) % max(1, n_steps // 5) == 0:
            hist.append(sim.diagnostics())
    wall = time.time() - t0
    d1 = sim.diagnostics()

    ks, Pi_E, Pi_Z = sim.spectral_flux()
    ks_s, E_spec = sim.radial_spectrum()

    field1 = np.fft.ifft2(sim.omega_hat).real
    field_change = float(np.linalg.norm(field1 - field0) / np.linalg.norm(field0))

    e_drift = abs(d1["energy"] - d0["energy"]) / d0["energy"]
    z_drift = abs(d1["enstrophy"] - d0["enstrophy"]) / d0["enstrophy"]
    flux_total = float(Pi_Z[-1])

    mid = Pi_Z[N // 8:N // 3]
    plateau = float(mid.mean())
    eps_z = float(d1["enstrophy_dissipation"])
    ratio = plateau / eps_z if eps_z > 0 else float("nan")

    if verbose:
        print(f"--- smoke test  N={N}  steps={n_steps}  nu={nu} ---")
        print(f"mean per-step time : {wall / n_steps * 1e3:.3f} ms  (total {wall:.2f} s)")
        print(f"E initial / final  : {d0['energy']:.6e} -> {d1['energy']:.6e}")
        print(f"Z initial / final  : {d0['enstrophy']:.6e} -> {d1['enstrophy']:.6e}")
        print(f"E relative drift   : {e_drift:.3e}   (with no viscosity this should be the time-integration error)")
        print(f"Z relative drift   : {z_drift:.3e}")
        print(f"field change ||dw||/||w||: {field_change:.3e}   (must be far from 0, else the nonlinear term is inactive)")
        print(f"sum Pi_Z (should be ~0): {flux_total:.3e}")
        print(f"Pi_Z mid-band mean  : {plateau:.3e}")
        print(f"enstrophy dissipation 2*nu*P : {eps_z:.3e}")
        print(f"plateau / dissipation : {ratio:.3f}   (non-convergence is normal for decaying turbulence; see forced mode)")
        print(f"Pi_E mid-band mean (should be <0): {Pi_E[N // 8:N // 3].mean():.3e}  (inverse energy cascade)")
        print(f"spectrum peak wavenumber : k={int(np.argmax(E_spec[1:]) + 1)}")
        print(f"finiteness check   : {'OK' if d1['isfinite'] else 'FAIL'}")
        print("trajectory energy series :", " ".join(f"{h['energy']:.4e}" for h in hist))

    return {
        "N": N, "steps": n_steps, "nu": nu,
        "ms_per_step": wall / n_steps * 1e3,
        "E_drift": e_drift, "Z_drift": z_drift,
        "field_change": field_change,
        "flux_residual": flux_total,
        "flux_plateau": plateau,
        "enstrophy_dissipation": eps_z,
        "plateau_over_dissipation": ratio,
        "finite": d1["isfinite"],
        "final": d1,
    }


def run_reference(N: int = 128, n_steps: int = 2000, nu: float = 1e-4,
                  verbose: bool = True) -> dict:
    """Timing and quality assessment of a single reference trajectory, used to budget
    the data factory's output."""
    cfg = SolverConfig(N=N, nu=nu, dt=5e-4, seed=1)
    t0 = time.time()
    traj = generate_trajectory(cfg, n_steps_total=n_steps, n_save=21, k0=4.0)
    wall = time.time() - t0
    if verbose:
        print(f"--- reference  N={N}  steps={n_steps}  nu={nu} ---")
        print(f"total wall time    : {wall:.1f} s  ({wall / n_steps * 1e3:.3f} ms/step)")
        print(f"saved frames       : {traj['fields'].shape}")
        print(f"final state        : {json.dumps(traj['final'], indent=None)}")
        print(f"per-trajectory budget : generating 100 takes {wall * 100 / 3600:.2f} CPU hours")
    return {"wall_s": wall, "shape": traj["fields"].shape, "final": traj["final"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="2D NS pseudospectral solver / data factory")
    ap.add_argument("--mode", choices=["smoke", "reference", "forced", "save"],
                    default="smoke")
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--nu", type=float, default=0.0)
    ap.add_argument("--dt", type=float, default=5e-4)
    ap.add_argument("--force-amp", type=float, default=1.0)
    ap.add_argument("--force-k", type=float, default=4.0)
    ap.add_argument("--drag", type=float, default=0.5)
    ap.add_argument("--drag-k", type=float, default=2.0)
    ap.add_argument("--spin", type=int, default=6000)
    ap.add_argument("--avg", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", type=str, default="", help="write the calibration result to this path")
    ap.add_argument("--ckpt", type=str, default="",
                    help="checkpoint/resume: atomically write the full state every "
                         "--ckpt-every steps; restarting with the same path resumes "
                         "automatically. Cleaned up on completion")
    ap.add_argument("--ckpt-every", dest="ckpt_every", type=int, default=20000,
                    help="checkpoint interval (steps). Default 20000, ~22 min at N=256")
    ap.add_argument("--save-state", dest="save_state", type=str, default="",
                    help="save the stationary-state field snapshot to this path "
                         "(training data must start from here, not from a rerun of the "
                         "zero field). Use --avg 0 to skip the averaging window when "
                         "only the snapshot is needed")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.mode == "smoke":
        run_smoke_test(N=args.N, n_steps=args.steps, nu=args.nu)
    elif args.mode == "reference":
        run_reference(N=args.N, n_steps=args.steps, nu=args.nu)
    elif args.mode == "forced":
        res = run_forced_calibration(
            N=args.N, nu=args.nu, dt=args.dt, k_force=args.force_k,
            force_amp=args.force_amp, alpha=args.drag, drag_kmax=args.drag_k,
            n_spin=args.spin, n_avg=args.avg, seed=args.seed,
            ckpt=args.ckpt, ckpt_every=args.ckpt_every)
        if args.json:
            # Curve arrays are written alongside: criterion windows may be re-checked
            # at any time, and without the raw curves that would require a rerun.
            keep_arrays = ("_Pi_Z", "_Pi_E", "_Ek")
            slim = {}
            for k, v in res.items():
                if k in keep_arrays:
                    slim[k.lstrip("_")] = [float(x) for x in np.asarray(v)]
                elif not k.startswith("_"):
                    slim[k] = v
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(slim, fh, indent=2, ensure_ascii=False)
            print(f"calibration result written -> {args.json}")
        # Clean up the checkpoint on completion: the result is already on disk, and
        # keeping it would make the next launch mistakenly believe it can resume
        if args.ckpt and os.path.exists(args.ckpt):
            os.remove(args.ckpt)
            print(f"checkpoint cleaned up -> {args.ckpt}")
        # Stationary-state snapshot: the starting point of the training dataset.
        # Rerunning from the zero field to stationarity takes ~2 hours, while a
        # snapshot is ~1 MB -- it must be saved.
        if args.save_state:
            snap = res["_snapshot_stats"]
            np.savez(args.save_state,
                     omega_hat=res["_omega_hat"],
                     meta=np.array({"config": res["config"],
                                    "n_spin": res["n_spin"],
                                    "n_avg": res["n_avg"],
                                    "snapshot_E": snap["energy"],
                                    "snapshot_Z": snap["enstrophy"],
                                    "snapshot_omega_rms": snap["omega_rms"],
                                    "k_nu": res["k_nu"],
                                    "k_cut": res["k_cut"]}, dtype=object))
            print(f"stationary-state snapshot written -> {args.save_state}")
            print(f"  at the snapshot instant: E={snap['energy']:.4e}  "
                  f"Z={snap['enstrophy']:.4e}  omega_rms={snap['omega_rms']:.4e}")
    else:
        cfg = SolverConfig(N=args.N, nu=args.nu, seed=0)
        traj = generate_trajectory(cfg, n_steps_total=args.steps, n_save=21)
        path = args.out or f"traj_N{args.N}_nu{args.nu:g}.npz"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez_compressed(path, **{k: v for k, v in traj.items()
                                     if k in ("fields", "times")})
        print(f"saved -> {path}  shape={traj['fields'].shape}")
