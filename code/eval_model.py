# -*- coding: utf-8 -*-
"""Evaluate only, never retrain: load a saved model.pt and recompute metrics on a
specified test set.

Why this exists:
  (1) Axis-B conclusions could be contaminated by the train/test energy offset
      (14.7%) — the M4/M5 "floor" might not be a model-capability limit but a
      distribution shift. Re-evaluating on a different test subset decides this.
  (2) Retraining a model takes ~13 minutes; re-evaluating takes tens of seconds.
      When debugging a confound, that difference matters.

Usage:
  python eval_model.py --model experiments/_axb_spec_3/model.pt
  python eval_model.py --model experiments/_axb_spec_3/model.pt \\
      --test-subset data/test_subset_matched.json --tag matched-subset
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import metrics as M                                   # noqa: E402
from models import FNO2d                              # noqa: E402
from train import apply_constraint                    # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--test-subset", dest="test_subset", default="")
    ap.add_argument("--conserve", default="none")
    ap.add_argument("--roll-steps", dest="roll_steps", type=int, default=50)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    ck = torch.load(a.model, map_location="cpu", weights_only=False)
    cfg, scale = ck["config"], ck["scale"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- data: rebuild the cache key from the config, read-only (never regenerate)
    cache_dir = os.path.join(HERE, "data")
    if cfg.get("from_state"):
        key = (f"win_{os.path.basename(cfg['from_state']).replace('.npz', '')}"
               f"_ntr{cfg['n_train']}_nte{cfg['n_test']}_sv{cfg['n_save']}"
               f"_fs{cfg['frame_stride']}_gap{cfg['win_gap']}_bi{cfg['burn_in']}.npz")
    else:
        print("only datasets generated with --from-state are supported")
        return 1
    path = os.path.join(cache_dir, key)
    if not os.path.exists(path):
        print(f"cache not found: {path}")
        return 1
    d = np.load(path)
    te = d["te"]
    n_save = int(cfg["n_save"])
    n_roll = min(a.roll_steps, n_save - 1)

    if a.test_subset:
        import json
        with open(a.test_subset, encoding="utf-8") as fh:
            idx = np.asarray(json.load(fh)["indices"], dtype=int)
        idx = idx[(idx >= 0) & (idx < te.shape[0])]
        tag = a.tag or "matched-subset"
    else:
        idx = np.arange(te.shape[0])
        tag = a.tag or "full-test-set"

    model = FNO2d(modes=cfg["modes"], width=cfg["width"], n_layers=4).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    t0 = time.time()
    preds = []
    for i in idx:
        x0 = torch.from_numpy(te[i, :n_roll] / scale).to(dev).unsqueeze(1)
        with torch.no_grad():
            y = apply_constraint(model(x0), x0, a.conserve)
        preds.append((y[:, 0] * scale).cpu().numpy())
    pred = np.stack(preds)
    gt = te[idx, 1:n_roll + 1].astype(np.float64)

    times = np.arange(1, n_roll + 1) * float(cfg.get("dt", 1e-3)) * int(cfg["frame_stride"])
    k_band = (2, max(3, int(cfg["N"]) // 3))
    per = [M.evaluate_all(pred[i].astype(np.float64), gt[i], times, k_band)
           for i in range(pred.shape[0])]
    m1 = float(np.median([p["M1_short_horizon"]["rel_l2_final"] for p in per]))
    m4_arr = np.array([p["M4_spectrum_deviation"]["band_mean"] for p in per])
    m5_arr = np.array([p["M5_flux_deviation"]["rel_dev"] for p in per])
    m4, m5 = float(np.median(m4_arr)), float(np.median(m5_arr))
    # Cross-window quantiles: this is **sample uncertainty** (spread of the same model
    # across different test windows), not **seed uncertainty** (spread from retraining
    # with different random seeds). Both are needed; never conflate them.
    q4 = np.percentile(m4_arr, [25, 75])
    q5 = np.percentile(m5_arr, [25, 75])
    print(f"{os.path.basename(os.path.dirname(a.model)):<20}"
          f"  {tag:<14}  conserve={a.conserve:<8}"
          f"  n={len(idx):>3}  M1={m1:.4f}  "
          f"M4={m4:.4f} [{q4[0]:.4f},{q4[1]:.4f}]  "
          f"M5={m5:.4f} [{q5[0]:.4f},{q5[1]:.4f}]"
          f"   {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
