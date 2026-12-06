"""
E11 (protocol v0.13, Section 5d): seed decomposition. Split seeds k = 0-2 x training seeds t = 0-2, FedAvg 9 rounds,
models A, A-frozen and B (runs from run_seed_decomp.ps1 plus the existing diagonal runs).

Outcomes per (k, t):
  (a) Gate 2 inflation of the image-level model (gate2.py definition, point estimate)
  (b) balanced accuracy of the lesion-grouped model on its own test set (plain BA over classes present)
  (c) between-condition difference = BA of the image-level model on its own test set minus (b)
  (d) worst-center q10 gain of EB-ShrinkFCP over client-wise calibration on the lesion-grouped model
      (Section 5 setting: LAC, alpha 0.1, 1,000 lesion-wise draws; exploratory)
  (e) top-label ECE (15 bins) of the lesion-grouped model with the global temperature of E5
Analysis per outcome: two-way ANOVA without replication; variance components (split, training, residual; negative
estimates set to 0); mean with a t-interval over the three split seeds (each averaged over training seeds, 2 df).
Robustness rule (fixed in v0.13): Gate 2 conclusion robust to the split seed if model A's inflation >= 2 points in all
nine combinations.

Usage (from the repo folder):  python scripts/seed_decomp_analysis.py
Output: results/Seed_decomposition.json
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5_conformal as E  # noqa: E402
import gate2 as G  # noqa: E402

MODELS = {"A": "", "A-frozen": "effb0frozen_", "B": "pandermfrozen_"}
SEEDS = (0, 1, 2)
N_DRAWS = int(os.environ.get("SD_DRAWS", 1000))


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(np.mean(pred[m] == y[m]) - conf[m].mean())
    return float(e)


def run_dir(kind, k, prefix, t):
    return os.path.join("runs", f"resplit_{kind}_seed{k}_val", f"{prefix}fedavg_r9_s{t}")


def outcomes(prefix, k, t):
    img_d, les_d = run_dir("image", k, prefix, t), run_dir("lesion", k, prefix, t)
    if not (os.path.exists(os.path.join(img_d, "preds.npz")) and os.path.exists(os.path.join(les_d, "preds.npz"))
            and os.path.exists(os.path.join(les_d, "preds_val.npz"))):
        return None
    img = G.load_run(img_d, os.path.join("splits", "e1", f"resplit_image_seed{k}_val.csv"))
    f, n, _ = G.terms(img, np.ones(len(img)), G.kept_classes(img))
    les = G.load_run(les_d, os.path.join("splits", "e1", f"resplit_lesion_seed{k}_val.csv"))
    ba_les = G.plain_ba(les)
    d = E.load("runs", os.path.join("splits", "e1"), k, f"{prefix}fedavg_r9_s{t}")
    r = E.run_splits(E.Unit(d["test"], "lac"), np.random.default_rng(20261207 + 10 * k + t), 0.1, N_DRAWS,
                     methods=("clientwise", "eb"), k_rule=False)
    return {"inflation": f - n, "ba_lesion": ba_les, "between_condition": G.plain_ba(img) - ba_les,
            "eb_gain_q10": r["eb"]["worst_center_q10"] - r["clientwise"]["worst_center_q10"],
            "ece_lesion": ece(d["test"]["p"], d["test"]["y"])}


def anova(x):
    """x: 3 x 3 array, rows = split seed, columns = training seed."""
    a, b = x.shape
    m = x.mean()
    r, c = x.mean(1), x.mean(0)
    ms_split = b * np.sum((r - m) ** 2) / (a - 1)
    ms_train = a * np.sum((c - m) ** 2) / (b - 1)
    res = x - r[:, None] - c[None, :] + m
    ms_res = np.sum(res ** 2) / ((a - 1) * (b - 1))
    comp = {"split": max(0.0, (ms_split - ms_res) / b), "training": max(0.0, (ms_train - ms_res) / a), "residual": ms_res}
    tot = sum(comp.values())
    share = {k: (v / tot if tot > 0 else float("nan")) for k, v in comp.items()}
    tq = stats.t.ppf(0.975, a - 1)
    se = r.std(ddof=1) / math.sqrt(a)
    return {"mean": float(m), "t_ci_over_split_seeds": [float(m - tq * se), float(m + tq * se)],
            "split_seed_means": r.tolist(), "training_seed_means": c.tolist(),
            "sd_all_nine": float(x.std(ddof=1)), "range": [float(x.min()), float(x.max())],
            "var_components": {k: float(v) for k, v in comp.items()}, "var_share": {k: float(v) for k, v in share.items()},
            "F_split_p": float(1 - stats.f.cdf(ms_split / ms_res, a - 1, (a - 1) * (b - 1))) if ms_res > 0 else None,
            "F_training_p": float(1 - stats.f.cdf(ms_train / ms_res, b - 1, (a - 1) * (b - 1))) if ms_res > 0 else None}


def main():
    res = {}
    for model, prefix in MODELS.items():
        grid = {(k, t): outcomes(prefix, k, t) for k in SEEDS for t in SEEDS}
        missing = [kt for kt, v in grid.items() if v is None]
        res[model] = {"cells": {f"split{k}_train{t}": v for (k, t), v in grid.items()}, "missing": [list(m) for m in missing]}
        if missing:
            print(f"{model}: {len(missing)} of 9 combinations missing {missing}; ANOVA skipped")
            continue
        res[model]["anova"] = {}
        for o in ("inflation", "ba_lesion", "between_condition", "eb_gain_q10", "ece_lesion"):
            x = np.array([[grid[(k, t)][o] for t in SEEDS] for k in SEEDS])
            a = anova(x)
            res[model]["anova"][o] = a
            print(f"{model:8s} {o:18s} mean {100 * a['mean']:+6.2f} pts  t-CI [{100 * a['t_ci_over_split_seeds'][0]:+.2f}, "
                  f"{100 * a['t_ci_over_split_seeds'][1]:+.2f}]  range [{100 * a['range'][0]:+.2f}, {100 * a['range'][1]:+.2f}]  "
                  f"variance share split {a['var_share']['split']:.2f} / training {a['var_share']['training']:.2f} / "
                  f"residual {a['var_share']['residual']:.2f}")
        if model == "A":
            infl = [grid[(k, t)]["inflation"] for k in SEEDS for t in SEEDS]
            res[model]["robustness_rule"] = {"min_inflation": float(min(infl)), "all_ge_2pts": bool(min(infl) >= 0.02)}
            print(f"robustness rule (model A inflation >= 2 points in all 9): min {100 * min(infl):+.2f} pts -> "
                  f"{'MET' if min(infl) >= 0.02 else 'NOT MET'}")
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(os.path.join("results", "Seed_decomposition.json"), "w"), indent=1)
    print("saved results/Seed_decomposition.json")


if __name__ == "__main__":
    main()
