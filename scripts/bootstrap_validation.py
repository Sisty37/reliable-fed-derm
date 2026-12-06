"""
E13 (protocol v0.13, Section 5d): does the identity-preserving lesion bootstrap give valid intervals for the
EB-ShrinkFCP gain in worst-center lower-tail coverage (q10)? Checked by subsampling, on existing predictions.

For each LOCO pool of seed 0 (6 held-out centers) and each encoder (A, B):
  * estimand: mean over N_TRUTH random halves of the pool (half of each center's test lesions, drawn without
    replacement) of the gain  q10_worst(EB) - q10_worst(client-wise), each from 100 lesion-wise draws;
  * N_SIM times: draw one random half; compute its gain (100 draws) and a 95% percentile interval from the
    identity-preserving lesion bootstrap of that half (N_BOOT replicates x 50 draws; copies of a resampled
    lesion keep one identity and stay in the same calibration/evaluation half);
  * report: share of intervals that contain the estimand, mean bias of the bootstrap mean relative to the
    half's own estimate, and how often the half's own estimate lies inside its interval.

Usage (from the repo folder):  python scripts/bootstrap_validation.py [--procs 8]
Output: results/Bootstrap_validation.json
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5_conformal as E  # noqa: E402

ALPHA = 0.1
METHODS = ("clientwise", "eb")


def sub(o, take, lesion):
    return {"scores": {"lac": (o["scores"]["lac"][0][take], o["scores"]["lac"][1][take])},
            "center": o["center"][take], "lesion": lesion}


def gain(o, rng, n_draws):
    r = E.run_splits(E.Unit(o, "lac"), rng, ALPHA, n_draws, methods=METHODS, k_rule=False)
    return r["eb"]["worst_center_q10"] - r["clientwise"]["worst_center_q10"]


def members(o):
    """Per center: list of image-index arrays, one per lesion."""
    out = []
    for c in range(E.N_CENTERS):
        idx = np.flatnonzero(o["center"] == c)
        _, inv = np.unique(o["lesion"][idx], return_inverse=True)
        order = np.argsort(inv, kind="stable")
        out.append(np.split(idx[order], np.cumsum(np.bincount(inv))[:-1]))
    return out


def half(mem, rng):
    """Half of each center's lesions, without replacement; returns lists of lesion groups per center."""
    return [[g[i] for i in rng.permutation(len(g))[: len(g) // 2]] for g in mem]


def flat(groups_per_center, o, rng=None):
    """Image indices and lesion identities; with rng, a lesion bootstrap within each center (identity kept)."""
    take, les, k = [], [], 0
    for groups in groups_per_center:
        pick = range(len(groups)) if rng is None else rng.integers(0, len(groups), len(groups))
        ids = {}
        for i in pick:
            if i not in ids:
                ids[i] = k
                k += 1
            take.append(groups[i])
            les.append(np.full(len(groups[i]), ids[i]))
    take, les = np.concatenate(take), np.concatenate(les)
    return take, les


def one_pool(job):
    enc, prefix, h, n_truth, n_sim, n_boot, seed = job
    d = E.load("runs", os.path.join("splits", "e1"), 0, f"{prefix}fedavg_r9_loco{h}_s0")
    o = d["test"]
    mem = members(o)
    rng = np.random.default_rng(seed)
    truth = []
    for _ in range(n_truth):
        take, les = flat(half(mem, rng), o)
        truth.append(gain(sub(o, take, les), rng, 100))
    theta = float(np.mean(truth))
    sims = []
    for _ in range(n_sim):
        hv = half(mem, rng)
        take, les = flat(hv, o)
        est = gain(sub(o, take, les), rng, 100)
        boots = []
        for _ in range(n_boot):
            tb, lb = flat(hv, o, rng)
            boots.append(gain(sub(o, tb, lb), rng, 50))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        sims.append({"est": est, "lo": float(lo), "hi": float(hi), "boot_mean": float(np.mean(boots))})
    est = np.array([s["est"] for s in sims])
    lo, hi = np.array([s["lo"] for s in sims]), np.array([s["hi"] for s in sims])
    bm = np.array([s["boot_mean"] for s in sims])
    res = {"encoder": enc, "held_out": h, "estimand": theta, "truth_sd": float(np.std(truth)),
           "coverage_of_estimand": float(np.mean((lo <= theta) & (theta <= hi))),
           "own_estimate_inside": float(np.mean((lo <= est) & (est <= hi))),
           "bias_boot_mean_minus_est": float(np.mean(bm - est)), "mean_est": float(est.mean()),
           "mean_width": float(np.mean(hi - lo)), "n_sim": n_sim, "n_boot": n_boot, "n_truth": n_truth, "sims": sims}
    print(f"{enc} held-out {h}: estimand {100 * theta:+.2f}, interval coverage {res['coverage_of_estimand']:.2f}, "
          f"own estimate inside {res['own_estimate_inside']:.2f}, bias {100 * res['bias_boot_mean_minus_est']:+.2f} pts",
          flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n-truth", type=int, default=1000)
    ap.add_argument("--n-sim", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument("--held-out", type=int, nargs="+", default=list(range(6)))
    ap.add_argument("--out", default=os.path.join("results", "Bootstrap_validation.json"))
    a = ap.parse_args()
    jobs = [(enc, prefix, h, a.n_truth, a.n_sim, a.n_boot, 20261207 + 100 * i + h)
            for i, (enc, prefix) in enumerate((("A", ""), ("B", "pandermfrozen_"))) for h in a.held_out]
    with Pool(a.procs) as p:
        res = p.map(one_pool, jobs, chunksize=1)
    summ = {}
    for enc in ("A", "B"):
        r = [x for x in res if x["encoder"] == enc]
        if r:
            summ[enc] = {k: float(np.mean([x[k] for x in r])) for k in
                         ("coverage_of_estimand", "own_estimate_inside", "bias_boot_mean_minus_est", "mean_width", "estimand")}
            print(f"{enc}: mean interval coverage {summ[enc]['coverage_of_estimand']:.2f} (nominal 0.95), own estimate inside "
                  f"{summ[enc]['own_estimate_inside']:.2f}, mean bias {100 * summ[enc]['bias_boot_mean_minus_est']:+.2f} pts")
    json.dump({"summary": summ, "pools": res}, open(a.out, "w"), indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
