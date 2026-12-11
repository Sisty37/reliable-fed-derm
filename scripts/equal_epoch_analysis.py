"""
Post hoc equal-epoch control (review of 11 Dec 2026): compares FedAvg linear heads trained with the protocol's
fixed number of local updates per client (fedavg) and with updates proportional to client size (fedavgeq,
scripts/run_equal_epoch.ps1), for models A-frozen and B, seeds 0-2:
  apparent inflation (Gate-2 measure, lesion bootstrap), lesion-grouped pooled and mean-of-clients BA,
  per-client lesion-grouped BA, and the paired difference in inflation (equal-epoch minus fixed-step).
Writes results/Equal_epoch.json.  Usage: python scripts/equal_epoch_analysis.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate2 import kept_classes, lesion_weights, load_run, plain_ba, terms  # noqa: E402

RUNS, SPLITS, SEEDS, NB = "runs", os.path.join("splits", "e1"), [0, 1, 2], 2000


def runs_for(kind, name):
    out = []
    for s in SEEDS:
        sp = f"resplit_{kind}_seed{s}_val"
        d = os.path.join(RUNS, sp, name.format(s=s))
        if not os.path.exists(os.path.join(d, "preds.npz")):
            sys.exit(f"missing {d} - run scripts/run_equal_epoch.ps1 first")
        out.append((s, load_run(d, os.path.join(SPLITS, sp + ".csv")).sort_values("image").reset_index(drop=True)))
    return out


def main():
    res = {"note": "post hoc equal-epoch control; models fixed in the bootstrap; seeds averaged inside each replicate"}
    for enc, label in (("effb0", "A-frozen"), ("panderm", "B")):
        fixed = runs_for("image", f"{enc}frozen_fedavg_r9_s{{s}}")
        eq = runs_for("image", f"{enc}frozen_fedavgeq_r9_s{{s}}")
        cls = [kept_classes(df) for _, df in fixed]
        def infl(runs, w=None):
            return np.mean([np.subtract(*terms(df, np.ones(len(df)) if w is None else w[i], c)[:2])
                            for i, ((_, df), c) in enumerate(zip(runs, cls))])
        p_fixed, p_eq = infl(fixed), infl(eq)
        rng = np.random.default_rng(2026)
        bf, be, bd = [], [], []
        for _ in range(NB):
            w = [lesion_weights(df, rng) for _, df in fixed]       # same test images and lesions in both
            f, e = infl(fixed, w), infl(eq, w)
            bf.append(f); be.append(e); bd.append(e - f)
        ci = lambda b: [float(x) for x in np.percentile(b, [2.5, 97.5])]
        les_f = runs_for("lesion", f"{enc}frozen_fedavg_r9_s{{s}}")
        les_e = runs_for("lesion", f"{enc}frozen_fedavgeq_r9_s{{s}}")
        def per_client(runs):
            return {c: float(np.mean([plain_ba(df[df.center == c]) for _, df in runs])) for c in range(6)}
        pcf, pce = per_client(les_f), per_client(les_e)
        res[label] = {
            "inflation_fixed_step": {"point": float(p_fixed), "ci95": ci(bf)},
            "inflation_equal_epoch": {"point": float(p_eq), "ci95": ci(be)},
            "difference_equal_minus_fixed": {"point": float(p_eq - p_fixed), "ci95": ci(bd)},
            "lesion_ba_pooled": {"fixed": float(np.mean([plain_ba(df) for _, df in les_f])),
                                 "equal": float(np.mean([plain_ba(df) for _, df in les_e]))},
            "lesion_ba_mean_of_clients": {"fixed": float(np.mean(list(pcf.values()))),
                                          "equal": float(np.mean(list(pce.values())))},
            "lesion_ba_per_client": {"fixed": pcf, "equal": pce},
        }
        r = res[label]
        print(f"{label}: inflation fixed-step {100 * p_fixed:+.1f} {[round(100 * x, 1) for x in r['inflation_fixed_step']['ci95']]}"
              f" | equal-epoch {100 * p_eq:+.1f} {[round(100 * x, 1) for x in r['inflation_equal_epoch']['ci95']]}"
              f" | difference {100 * (p_eq - p_fixed):+.1f} {[round(100 * x, 1) for x in r['difference_equal_minus_fixed']['ci95']]}")
        print(f"   lesion-grouped BA pooled {r['lesion_ba_pooled']['fixed']:.3f} -> {r['lesion_ba_pooled']['equal']:.3f};"
              f" mean of clients {r['lesion_ba_mean_of_clients']['fixed']:.3f} -> {r['lesion_ba_mean_of_clients']['equal']:.3f}")
        print("   per client (fixed -> equal): " + ", ".join(f"{c}: {pcf[c]:.3f}->{pce[c]:.3f}" for c in range(6)))
    json.dump(res, open(os.path.join("results", "Equal_epoch.json"), "w"), indent=2)
    print("saved results/Equal_epoch.json")


if __name__ == "__main__":
    main()
