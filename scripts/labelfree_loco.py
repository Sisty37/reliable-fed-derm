"""
E12 (protocol v0.13, Section 5d; exploratory, Fed-ISIC2019 test pools reused): label-free transfer to the
held-out center of each leave-one-center-out (LOCO) model. No label of the held-out center is used.

For each LOCO model (models A and B, seeds 0-2, held-out center h = 0-5): temperature = sample-weighted mean of
the per-center temperatures of the five source centers (their validation lesions); source calibration scores =
the five source centers' test images (LAC, alpha = 0.1). Thresholds for center h:
  pooled, eb_prior_mean, mlls_lsw (target prior estimated from center h's unlabelled predictions), and, as a
  diagnostic only, oracle_lsw (center h's true class prior; uses labels, so it is not label-free).
Coverage and mean set size on all test images of center h; then means over seeds per held-out center.

Usage (from the repo folder):  python scripts/labelfree_loco.py
Output: results/Labelfree_loco.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5_conformal as E  # noqa: E402
import labelfree as L  # noqa: E402

ALPHA = 0.1
METHODS = ["pooled", "eb_prior_mean", "mlls_lsw", "oracle_lsw"]


def one(prefix, s, h):
    name = f"resplit_lesion_seed{s}_val"
    d = os.path.join("runs", name, f"{prefix}fedavg_r9_loco{h}_s{s}")
    te, va = np.load(os.path.join(d, "preds.npz")), np.load(os.path.join(d, "preds_val.npz"))
    sp = pd.read_csv(os.path.join("splits", "e1", name + ".csv")).set_index("image")
    lv, yv, cv = va["logits"].astype(np.float64), va["target"].astype(int), va["center"].astype(int)
    temps, sizes = [], []
    for c in range(E.N_CENTERS):
        if c != h:
            m = cv == c
            temps.append(E.fit_temperature(lv[m], yv[m]))
            sizes.append(int(m.sum()))
    T = float(np.average(temps, weights=sizes))
    lt, yt, ct = te["logits"].astype(np.float64), te["target"].astype(int), te["center"].astype(int)
    les = sp.loc[te["image"].astype(str), "lesion_id"].to_numpy()
    p = E.softmax(lt / T)
    s_true, s_all = E.scores(p, yt)["lac"]
    src, tgt = ct != h, ct == h
    pi_s = L.class_freq(yt[src])
    pi_hat = L.mlls_prior(p[tgt], pi_s)
    q = {"pooled": L.pooled_threshold(s_true[src], ALPHA),
         "eb_prior_mean": L.eb_prior_mean([s_true[ct == c] for c in range(E.N_CENTERS) if c != h],
                                          [len(np.unique(les[ct == c])) for c in range(E.N_CENTERS) if c != h], ALPHA),
         "mlls_lsw": L.lsw_threshold(s_true[src], yt[src], pi_hat, pi_s, ALPHA),
         "oracle_lsw": L.lsw_threshold(s_true[src], yt[src], L.class_freq(yt[tgt]), pi_s, ALPHA)}
    out = {k: {"cov": float(np.mean(s_true[tgt] <= v)), "size": float(np.mean((s_all[tgt] <= v).sum(1))), "q": v}
           for k, v in q.items()}
    out["prior_error_l1"] = float(np.abs(pi_hat - L.class_freq(yt[tgt])).sum())
    out["source_vs_target_prior_l1"] = float(np.abs(pi_s - L.class_freq(yt[tgt])).sum())
    return out


def main():
    res = {}
    for model, prefix in (("A", ""), ("B", "pandermfrozen_")):
        per = {h: [one(prefix, s, h) for s in (0, 1, 2)] for h in range(E.N_CENTERS)}
        r = {}
        for k in METHODS:
            cov = [float(np.mean([x[k]["cov"] for x in per[h]])) for h in range(E.N_CENTERS)]
            size = [float(np.mean([x[k]["size"] for x in per[h]])) for h in range(E.N_CENTERS)]
            r[k] = {"cov_by_heldout": cov, "size_by_heldout": size, "min_cov": min(cov), "mean_cov": float(np.mean(cov)),
                    "mean_size": float(np.mean(size)), "n_heldout_below_085": int(sum(c < 0.85 for c in cov))}
            print(f"{model} {k:14s} coverage by held-out center " + " ".join(f"{c:.3f}" for c in cov)
                  + f" | min {min(cov):.3f} | size {np.mean(size):.2f} | centers < 0.85: {r[k]['n_heldout_below_085']}")
        r["prior_error_l1"] = [float(np.mean([x["prior_error_l1"] for x in per[h]])) for h in range(E.N_CENTERS)]
        r["source_vs_target_prior_l1"] = [float(np.mean([x["source_vs_target_prior_l1"] for x in per[h]])) for h in range(E.N_CENTERS)]
        print(f"{model} L1 error of the estimated prior: " + " ".join(f"{x:.2f}" for x in r["prior_error_l1"])
              + " | source vs target prior: " + " ".join(f"{x:.2f}" for x in r["source_vs_target_prior_l1"]))
        res[model] = {"summary": r, "per_model": {str(h): per[h] for h in per}}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(os.path.join("results", "Labelfree_loco.json"), "w"), indent=1)
    print("saved results/Labelfree_loco.json")


if __name__ == "__main__":
    main()
