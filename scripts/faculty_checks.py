"""
Checks requested in the faculty review (post hoc; no new training).

1. Model-level paired comparison of EB-ShrinkFCP and client-wise thresholds on the 18 LOCO models per
   encoder: for each model, the worst-client q10 gain from 1,000 paired lesion-wise draws; then the mean,
   SD, number of models with a positive gain, a t-interval over models and an exact sign test. The interval
   describes model-to-model variability for fixed test pools; models share test lesions, so it is not a
   fully independent replication.
2. Zero-label transfer to the held-out client: for each LOCO model (trained without client h), the
   temperature is fitted on the validation lesions of the five source clients only, and the threshold uses
   only the source clients' test scores as calibration data (pooled quantile, and the EB-ShrinkFCP prior
   mean of the source clients, i.e. the threshold EB would give a client with no calibration data). Coverage
   and set size are measured on all test images of client h. No label of client h is used.

Usage (from the repo folder):  python scripts/faculty_checks.py
Output: results/Faculty_checks.json
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5_conformal as E  # noqa: E402

ALPHA = 0.1


def model_level(n_draws):
    out = {}
    for model, prefix in (("A", ""), ("B", "pandermfrozen_")):
        gains, rows = [], []
        for s in (0, 1, 2):
            for h in range(6):
                d = E.load("runs", os.path.join("splits", "e1"), s, f"{prefix}fedavg_r9_loco{h}_s{s}")
                u = E.Unit(d["test"], "lac")
                rng = np.random.default_rng(20261207 + 10 * h + s)
                r = E.run_splits(u, rng, ALPHA, n_draws, methods=("clientwise", "eb"), k_rule=False)
                g = r["eb"]["worst_center_q10"] - r["clientwise"]["worst_center_q10"]
                gains.append(g)
                rows.append({"seed": s, "held_out": h, "gain": g, "eb": r["eb"]["worst_center_q10"],
                             "clientwise": r["clientwise"]["worst_center_q10"]})
        g = np.array(gains)
        n = len(g)
        m, sd = float(g.mean()), float(g.std(ddof=1))
        t = stats.t.ppf(0.975, n - 1)
        pos = int((g > 0).sum())
        neg = int((g < 0).sum())
        p_sign = float(stats.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0
        # seed-level means (3 independent split/training seeds)
        seed_means = [float(np.mean([r["gain"] for r in rows if r["seed"] == s])) for s in (0, 1, 2)]
        out[model] = {"per_model": rows, "mean_gain": m, "sd": sd, "t_ci": [m - t * sd / math.sqrt(n), m + t * sd / math.sqrt(n)],
                      "n_positive": pos, "n_negative": neg, "n_models": n, "sign_test_p": p_sign,
                      "seed_means": seed_means, "n_draws": n_draws}
        print(f"model {model}: mean gain {100 * m:+.2f} pts, t-CI over 18 models [{100 * out[model]['t_ci'][0]:+.2f}, "
              f"{100 * out[model]['t_ci'][1]:+.2f}], positive {pos}/{n}, sign test p={p_sign:.3f}, seed means "
              + ", ".join(f"{100 * x:+.2f}" for x in seed_means))
    return out


def zero_label():
    out = {}
    for model, prefix in (("A", ""), ("B", "pandermfrozen_")):
        res = {"pooled": {"cov": [], "size": []}, "eb_prior_mean": {"cov": [], "size": []},
               "target_assisted_clientwise_ref": None}
        by_client = {k: [[] for _ in range(6)] for k in ("pooled", "eb_prior_mean")}
        for s in (0, 1, 2):
            for h in range(6):
                name = f"resplit_lesion_seed{s}_val"
                d = os.path.join("runs", name, f"{prefix}fedavg_r9_loco{h}_s{s}")
                te, va = np.load(os.path.join(d, "preds.npz")), np.load(os.path.join(d, "preds_val.npz"))
                sp = pd.read_csv(os.path.join("splits", "e1", name + ".csv")).set_index("image")
                lv, yv, cv = va["logits"].astype(np.float64), va["target"].astype(int), va["center"].astype(int)
                temps, sizes = [], []
                for c in range(6):
                    if c == h:
                        continue
                    m = cv == c
                    temps.append(E.fit_temperature(lv[m], yv[m]))
                    sizes.append(int(m.sum()))
                T = float(np.average(temps, weights=sizes))
                lt, yt, ct = te["logits"].astype(np.float64), te["target"].astype(int), te["center"].astype(int)
                les = sp.loc[te["image"].astype(str), "lesion_id"].to_numpy()
                p = E.softmax(lt / T)
                s_true, s_all = E.scores(p, yt)["lac"]
                src = ct != h
                ss = s_true[src]
                q_pool = E.level_quantile(ss, math.ceil((len(ss) + 1) * (1 - ALPHA)) / len(ss))
                qs, vs = [], []
                for c in range(6):
                    if c == h:
                        continue
                    m = ct == c
                    qv = E.eb_inputs(s_true[m], ALPHA, int(m.sum()), len(np.unique(les[m])))
                    qs.append(qv[0])
                    vs.append(qv[1])
                w = 1.0 / np.maximum(np.array(vs), 1e-6)
                q_eb = float(np.sum(w * np.array(qs)) / np.sum(w))
                tgt = ct == h
                for k, q in (("pooled", q_pool), ("eb_prior_mean", q_eb)):
                    cov = float(np.mean(s_true[tgt] <= q))
                    size = float(np.mean((s_all[tgt] <= q).sum(1)))
                    res[k]["cov"].append(cov)
                    res[k]["size"].append(size)
                    by_client[k][h].append(cov)
        out[model] = {k: {"mean_cov_by_client": [float(np.mean(x)) for x in by_client[k]],
                          "min_client_cov": float(min(np.mean(x) for x in by_client[k])),
                          "mean_set_size": float(np.mean(res[k]["size"]))} for k in by_client}
        for k in by_client:
            print(f"zero-label {model} {k}: coverage of held-out client by client "
                  + ", ".join(f"{x:.3f}" for x in out[model][k]["mean_cov_by_client"])
                  + f" | min {out[model][k]['min_client_cov']:.3f} | set size {out[model][k]['mean_set_size']:.2f}")
    return out


def main():
    res = {"model_level_eb_vs_clientwise": model_level(int(os.environ.get("FC_DRAWS", 1000))), "zero_label_loco": zero_label()}
    os.makedirs("results", exist_ok=True)
    json.dump(res, open(os.path.join("results", "Faculty_checks.json"), "w"), indent=1)
    print("saved results/Faculty_checks.json")


if __name__ == "__main__":
    main()
