"""
Post hoc robustness of the apparent inflation (review of 11 Dec 2026), from the existing E1 predictions:

  (a) client influence: the Gate-2 inflation recomputed with one evaluation client left out of the test set
      (models unchanged), for FedAvg (9 rounds) and pooled training of models A, A-frozen and B, seeds 0-2;
      client 0 carries most of the leakage, so this shows how much of the effect depends on it.
  (b) lesion multiplicity: recall of leaked test images by the number of sibling images of their lesion
      in the training set (1, 2-3, >= 4), against the recall of new-lesion images of the same client and class
      (standardized to the leaked images' client-by-class composition), for FedAvg of the three encoders.

Intervals: lesion-level cluster bootstrap (1,000 replicates), models fixed, seeds averaged inside each
replicate. Writes results/Client_influence.json.  Usage: python scripts/client_influence.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate2 import kept_classes, lesion_weights, load_run, terms  # noqa: E402

RUNS, SPLITS, SEEDS, NB = "runs", os.path.join("splits", "e1"), [0, 1, 2], 1000
MODELS = {"A": "", "A-frozen": "effb0frozen_", "B": "pandermfrozen_"}


def runs_for(prefix, tag):
    out = []
    for s in SEEDS:
        name = f"resplit_image_seed{s}_val"
        d = os.path.join(RUNS, name, prefix + tag.format(s=s))
        if os.path.exists(os.path.join(d, "preds.npz")):
            df = load_run(d, os.path.join(SPLITS, name + ".csv"))
            sp = pd.read_csv(os.path.join(SPLITS, name + ".csv"))
            ntr = sp[sp.fold == "train"].groupby("lesion_id").size()
            df["n_train_sib"] = df.lesion_id.map(ntr).fillna(0).astype(int)
            out.append((s, df))
    return out


def infl(runs, drop=None, n_boot=NB, seed=7):
    sub = [(s, df[df.center != drop].reset_index(drop=True) if drop is not None else df) for s, df in runs]
    cls = [kept_classes(df) for _, df in sub]
    point = np.mean([np.subtract(*terms(df, np.ones(len(df)), c)[:2]) for (_, df), c in zip(sub, cls)])
    rng = np.random.default_rng(seed)
    boots = [np.mean([np.subtract(*terms(df, lesion_weights(df, rng), c)[:2]) for (_, df), c in zip(sub, cls)])
             for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"inflation": float(point), "ci95": [float(lo), float(hi)]}


def multiplicity(runs, n_boot=NB, seed=11):
    bins = {"1": (1, 1), "2-3": (2, 3), ">=4": (4, 10 ** 6)}

    def stat(df, w):
        res = {}
        new = df[df.new.to_numpy()]
        wn = w[df.new.to_numpy()]
        # recall of new-lesion images per (center, class) cell
        cell = {}
        for (c, k), g in new.assign(w=wn).groupby(["center", "target"]):
            if g.w.sum() > 0:
                cell[(c, k)] = np.sum(g.w * g.correct) / g.w.sum()
        for b, (lo, hi) in bins.items():
            m = (~df.new.to_numpy()) & (df.n_train_sib.to_numpy() >= lo) & (df.n_train_sib.to_numpy() <= hi)
            g = df[m].assign(w=w[m])
            g = g[[(c, k) in cell for c, k in zip(g.center, g.target)]]
            if g.w.sum() == 0:
                res[b] = (np.nan, np.nan)
                continue
            rec_leak = np.sum(g.w * g.correct) / g.w.sum()
            rec_new = np.sum(g.w * np.array([cell[(c, k)] for c, k in zip(g.center, g.target)])) / g.w.sum()
            res[b] = (rec_leak, rec_new)
        return res

    pts = [stat(df, np.ones(len(df))) for _, df in runs]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        bs = [stat(df, lesion_weights(df, rng)) for _, df in runs]
        boots.append({b: np.nanmean([x[b][0] - x[b][1] for x in bs]) for b in bins})
    out = {}
    for b in bins:
        d = [p[b][0] - p[b][1] for p in pts]
        lo, hi = np.nanpercentile([x[b] for x in boots], [2.5, 97.5])
        n_img = int(np.mean([((~df.new) & df.n_train_sib.between(*bins[b])).sum() for _, df in runs]))
        out[b] = {"recall_leaked": float(np.nanmean([p[b][0] for p in pts])),
                  "recall_new_standardized": float(np.nanmean([p[b][1] for p in pts])),
                  "difference": float(np.nanmean(d)), "ci95": [float(lo), float(hi)],
                  "leaked_test_images_per_seed": n_img}
    return out


def main():
    res = {"note": "post hoc (review of 11 Dec 2026); models fixed; lesion bootstrap, 1,000 replicates"}
    for mdl, pre in MODELS.items():
        for tag in ("fedavg_r9_s{s}", "pooled_e20_s{s}"):
            runs = runs_for(pre, tag)
            if len(runs) < len(SEEDS):
                continue
            key = f"{mdl}/{tag.split('_s')[0]}"
            r = {"all_clients": infl(runs)}
            for c in range(6):
                r[f"without_client_{c}"] = infl(runs, drop=c)
            if tag.startswith("fedavg"):
                r["multiplicity"] = multiplicity(runs)
            res[key] = r
            print(key, " | ".join(f"{k}: {100 * v['inflation']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]"
                                  for k, v in r.items() if k != "multiplicity"))
            if "multiplicity" in r:
                for b, v in r["multiplicity"].items():
                    print(f"   siblings in training {b}: leaked {v['recall_leaked']:.3f} vs new {v['recall_new_standardized']:.3f}"
                          f" -> {100 * v['difference']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]"
                          f" ({v['leaked_test_images_per_seed']} images/seed)")
    json.dump(res, open(os.path.join("results", "Client_influence.json"), "w"), indent=2)
    print("saved results/Client_influence.json")


if __name__ == "__main__":
    main()
