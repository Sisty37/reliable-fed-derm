"""
E10 overlap check (protocol v0.13, Section 5d, with the deviation of 8 Dec 2026): near-duplicates between the
external sites and Fed-ISIC2019, from PanDerm-Base plain-view embeddings (centred with the Fed-ISIC2019 mean,
L2-normalized).

Two thresholds are computed on Fed-ISIC2019 only and both are reported:
  * T_prereg (rule as pre-registered): 5th percentile, over images whose lesion has >= 2 images, of the cosine
    similarity to the most similar other image of the same lesion. It flagged every external lesion (the nearest
    Fed-ISIC2019 image of ANY lesion is usually more similar than that), so it cannot separate duplicates.
  * T (rule used, deviation of 8 Dec 2026, fixed before any E10 analysis was run): the 99th percentile, over all
    Fed-ISIC2019 images, of the similarity to the most similar image of a DIFFERENT lesion. An external lesion is
    flagged if any of its images is more similar to some Fed-ISIC2019 image than 99% of Fed-ISIC2019 images are to
    their closest different lesion. With no true duplicates about 1% of lesions are expected to be flagged.
Also reported: counts at the 99.9th percentile.

Inputs: embeddings/panderm.npz, embeddings/panderm_external.npz, splits/split_official.csv, splits/external.csv.
Output: results/External_overlap.json (thresholds, counts per site, flagged lesion IDs for rule T).

Usage (from the repo folder):  python scripts/external_overlap.py
"""
import json
import os

import numpy as np
import pandas as pd


def unit(x, mu):
    x = x - mu
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def main():
    z = np.load(os.path.join("embeddings", "panderm.npz"))
    names, plain = z["image"].astype(str), z["plain"].astype(np.float32)
    mu = plain.mean(0)
    X = unit(plain, mu)
    sp = pd.read_csv(os.path.join("splits", "split_official.csv")).set_index("image").loc[names]
    codes = pd.factorize(sp.lesion_id.astype(str).to_numpy())[0]

    # same-lesion nearest similarity (pre-registered threshold) and different-lesion nearest similarity (threshold used)
    same = np.full(len(X), np.nan, np.float32)
    diff = np.empty(len(X), np.float32)
    for i in range(0, len(X), 1024):
        rows = np.arange(i, min(i + 1024, len(X)))
        S = X[rows] @ X.T
        S[rows - i, rows] = -np.inf
        same_mask = codes[rows][:, None] == codes[None, :]
        s_same = np.where(same_mask, S, -np.inf).max(1)
        same[rows] = np.where(np.isfinite(s_same), s_same, np.nan)
        diff[rows] = np.where(same_mask, -np.inf, S).max(1)
    same = same[~np.isnan(same)]
    T_prereg = float(np.percentile(same, 5))
    T = float(np.percentile(diff, 99))
    T999 = float(np.percentile(diff, 99.9))
    print(f"same-lesion nearest similarity ({len(same)} images): median {np.median(same):.3f}, 5th percentile "
          f"T_prereg = {T_prereg:.3f}")
    print(f"different-lesion nearest similarity ({len(diff)} images): median {np.median(diff):.3f}, 99th percentile "
          f"T = {T:.3f}, 99.9th percentile {T999:.3f}")

    e = np.load(os.path.join("embeddings", "panderm_external.npz"))
    E = unit(e["plain"].astype(np.float32), mu)
    ext = pd.read_csv(os.path.join("splits", "external.csv")).set_index("image").loc[e["image"].astype(str)]
    mx = np.empty(len(E), np.float32)
    for i in range(0, len(E), 512):
        mx[i:i + 512] = (E[i:i + 512] @ X.T).max(1)
    ext["max_sim"] = mx
    per_site = {}
    for s, g in ext.groupby("site"):
        per_site[s] = {"lesions": int(g.lesion_id.nunique()),
                       "flagged_T": int(g.loc[g.max_sim >= T, "lesion_id"].nunique()),
                       "flagged_T999": int(g.loc[g.max_sim >= T999, "lesion_id"].nunique()),
                       "flagged_T_prereg": int(g.loc[g.max_sim >= T_prereg, "lesion_id"].nunique()),
                       "median_max_sim": float(g.max_sim.median())}
        p = per_site[s]
        print(f"  {s}: flagged {p['flagged_T']} of {p['lesions']} lesions at T (99.9th: {p['flagged_T999']}; "
              f"pre-registered rule: {p['flagged_T_prereg']}); median nearest similarity {p['median_max_sim']:.3f}")
    flagged = sorted(set(ext.loc[ext.max_sim >= T, "lesion_id"].astype(str)))
    os.makedirs("results", exist_ok=True)
    json.dump({"rule_used": "different-lesion nearest similarity, 99th percentile (deviation of 8 Dec 2026)",
               "threshold_T": T, "threshold_T_999": T999, "threshold_T_prereg": T_prereg,
               "same_lesion_median": float(np.median(same)), "different_lesion_median": float(np.median(diff)),
               "per_site": per_site, "flagged_lesions": flagged},
              open(os.path.join("results", "External_overlap.json"), "w"), indent=2)
    print(f"saved results/External_overlap.json ({len(flagged)} lesions flagged at T)")


if __name__ == "__main__":
    main()
