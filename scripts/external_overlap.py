"""
E10 overlap rule (ii) (protocol v0.13, Section 5d): near-duplicates between the external sites and
Fed-ISIC2019, from PanDerm-Base plain-view embeddings.

  * All embeddings are centred with the Fed-ISIC2019 mean (all 23,247 images) and L2-normalized.
  * Threshold T, from Fed-ISIC2019 only: over all images whose lesion has at least two images, the cosine
    similarity to the most similar other image of the same lesion; T = its 5th percentile.
  * An external lesion is flagged if any of its images has similarity >= T to any Fed-ISIC2019 image.

Inputs: embeddings/panderm.npz (Fed-ISIC2019), embeddings/panderm_external.npz (external_predict.py),
splits/split_official.csv, splits/external.csv.
Output: results/External_overlap.json (T, counts per site, flagged lesion IDs).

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
    les = sp.lesion_id.astype(str).to_numpy()

    # threshold from same-lesion pairs (Fed-ISIC2019 only)
    groups = pd.Series(np.arange(len(les))).groupby(les).apply(list)
    best = []
    for idx in groups:
        if len(idx) < 2:
            continue
        S = X[idx] @ X[idx].T
        np.fill_diagonal(S, -np.inf)
        best.extend(S.max(1).tolist())
    best = np.array(best)
    T = float(np.percentile(best, 5))
    print(f"same-lesion nearest similarity over {len(best)} Fed-ISIC2019 images: median {np.median(best):.3f}, "
          f"5th percentile T = {T:.3f}")

    e = np.load(os.path.join("embeddings", "panderm_external.npz"))
    E = unit(e["plain"].astype(np.float32), mu)
    ext = pd.read_csv(os.path.join("splits", "external.csv")).set_index("image").loc[e["image"].astype(str)]
    mx = np.empty(len(E), np.float32)
    for i in range(0, len(E), 512):
        mx[i:i + 512] = (E[i:i + 512] @ X.T).max(1)
    ext["max_sim"] = mx
    flagged = sorted(set(ext.loc[ext.max_sim >= T, "lesion_id"].astype(str)))
    per_site = {}
    for s, g in ext.groupby("site"):
        per_site[s] = {"lesions": int(g.lesion_id.nunique()),
                       "flagged_lesions": int(g.loc[g.max_sim >= T, "lesion_id"].nunique()),
                       "median_max_sim": float(g.max_sim.median())}
        print(f"  {s}: {per_site[s]['flagged_lesions']} of {per_site[s]['lesions']} lesions flagged "
              f"(median nearest similarity {per_site[s]['median_max_sim']:.3f})")
    os.makedirs("results", exist_ok=True)
    json.dump({"threshold_T": T, "n_same_lesion_images": int(len(best)), "same_lesion_median": float(np.median(best)),
               "per_site": per_site, "flagged_lesions": flagged},
              open(os.path.join("results", "External_overlap.json"), "w"), indent=2)
    print("saved results/External_overlap.json")


if __name__ == "__main__":
    main()
