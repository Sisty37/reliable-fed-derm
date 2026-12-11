"""
Post hoc extended simulation of per-client conformal thresholds (review of 11 Dec 2026). Extends the
earlier simulation (one family of latent normal scores) to other heterogeneity patterns and score families.

Data model per client c (six clients, 600, 300, 150, 80, 40 and 20 calibration lesions; images per lesion
1 + Poisson(1)): latent z = mu_c + a_lesion + e_image, score s = 1 / (1 + exp(-z)), with
lesion effect a ~ F(0, rho) and image noise e ~ F(0, 1 - rho), rho = 0.4. Scenarios:
  homogeneous      mu_c = 0 for all clients, F normal
  heterogeneous    mu_c = 0.5 * standard-normal quantiles, largest upward shift in the smallest client, F normal
  heterogeneous_rev  the same shifts in reverse order (largest upward shift in the largest client), F normal
  outlier_large    mu = +1.0 for the largest client only, F normal
  outlier_small    mu = +1.0 for the smallest client only, F normal
  heavy_tailed     heterogeneous shifts, F = scaled Student t with 3 degrees of freedom
  skewed           heterogeneous shifts, F = centred and scaled exponential (right-skewed)
True coverage of a threshold q at client c is P(s <= q), estimated from 200,000 fresh images of that client.
Rules (alpha = 0.1, LAC-type quantiles of the calibration scores): global (pooled quantile), client-wise,
EB-ShrinkFCP (Algorithm 1 of the paper). 1,000 calibration draws per scenario.
Writes results/Simulation_extended.json.  Usage: python scripts/sim_eb_extended.py
"""
import json
import math
import os

import numpy as np

ALPHA, RHO, DRAWS, NTRUE = 0.1, 0.4, 1000, 200_000
N_LES = [600, 300, 150, 80, 40, 20]
SH = [-1.38, -0.67, -0.21, 0.21, 0.67, 1.38]      # approx. standard-normal quantiles for six clients


def noise(rng, fam, size, var):
    if fam == "normal":
        x = rng.standard_normal(size)
    elif fam == "t3":
        x = rng.standard_t(3, size) / math.sqrt(3.0)          # unit variance
    elif fam == "exp":
        x = rng.exponential(1.0, size) - 1.0                  # unit variance, right-skewed
    return x * math.sqrt(var)


def sample_client(rng, mu, n_les, fam):
    m = 1 + rng.poisson(1.0, n_les)
    a = np.repeat(noise(rng, fam, n_les, RHO), m)
    e = noise(rng, fam, m.sum(), 1 - RHO)
    return 1 / (1 + np.exp(-(mu + a + e))), n_les


def conformal_q(s, alpha=ALPHA):
    m = len(s)
    r = math.ceil((m + 1) * (1 - alpha))
    return 1.0 if r > m else float(np.sort(s)[r - 1])


def eb(scores, n_les, alpha=ALPHA):
    qs, vs = [], []
    for s, n in zip(scores, n_les):
        s = np.sort(s)
        m = len(s)
        p = math.ceil((m + 1) * (1 - alpha)) / m
        r = math.ceil(p * m)
        q = 1.0 if r > m else s[r - 1]
        pp = min(p, 1.0)
        d = math.ceil(math.sqrt(m * pp * (1 - pp) * m / n))
        val = lambda k: 1.0 if k > m else s[max(1, k) - 1]
        sig = 0.5 * (val(r + d) - val(r - d))
        qs.append(q)
        vs.append(sig ** 2)
    qs, vs = np.array(qs), np.array(vs)
    v = 1 / np.maximum(vs, 1e-6)
    qbar = np.sum(v * qs) / v.sum()
    Q = np.sum(v * (qs - qbar) ** 2)
    K = len(qs)
    tau2 = max(0.0, (Q - (K - 1)) / (v.sum() - np.sum(v ** 2) / v.sum()))
    w = np.where(tau2 > 0, tau2 / (tau2 + vs), 0.0)
    return w * qs + (1 - w) * qbar


def run(name, mus, fam, seed):
    rng = np.random.default_rng(seed)
    true = [np.sort(sample_client(rng, mu, NTRUE // 2, fam)[0]) for mu in mus]
    cov = lambda c, q: np.searchsorted(true[c], q, side="right") / len(true[c])
    out = {r: np.zeros((DRAWS, 6)) for r in ("global", "clientwise", "eb")}
    for d in range(DRAWS):
        sc = [sample_client(rng, mu, n, fam)[0] for mu, n in zip(mus, N_LES)]
        qg = conformal_q(np.concatenate(sc))
        qe = eb(sc, N_LES)
        for c in range(6):
            out["global"][d, c] = cov(c, qg)
            out["clientwise"][d, c] = cov(c, conformal_q(sc[c]))
            out["eb"][d, c] = cov(c, qe[c])
    res = {}
    for r, a in out.items():
        q10 = np.percentile(a, 10, axis=0)
        res[r] = {"mean_cov": a.mean(0).round(4).tolist(), "q10_cov": q10.round(4).tolist(),
                  "worst_mean": float(a.mean(0).min()), "worst_q10": float(q10.min()),
                  "worst_p_below_085": float((a < 0.85).mean(0).max())}
    print(f"{name:15s} " + " | ".join(f"{r}: worst mean {v['worst_mean']:.3f}, worst q10 {v['worst_q10']:.3f}, "
                                      f"max P(<0.85) {v['worst_p_below_085']:.3f}" for r, v in res.items()))
    return res


def main():
    het = [0.5 * x for x in SH]
    scen = {"homogeneous": ([0.0] * 6, "normal"), "heterogeneous": (het, "normal"), "heterogeneous_rev": (het[::-1], "normal"),
            "outlier_large": ([1.0, 0, 0, 0, 0, 0], "normal"), "outlier_small": ([0, 0, 0, 0, 0, 1.0], "normal"),
            "heavy_tailed": (het, "t3"), "skewed": (het, "exp")}
    res = {"note": __doc__.strip().splitlines()[0], "n_lesions": N_LES, "rho": RHO, "draws": DRAWS, "scenarios": {}}
    for i, (k, (mus, fam)) in enumerate(scen.items()):
        res["scenarios"][k] = {"client_shift": mus, "family": fam, **run(k, mus, fam, 100 + i)}
    json.dump(res, open(os.path.join("results", "Simulation_extended.json"), "w"), indent=1)
    print("saved results/Simulation_extended.json")


if __name__ == "__main__":
    main()
