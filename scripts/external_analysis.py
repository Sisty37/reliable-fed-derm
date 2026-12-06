"""
E10 (protocol v0.13, Section 5d): confirmatory test of EB-ShrinkFCP (H10) and label-free transfer (H12) on new
dermoscopy sites (MILK10k, HIBA, Derm7pt). Choices fixed in the protocol before any prediction existed.

Inputs: runs/external/<run>/preds.npz (external_predict.py), results/External_overlap.json (external_overlap.py),
the lesion-grouped FedAvg models of E5 (seeds 0-4; Fed-ISIC2019 test and validation predictions).

For each model (A, B), seed, site, score (LAC; APS), alpha (0.1; 0.05, 0.2 with LAC):
  * temperature: global temperature of E5 (Fed-ISIC2019 validation lesions);
  * federation: the six Fed-ISIC2019 centers (calibration = each center's full test set of that seed) + the new site;
  * budget n in {0, 25, 50, 100, 200} labelled lesions of the site (skipped if n > half the site's lesions),
    500 random draws; evaluation on all images of the site's other lesions;
  * methods (n > 0): global (federated histogram quantile over sources + the site's n lesions), local (the site's own
    quantile), eb (EB-ShrinkFCP over the seven clients, Section 5b); (n = 0): pooled (source-pooled quantile),
    eb_prior_mean, mlls_lsw; evaluated on all images of the site.
Statistics: mean coverage, q10 over draws, P(coverage < 0.85), mean set size; seeds averaged within a site.
H10 (n = 50, alpha 0.1, LAC), per model: reference = higher-q10 of global and local per site; confirmed if
  gain > 0 at every site, mean gain >= 2 points, EB set size <= 1.10 x reference and EB mean coverage >= 0.89 at
  every site. H12 (n = 0): a label-free method fails at a site if its seed-averaged coverage < 0.85.

Usage (from the repo folder):
  python scripts/external_analysis.py                 # primary (overlap-flagged lesions excluded)
  python scripts/external_analysis.py --keep-flagged  # sensitivity
Output: results/External_E10.json (or External_E10_keepflagged.json)
"""
import argparse
import json
import math
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5_conformal as E  # noqa: E402
import labelfree as L  # noqa: E402

BUDGETS = [0, 25, 50, 100, 200]
CONFIGS = [("lac", 0.1), ("aps", 0.1), ("lac", 0.05), ("lac", 0.2)]
MODELS = {"A": "", "B": "pandermfrozen_"}


def site_groups(lesion):
    _, inv = np.unique(lesion, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inv))[:-1])


def stats_of(cov, size):
    cov, size = np.asarray(cov), np.asarray(size)
    return {"mean_cov": float(cov.mean()), "q10": float(np.percentile(cov, 10)),
            "p_below_085": float(np.mean(cov < 0.85)), "mean_size": float(size.mean())}


def evaluate_site(src, ext, groups, score, alpha, n_draws, rng):
    """src: Fed-ISIC2019 test dict (scores, center, lesion, y); ext: site dict (s, all, y, p). One seed."""
    s_src = src["scores"][score][0]
    c_src, les_src, y_src = src["center"], src["lesion"], src["y"]
    src_sets = [s_src[c_src == c] for c in range(E.N_CENTERS)]
    src_n = [len(np.unique(les_src[c_src == c])) for c in range(E.N_CENTERS)]
    src_eb = [E.eb_inputs(s, alpha, len(s), n) for s, n in zip(src_sets, src_n)]
    src_counts = np.histogram(np.clip(s_src, 0, 1), E.BINS)[0]
    s_ext, all_ext = ext["scores"][score]
    out = {}
    # n = 0: label-free
    pi_s = L.class_freq(y_src)
    q0 = {"pooled": L.pooled_threshold(s_src, alpha), "eb_prior_mean": L.eb_prior_mean(src_sets, src_n, alpha),
          "mlls_lsw": L.lsw_threshold(s_src, y_src, L.mlls_prior(ext["p"], pi_s), pi_s, alpha)}
    out[0] = {}
    for k, q in q0.items():
        cov_cls = {int(c): float(np.mean(s_ext[ext["y"] == c] <= q)) for c in np.unique(ext["y"])}
        out[0][k] = dict(stats_of([np.mean(s_ext <= q)], [np.mean((all_ext <= q).sum(1))]), per_class_cov=cov_cls)
    nl = len(groups)
    for n in BUDGETS[1:]:
        if n > nl // 2:
            continue
        acc = {m: ([], []) for m in ("global", "local", "eb")}
        for _ in range(n_draws):
            perm = rng.permutation(nl)
            cal = np.concatenate([groups[i] for i in perm[:n]])
            ev = np.concatenate([groups[i] for i in perm[n:]])
            cs = s_ext[cal]
            m = len(cs)
            q_loc = E.level_quantile(cs, math.ceil((m + 1) * (1 - alpha)) / m)
            counts = src_counts + np.histogram(np.clip(cs, 0, 1), E.BINS)[0]
            q_glob = E.hist_quantile(counts, math.ceil((counts.sum() + 1) * (1 - alpha)))
            qe, ve = E.eb_inputs(cs, alpha, m, n)
            q_eb = E.eb_thresholds(np.array([x[0] for x in src_eb] + [qe]), np.array([x[1] for x in src_eb] + [ve]))[-1]
            for k, q in (("global", q_glob), ("local", q_loc), ("eb", q_eb)):
                acc[k][0].append(np.mean(s_ext[ev] <= q))
                acc[k][1].append(np.mean((all_ext[ev] <= q).sum(1)))
        out[n] = {k: stats_of(c, s) for k, (c, s) in acc.items()}
    return out


def seed_mean(per_seed):
    out = {}
    for n in per_seed[0]:
        out[n] = {}
        for k in per_seed[0][n]:
            out[n][k] = {f: float(np.mean([ps[n][k][f] for ps in per_seed])) for f in ("mean_cov", "q10", "p_below_085", "mean_size")}
            out[n][k]["seed_values_q10"] = [ps[n][k]["q10"] for ps in per_seed]
            out[n][k]["seed_values_cov"] = [ps[n][k]["mean_cov"] for ps in per_seed]
    return out


def h10(res_model, sites):
    per, gains = {}, []
    for st in sites:
        r = res_model[st]["lac_0.1"].get(50)
        if r is None:
            per[st] = {"skipped": "fewer than 100 lesions"}
            continue
        ref = "global" if r["global"]["q10"] >= r["local"]["q10"] else "local"
        g = r["eb"]["q10"] - r[ref]["q10"]
        seed_g = [a - b for a, b in zip(r["eb"]["seed_values_q10"], r[ref]["seed_values_q10"])]
        per[st] = {"reference": ref, "gain_q10": g, "seed_gains": seed_g, "eb_q10": r["eb"]["q10"], "ref_q10": r[ref]["q10"],
                   "size_ratio": r["eb"]["mean_size"] / r[ref]["mean_size"], "eb_mean_cov": r["eb"]["mean_cov"]}
        gains.append(g)
    ok = [p for p in per.values() if "gain_q10" in p]
    crit = {"gain_positive_every_site": all(p["gain_q10"] > 0 for p in ok),
            "mean_gain_ge_2pts": bool(np.mean(gains) >= 0.02) if gains else False,
            "size_ratio_le_1.10_every_site": all(p["size_ratio"] <= 1.10 for p in ok),
            "eb_mean_cov_ge_0.89_every_site": all(p["eb_mean_cov"] >= 0.89 for p in ok)}
    return {"per_site": per, "mean_gain": float(np.mean(gains)) if gains else None, "criteria": crit,
            "confirmed": bool(ok) and all(crit.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-flagged", action="store_true")
    ap.add_argument("--draws", type=int, default=500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ext-dir", default=os.path.join("runs", "external"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    flagged = set()
    if not a.keep_flagged:
        ov = os.path.join("results", "External_overlap.json")
        assert os.path.exists(ov), "run external_overlap.py first (or pass --keep-flagged)"
        flagged = set(json.load(open(ov))["flagged_lesions"])
    out = {"flagged_lesions_excluded": len(flagged), "draws": a.draws, "seeds": a.seeds, "models": {}}
    for model, prefix in MODELS.items():
        per_seed = {}
        site_info = {}
        for s in a.seeds:
            src = E.load("runs", os.path.join("splits", "e1"), s, f"{prefix}fedavg_r9_s{s}")
            T = src["temperature"]["global"]
            z = np.load(os.path.join(a.ext_dir, f"{prefix}fedavg_r9_s{s}", "preds.npz"))
            keep = ~np.isin(z["lesion"].astype(str), list(flagged))
            p = E.softmax(z["logits"].astype(np.float64)[keep] / T)
            y = z["target"].astype(int)[keep]
            site, les = z["site"].astype(str)[keep], z["lesion"].astype(str)[keep]
            sc = E.scores(p, y)
            for st in sorted(np.unique(site)):
                m = site == st
                ext = {"scores": {k: (v[0][m], v[1][m]) for k, v in sc.items()}, "y": y[m], "p": p[m]}
                groups = site_groups(les[m])
                site_info[st] = {"images": int(m.sum()), "lesions": len(groups),
                                 "class_lesions": {int(c): int(len(np.unique(les[m][y[m] == c]))) for c in np.unique(y[m])}}
                for score, alpha in CONFIGS:
                    key = f"{score}_{alpha}"
                    rng = np.random.default_rng(20261207 + 1000 * s + zlib.crc32(st.encode()) % 997 + int(alpha * 100))
                    per_seed.setdefault(st, {}).setdefault(key, []).append(
                        evaluate_site(src["test"], ext, groups, score, alpha, a.draws, rng))
            print(f"model {model} seed {s} done (temperature {T:.3f})", flush=True)
        res = {st: {key: seed_mean(v) for key, v in d.items()} for st, d in per_seed.items()}
        for st in res:                                   # per-class coverage at n = 0 (LAC 0.1), seed-averaged
            ps = per_seed[st]["lac_0.1"]
            res[st]["per_class_cov_n0"] = {k: {c: float(np.mean([x[0][k]["per_class_cov"][c] for x in ps]))
                                               for c in ps[0][0][k]["per_class_cov"]} for k in ps[0][0]}
        sites = sorted(res)
        dec = h10(res, sites)
        h12 = {k: {st: {"mean_cov": res[st]["lac_0.1"][0][k]["mean_cov"],
                        "fails": res[st]["lac_0.1"][0][k]["mean_cov"] < 0.85} for st in sites}
               for k in ("pooled", "eb_prior_mean", "mlls_lsw")}
        need = {}
        for st in sites:
            need[st] = {}
            for k in ("global", "local", "eb"):
                ok = [n for n in BUDGETS[1:] if n in res[st]["lac_0.1"] and res[st]["lac_0.1"][n][k]["mean_cov"] >= 0.89
                      and res[st]["lac_0.1"][n][k]["q10"] >= 0.85]
                need[st][k] = min(ok) if ok else None
        out["models"][model] = {"sites": site_info, "results": res, "H10": dec, "H12": h12, "budget_needed": need}
        print(f"\n=== model {model} ===")
        for st in sites:
            r = res[st]["lac_0.1"]
            print(f"  {st} ({site_info[st]['lesions']} lesions): n=0 coverage pooled {r[0]['pooled']['mean_cov']:.3f}, "
                  f"EB prior {r[0]['eb_prior_mean']['mean_cov']:.3f}, MLLS-LSW {r[0]['mlls_lsw']['mean_cov']:.3f}")
            for n in BUDGETS[1:]:
                if n in r:
                    print(f"     n={n:3d}: q10 global {r[n]['global']['q10']:.3f} local {r[n]['local']['q10']:.3f} "
                          f"EB {r[n]['eb']['q10']:.3f} | mean cov {r[n]['global']['mean_cov']:.3f} {r[n]['local']['mean_cov']:.3f} "
                          f"{r[n]['eb']['mean_cov']:.3f} | size {r[n]['global']['mean_size']:.2f} {r[n]['local']['mean_size']:.2f} "
                          f"{r[n]['eb']['mean_size']:.2f}")
        for st, p in dec["per_site"].items():
            if "gain_q10" in p:
                print(f"  H10 {st}: EB - {p['reference']} q10 gain {100 * p['gain_q10']:+.2f} pts (seeds "
                      + ", ".join(f"{100 * g:+.1f}" for g in p["seed_gains"]) + f"), size ratio {p['size_ratio']:.3f}, "
                      f"EB mean coverage {p['eb_mean_cov']:.3f}")
        print(f"  H10 model {model}: mean gain {100 * (dec['mean_gain'] or 0):+.2f} pts, criteria {dec['criteria']} -> "
              f"{'CONFIRMED' if dec['confirmed'] else 'NOT CONFIRMED'}")
    a.out = a.out or os.path.join("results", "External_E10_keepflagged.json" if a.keep_flagged else "External_E10.json")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
