"""
Post hoc analyses added after the pre-submission review (30 December 2026). Existing predictions only, no training.

  1. splits5       inflation (Eq. 1) and retrained-split difference of FedAvg over the five split seeds of E2,
                   with t-intervals over splits (4 df), with and without client 0; E11 t-interval for reference.
  2. patients      share of test images whose lesion / patient is also in training, for random image-, lesion- and
                   patient-level 80/20 splits of PAD-UFES-20 and HIBA (metadata only, 20 repeats).
  3. hiba          H10, H12 and the budget curve at HIBA with calibration and evaluation separated by PATIENT.
  4. personal      lesion-grouped balanced accuracy per client for FedAvg and the personalized methods (RQ3).
  5. seed_sd       standard deviation over seeds of the balanced accuracies by method.
  6. loco_rules    all rules on the 18 LOCO models per encoder with 1,000 draws from one random stream (the stream of
                   faculty_checks.py, so the EB-ShrinkFCP and client-wise values are identical to that file).
  7. e8_seeds      seed-level exposure effects of all 11 E8 models.
  9. fit_inflation Eq. 1 inflation of the 16 models whose training accuracy was measured.
  8. own_bn        Eq. 1 inflation of model A when every client uses its own BatchNorm statistics (FedAvg-FT, 1 step).

Usage (from the repo folder):  python scripts/presubmission_checks.py [--draws 500]
Output: results/Presubmission_checks.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5_conformal as E  # noqa: E402
import external_analysis as X  # noqa: E402
import gate2 as G  # noqa: E402

SD = os.path.join("splits", "e1")


def run(kind, s, name):
    sp = f"resplit_{kind}_seed{s}_val"
    return G.load_run(os.path.join("runs", sp, f"{name}_s{s}"), os.path.join(SD, sp + ".csv"))


def tci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "t_ci95": [float(v.mean() - h), float(v.mean() + h)], "per_split": v.tolist(), "n_splits": len(v)}


def infl(df):
    f, n, _ = G.terms(df, np.ones(len(df)), G.kept_classes(df))
    return f - n


def splits5():
    out = {}
    for m, p in (("A", ""), ("B", "pandermfrozen_")):
        img = [run("image", s, p + "fedavg_r9") for s in range(5)]
        les = [run("lesion", s, p + "fedavg_r9") for s in range(5)]
        o = [d[d.center != 0] for d in img]
        out[m] = {"inflation": tci([infl(d) for d in img]),
                  "retrained_split_difference": tci([G.plain_ba(a) - G.plain_ba(b) for a, b in zip(img, les)]),
                  "inflation_without_client_0": tci([infl(d) for d in o])}
    an = json.load(open("results/Seed_decomposition.json"))
    out["E11_t_ci_over_split_seeds"] = {m: an[m]["anova"]["inflation"]["t_ci_over_split_seeds"] for m in ("A", "A-frozen", "B")}
    return out


def patients(reps=20):
    ex = pd.read_csv("splits/external.csv")
    sets = {"HIBA": ex[ex.dataset == "hiba"][["patient_id", "lesion_id"]]}
    for f in ("splits/padufes20.csv", "splits/split_padufes20.csv"):
        if os.path.exists(f):
            sets["PAD-UFES-20"] = pd.read_csv(f)
    out = {}
    for name, d in sets.items():
        pat = d["patient_id"].astype(str).to_numpy()
        les = np.char.add(np.char.add(pat.astype(str), "|"), d["lesion_id"].astype(str).to_numpy().astype(str))
        out[name] = {"images": len(d), "patients": len(set(pat)), "lesions": len(set(les)),
                     "max_lesions_per_patient": int(pd.DataFrame({"p": pat, "l": les}).groupby("p").l.nunique().max())}
        for unit, g in (("image", np.arange(len(d)).astype(str)), ("lesion", les), ("patient", pat)):
            pp, ll = [], []
            for r in range(reps):
                rng = np.random.default_rng(r)
                u = np.unique(g)
                te = np.isin(g, rng.permutation(u)[: round(0.2 * len(u))])
                pp.append(np.isin(pat[te], pat[~te]).mean())
                ll.append(np.isin(les[te], les[~te]).mean())
            out[name][unit] = {"test_images_patient_in_training": float(np.mean(pp)), "test_images_lesion_in_training": float(np.mean(ll))}
    return out


def evaluate_grouped(src, ext, les, pat, alpha, n_draws, rng):
    """As external_analysis.evaluate_site (LAC), but whole patients are drawn until at least n lesions are labelled,
    and evaluation uses only the other patients."""
    s_src = src["scores"]["lac"][0]
    sets = [s_src[src["center"] == c] for c in range(E.N_CENTERS)]
    ns = [len(np.unique(src["lesion"][src["center"] == c])) for c in range(E.N_CENTERS)]
    eb = [E.eb_inputs(s, alpha, len(s), n) for s, n in zip(sets, ns)]
    h_src = np.histogram(np.clip(s_src, 0, 1), E.BINS)[0]
    s, allp = ext
    up, inv = np.unique(pat, return_inverse=True)
    groups = X.site_groups(pat)
    nles = np.array([len(np.unique(les[g])) for g in groups])
    out = {}
    for n in X.BUDGETS[1:]:
        acc, nn, npat = {k: ([], []) for k in ("global", "local", "eb")}, [], []
        for _ in range(n_draws):
            perm = rng.permutation(len(up))
            k = int(np.searchsorted(np.cumsum(nles[perm]), n)) + 1
            cal = np.concatenate([groups[i] for i in perm[:k]])
            ev = np.concatenate([groups[i] for i in perm[k:]])
            cs, m, nl = s[cal], len(cal), int(nles[perm[:k]].sum())
            nn.append(nl)
            npat.append(k)
            q_loc = E.level_quantile(cs, np.ceil((m + 1) * (1 - alpha)) / m)
            cnt = h_src + np.histogram(np.clip(cs, 0, 1), E.BINS)[0]
            q_glob = E.hist_quantile(cnt, int(np.ceil((cnt.sum() + 1) * (1 - alpha))))
            qe, ve = E.eb_inputs(cs, alpha, m, nl)
            q_eb = E.eb_thresholds(np.array([x[0] for x in eb] + [qe]), np.array([x[1] for x in eb] + [ve]))[-1]
            for key, q in (("global", q_glob), ("local", q_loc), ("eb", q_eb)):
                acc[key][0].append(np.mean(s[ev] <= q))
                acc[key][1].append(np.mean((allp[ev] <= q).sum(1)))
        out[n] = {k: X.stats_of(c, z) for k, (c, z) in acc.items()}
        out[n]["_lesions_drawn"] = float(np.mean(nn))
        out[n]["_patients_drawn"] = float(np.mean(npat))
    return out


def hiba(draws):
    pid = pd.read_csv("splits/external.csv")
    pid = pid[pid.dataset == "hiba"].drop_duplicates("lesion_id").set_index("lesion_id").patient_id
    out = {}
    prim = json.load(open("results/External_E10.json"))["models"]
    for model, pre in X.MODELS.items():
        runs = []
        for sd in range(5):
            src = E.load("runs", SD, sd, f"{pre}fedavg_r9_s{sd}")
            z = np.load(os.path.join("runs", "external", f"{pre}fedavg_r9_s{sd}", "preds.npz"))
            m = z["site"].astype(str) == "hiba"
            p = E.softmax(z["logits"].astype(np.float64)[m] / src["temperature"]["global"])
            y, les = z["target"].astype(int)[m], z["lesion"].astype(str)[m]
            sc = E.scores(p, y)["lac"]
            rng = np.random.default_rng(20261230 + sd)
            runs.append(evaluate_grouped(src["test"], sc, les, pid.loc[les].to_numpy().astype(str), 0.1, draws, rng))
        res = {}
        for n in X.BUDGETS[1:]:
            res[n] = {k: {f: float(np.mean([r[n][k][f] for r in runs])) for f in ("mean_cov", "q10", "p_below_085", "mean_size")}
                      for k in ("global", "local", "eb")}
            res[n]["mean_lesions_drawn"] = float(np.mean([r[n]["_lesions_drawn"] for r in runs]))
            res[n]["mean_patients_drawn"] = float(np.mean([r[n]["_patients_drawn"] for r in runs]))
        r50 = res[50]
        ref = "global" if r50["global"]["q10"] >= r50["local"]["q10"] else "local"
        g = r50["eb"]["q10"] - r50[ref]["q10"]
        other = [prim[model]["H10"]["per_site"][s]["gain_q10"] for s in ("derm7pt", "milk10k")]
        out[model] = {"patient_grouped": res,
                      "lesion_grouped": {n: {k: prim[model]["results"]["hiba"]["lac_0.1"][str(n)][k] for k in ("global", "local", "eb")} for n in X.BUDGETS[1:]},
                      "H10_hiba": {"reference": ref, "gain_q10": g, "size_ratio": r50["eb"]["mean_size"] / r50[ref]["mean_size"], "eb_mean_cov": r50["eb"]["mean_cov"]},
                      "H10_mean_gain_with_grouped_hiba": float(np.mean(other + [g]))}
    out["note"] = "H12 uses no labels and evaluates every image once, so patient grouping does not change its point estimates."
    return out


def personal():
    out = {}
    for m, p, ms in (("A", "", ("fedavg_r9", "fedavgft_r9", "fedbn_r9", "fedper_r9", "local_e20")),
                     ("B", "pandermfrozen_", ("fedavg_r9", "fedavgft_r9", "fedper_r9", "local_e20"))):
        ba = {}
        for k in ms:
            rows = []
            for s in range(5):
                d = run("lesion", s, p + k)
                rows.append([G.plain_ba(d[d.center == c]) for c in range(6)])
            ba[k] = np.array(rows)
        out[m] = {}
        for k in ms:
            diff = ba[k] - ba["fedavg_r9"]
            out[m][k] = {"ba_mean": ba[k].mean(0).tolist(), "ba_sd": ba[k].std(0, ddof=1).tolist(),
                         "diff_mean": diff.mean(0).tolist(), "diff_seeds_positive": (diff > 0).sum(0).tolist(),
                         "diff_mean_of_clients": tci(diff.mean(1))}
    return out


def seed_sd():
    out = {}
    names = ["fedavg_r9", "fedprox_r9", "scaffold_r9", "fedbn_r9", "fedavgft_r9", "fedper_r9", "pooled_e20", "local_e20"]
    for m, p in (("A", ""), ("B", "pandermfrozen_")):
        out[m] = {}
        for k in names:
            if m == "B" and k == "fedbn_r9":
                continue
            out[m][k] = {}
            for kind in ("image", "lesion"):
                ds = [run(kind, s, p + k) for s in range(5)]
                pooled = [G.plain_ba(d) for d in ds]
                mc = [np.mean([G.plain_ba(d[d.center == c]) for c in range(6)]) for d in ds]
                out[m][k][kind] = {"pooled_mean": float(np.mean(pooled)), "pooled_sd": float(np.std(pooled, ddof=1)),
                                   "clients_mean": float(np.mean(mc)), "clients_sd": float(np.std(mc, ddof=1))}
    return out


def loco_rules(n_draws=1000):
    out = {}
    for m, p in (("A", ""), ("B", "pandermfrozen_")):
        rs = []
        for s in (0, 1, 2):
            for h in range(6):
                d = E.load("runs", SD, s, f"{p}fedavg_r9_loco{h}_s{s}")
                rng = np.random.default_rng(20261207 + 10 * h + s)
                rs.append(E.run_splits(E.Unit(d["test"], "lac"), rng, 0.1, n_draws, methods=E.METHODS, k_rule=True))
        out[m] = {}
        for k in E.METHODS:
            cov = np.mean([r[k]["mean_coverage"] for r in rs], 0)
            out[m][k] = {"worst_client_q10": float(np.mean([r[k]["worst_center_q10"] for r in rs])),
                         "q10_per_client": np.mean([r[k]["lower_tail_q10"] for r in rs], 0).tolist(),      # Fig. 7
                         "mean_coverage": cov.tolist(), "min_client_mean_coverage": float(cov.min()),
                         "set_size": float(np.mean([np.mean(r[k]["mean_set_size"]) for r in rs]))}
        g = [r["eb"]["worst_center_q10"] - r["clientwise"]["worst_center_q10"] for r in rs]
        out[m]["eb_minus_clientwise"] = {**tci(g), "n_positive": int(np.sum(np.array(g) > 0))}
    return out


def e8_seed_effects():
    import e8_analysis as E8
    out = {}
    for run_ in json.load(open("results/E8_sibling_exposure.json"))["families"]:
        d = E8.load_family("runs", os.path.join("splits", "e8"), run_, [0, 1, 2])
        out[run_] = [float(E8.metrics(d[s], np.ones(len(d[s]["y"])))["ba"]) for s in (0, 1, 2)]
    return out


def own_bn():
    """Model A with each client's own BatchNorm statistics: the FedAvg-FT runs start from the global model with the
    client's own running statistics (scripts/finetune_fedavg.py); with one local step they are the closest existing
    counterpart of evaluating FedAvg with client-specific statistics. Same Eq. 1 and bootstrap as Gate 2."""
    out = {}
    for name, seeds in (("fedavg_r9", (0, 1, 2)), ("fedavgft1_r9", (0, 1, 2)), ("fedavgft_r9", (0, 1, 2))):
        runs = [(s, run("image", s, name)) for s in seeds]
        r = G.inflation(runs, 2000, seed=12345)
        o = G.inflation([(s, d[d.center != 0]) for s, d in runs], 2000, seed=12345)
        les = [run("lesion", s, name) for s in seeds]
        out[name] = {"inflation": r["inflation"], "ci95": r["ci95"], "per_seed": [x["inflation"] for x in r["per_seed"]],
                     "without_client_0": o["inflation"], "without_client_0_ci95": o["ci95"],
                     "lesion_ba_per_client": [float(np.mean([G.plain_ba(d[d.center == c]) for d in les])) for c in range(6)]}
    return out


def fit_inflation():
    """Eq. 1 inflation (seeds 0-2) of the 16 image-level models whose training accuracy is in BN_and_train_fit.json."""
    out = {}
    for enc, p, ms in (("A", "", ("fedavg_r9", "fedavgft_r9", "fedbn_r9", "fedper_r9", "pooled_e20", "local_e20")),
                       ("A-frozen", "effb0frozen_", ("fedavg_r9", "pooled_e20", "local_e20")),
                       ("B", "pandermfrozen_", ("fedavg_r9", "pooled_e20", "local_e20", "fedavgmlp_r9", "fedper_r9",
                                                "pooledmlp_e20", "localmlp_e20"))):
        for m in ms:
            out[f"{enc}/{m}"] = float(np.mean([infl(run("image", s, p + m)) for s in range(3)]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=500)
    a = ap.parse_args()
    res = {"splits5": splits5(), "patients": patients(), "personal": personal(), "seed_sd": seed_sd(), "loco_rules": loco_rules(), "e8_seed_effects": e8_seed_effects(), "own_bn": own_bn(), "fit_inflation": fit_inflation(), "hiba": hiba(a.draws)}
    json.dump(res, open(os.path.join("results", "Presubmission_checks.json"), "w"), indent=1)
    print("saved results/Presubmission_checks.json")
