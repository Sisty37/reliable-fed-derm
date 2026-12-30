"""
Checks the numbers in the paper against the result files (final check before submission).

1. Key numbers of the abstract and results: each is recomputed from results/*.json, rounded as in the
   text, and searched for in paper/paper_single.tex.
2. Tables and supplement: tables/*.tex and paper/supplement.tex are regenerated from the result files and
   compared with the current versions (they must be identical).

In the copy for double-blind review the folder paper/ is left out: the numbers are then compared with the values
listed in this script (those printed in the paper), and only the tables are regenerated.

Usage (from the repo folder):  python scripts\\verify_numbers.py
"""
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

R = "results"


def j(name):
    return json.load(open(os.path.join(R, name)))


def pts(x, d=1):
    return f"{100 * x:.{d}f}"


def num(x, d=3):
    return f"{x:.{d}f}"


def claims():
    g2, e8, e9 = j("E1_gate2.json"), j("E8_sibling_exposure.json"), j("E9_analysis_panderm.json")
    e7a, e7b = j("E7_analysis.json"), j("E7_analysis_panderm.json")
    loA, loB = j("E6_conformal_loco.json"), j("E6_conformal_loco_pandermfrozen.json")
    e5B = j("E5_conformal_pandermfrozen.json")
    pad, aud = j("E6_padufes.json"), j("Audit_supplement.json")
    cc, sim, ebv = j("Class_conditional.json"), j("Conformal_simulation.json"), j("EB_variants.json")
    nn, bud = j("NN_matched.json"), j("Budget_controls.json")
    f = e8["families"]
    off = {r["client"]: r["leaked_same_client"] + r["leaked_other_client_only"] for r in aud["leakage_official"]}
    out = [
        ("Official-split leakage, client 1 (%)", pts(off[1]), "0.1"),
        ("Official-split leakage, client 0 (%)", f"{100 * off[0]:.0f}", "93"),
        ("Gate 2: FedAvg inflation", pts(g2["fedavg_r9 (PRIMARY)"]["inflation"]), "8.1"),
        ("Gate 2: CI low", pts(g2["fedavg_r9 (PRIMARY)"]["ci95"][0]), "4.7"),
        ("Gate 2: CI high", pts(g2["fedavg_r9 (PRIMARY)"]["ci95"][1]), "11.2"),
        ("Pooled inflation, model A", pts(g2["pooled_e20"]["inflation"]), "16.2"),
        ("FedAvg 27 rounds inflation", pts(g2["fedavg_r27"]["inflation"]), "12.4"),
        ("E8 FedAvg exposure effect", pts(e8["primary"]["effect"]), "9.1"),
        ("E8 CI low", pts(e8["primary"]["ci"][0]), "5.5"),
        ("E8 CI high", pts(e8["primary"]["ci"][1]), "12.3"),
        ("E8 local-only model A", pts(f["local_e20"]["effect"]["ba"]), "28.8"),
        ("E8 smallest effect (model B pooled)", pts(f["pandermfrozen_pooled_e20"]["effect"]["ba"]), "4.5"),
        ("Model B tau_b", num(e7b["point"]["pooled"]["tau_between"], 2), "0.05"),
        ("Model A tau_b", num(e7a["point"]["pooled"]["tau_between"], 2), "0.79"),
        ("H3b model A difference", pts(e7a["point"]["h3b"]["difference"]), "3.2"),
        ("E9 tau_b with two-layer heads", num(e9["point"]["pooled"]["tau_between"], 2), "0.20"),
        ("Global threshold, lowest client mean (model B, E5)", num(min(e5B["lac_a0.1"]["global"]["mean_coverage"]), 2), "0.72"),
        ("Global threshold, lowest client mean (model A, LOCO)", num(min(loA["lac_a0.1"]["global"]["mean_coverage"]), 2), "0.83"),
        ("EB gain model A (5b) (supplement, historical)", pts(loA["tests"]["eb"]["gain"]), "2.3"),
        ("EB gain CI low (supplement, historical)", pts(loA["tests"]["eb"]["ci95"][0]), "0.8"),
        ("EB gain CI high (supplement, historical)", pts(loA["tests"]["eb"]["ci95"][1]), "3.9"),
        ("EB gain model B (5b) (supplement, historical)", pts(loB["tests"]["eb"]["gain"]), "0.5"),
        ("PAD transferred coverage A", num(pad["A"]["lac_a0.1"]["transfer"]["coverage"]), "0.596"),
        ("PAD transferred coverage B", num(pad["B"]["lac_a0.1"]["transfer"]["coverage"]), "0.669"),
        ("Class-conditional: DF coverage, model A LOCO, client-wise", num(cc["isic"]["A/E6_loco"]["clientwise"]["min_class_cov"], 2), "0.58"),
        ("Class-conditional: Mondrian set size, A LOCO", num(cc["isic"]["A/E6_loco"]["mondrian_pooled"]["size"], 1), "3.5"),
        ("Simulation: variance ratio max", num(max(sim["variance_check"]["rho0.2"]["ratio_approx_over_true"]), 1), "2.6"),
        ("Simulation: variance ratio min", num(min(sim["variance_check"]["rho0.6"]["ratio_approx_over_true"]), 1), "1.5"),
        ("EB variants: random-effects mean, largest drop (model B E5)",
         pts(ebv["B/E5"]["prespecified"]["worst_center_q10"] - ebv["B/E5"]["re_mean"]["worst_center_q10"]), "2.2"),
        ("NN matched proximity A-frozen", num(nn["effb0"]["mean"]["sim_matched_diff"], 3), "0.059"),
        ("NN matched proximity model B", num(nn["panderm"]["mean"]["sim_matched_diff"], 3), "0.055"),
        ("1-NN inflation with siblings, A-frozen", pts(nn["effb0"]["mean"]["nn1_std_inflation"]), "25.9"),
        ("1-NN inflation with siblings, model B", pts(nn["panderm"]["mean"]["nn1_std_inflation"]), "25.2"),
        ("Budget: FedAvg-FT 1 step, lesion BA model A", num(bud["A"]["fedavgft1_r9"]["ba_lesion"]), "0.480"),
        ("Budget: FedAvg-FT 30 steps, lesion BA model A", num(bud["A"]["fedavgft30_r9"]["ba_lesion"]), "0.564"),
        ("Budget: local 60 epochs inflation, A-frozen", pts(bud["A-frozen"]["local_e60"]["inflation"]), "7.7"),
        ("Budget: pooled 60 epochs inflation, model B", pts(bud["B"]["pooled_e60"]["inflation"]), "6.3"),
    ]
    # ---- protocol v0.13 (faculty review): E10-E13 and the model-level LOCO summary
    sd = j("Seed_decomposition.json")
    a = {m: sd[m]["anova"] for m in ("A", "A-frozen", "B")}
    out += [
        ("E11 inflation min, model A", pts(a["A"]["inflation"]["range"][0]), "2.2"),
        ("E11 inflation max, model A", pts(a["A"]["inflation"]["range"][1]), "13.3"),
        ("E11 inflation mean, model A", pts(a["A"]["inflation"]["mean"]), "6.9"),
        ("E11 inflation min, A-frozen", pts(a["A-frozen"]["inflation"]["range"][0]), "5.8"),
        ("E11 inflation max, A-frozen", pts(a["A-frozen"]["inflation"]["range"][1]), "13.8"),
        ("E11 inflation min, model B", pts(a["B"]["inflation"]["range"][0]), "5.0"),
        ("E11 split-seed share, model A (%)", f"{100 * a['A']['inflation']['var_share']['split']:.0f}", "65"),
        ("E11 split-seed share, A-frozen (%)", f"{100 * a['A-frozen']['inflation']['var_share']['split']:.0f}", "86"),
        ("E11 split-seed share, model B (%)", f"{100 * a['B']['inflation']['var_share']['split']:.0f}", "96"),
        ("E11 training-seed share, model A (%)", f"{100 * a['A']['inflation']['var_share']['training']:.0f}", "24"),
        ("E11 EB gain mean, model A", pts(a["A"]["eb_gain_q10"]["mean"]), "3.8"),
        ("E11 EB gain min, model A", pts(a["A"]["eb_gain_q10"]["range"][0]), "1.7"),
        ("E11 EB gain max, model A", pts(a["A"]["eb_gain_q10"]["range"][1]), "5.8"),
        ("E11 EB gain mean, model B", pts(a["B"]["eb_gain_q10"]["mean"]), "0.3"),
        ("E11 EB gain max, model B", pts(a["B"]["eb_gain_q10"]["range"][1]), "1.1"),
    ]
    ml = j("Faculty_checks.json")["model_level_eb_vs_clientwise"]
    out += [
        ("LOCO model-level EB gain mean, model A", pts(ml["A"]["mean_gain"]), "2.9"),
        ("LOCO model-level t-interval low, model A", pts(ml["A"]["t_ci"][0]), "2.1"),
        ("LOCO model-level t-interval high, model A", pts(ml["A"]["t_ci"][1]), "3.6"),
        ("LOCO models positive, model A", str(ml["A"]["n_positive"]), "18"),
        ("LOCO model-level EB gain mean, model B", pts(ml["B"]["mean_gain"]), "0.5"),
        ("LOCO model-level t-interval high, model B", pts(ml["B"]["t_ci"][1]), "1.2"),
        ("LOCO models positive, model B", str(ml["B"]["n_positive"]), "11"),
    ]
    bv = j("Bootstrap_validation.json")["summary"]
    out += [
        ("E13 mean interval width, model A", f"{100 * bv['A']['mean_width']:.0f}", "23"),
        ("E13 mean interval width, model B", f"{100 * bv['B']['mean_width']:.0f}", "19"),
        ("E13 bias, model A", pts(bv["A"]["bias_boot_mean_minus_est"]), "2.4"),
    ]
    lf = j("Labelfree_loco.json")
    c0 = {m: [lf[m]["summary"][k]["cov_by_heldout"][0] for k in ("pooled", "eb_prior_mean", "mlls_lsw")] for m in ("A", "B")}
    out += [
        ("E12 client 0 lowest label-free coverage, model A", f"{min(c0['A']):.2f}", "0.58"),
        ("E12 client 0 highest label-free coverage, model A", f"{max(c0['A']):.2f}", "0.64"),
        ("E12 client 0 highest label-free coverage, model B", f"{max(c0['B']):.2f}", "0.68"),
        ("E12 client 0 true-prior weighting, model A", f"{lf['A']['summary']['oracle_lsw']['cov_by_heldout'][0]:.2f}", "0.78"),
        ("E12 client 0 true-prior weighting, model B", f"{lf['B']['summary']['oracle_lsw']['cov_by_heldout'][0]:.2f}", "0.76"),
    ]
    ex = j("External_E10.json")
    m = ex["models"]
    out += [
        ("E10 near-duplicate lesions excluded", str(ex["flagged_lesions_excluded"]), "99"),
        ("E10 H10 gain Derm7pt, model A (neg.)", pts(-m["A"]["H10"]["per_site"]["derm7pt"]["gain_q10"]), "5.7"),
        ("E10 H10 gain HIBA, model A (neg.)", pts(-m["A"]["H10"]["per_site"]["hiba"]["gain_q10"]), "1.2"),
        ("E10 H10 mean gain, model A (neg.)", pts(-m["A"]["H10"]["mean_gain"]), "2.3"),
        ("E10 H10 gain Derm7pt, model B", pts(m["B"]["H10"]["per_site"]["derm7pt"]["gain_q10"]), "0.9"),
        ("E10 H10 gain HIBA, model B", pts(m["B"]["H10"]["per_site"]["hiba"]["gain_q10"]), "0.2"),
        ("E10 H10 mean gain, model B", pts(m["B"]["H10"]["mean_gain"]), "0.6"),
        ("E10 HIBA EB size ratio, model A (% larger)", f"{100 * (m['A']['H10']['per_site']['hiba']['size_ratio'] - 1):.0f}", "22"),
    ]
    for mdl, vals in (("A", ("0.94", "0.87", "0.83")), ("B", ("0.85", "0.83", "0.84"))):
        for s, v in zip(("derm7pt", "hiba", "milk10k"), vals):
            out.append((f"E10 label-free pooled coverage {s}, model {mdl}", f"{m[mdl]['results'][s]['lac_0.1']['0']['pooled']['mean_cov']:.2f}", v))
    out += [
        ("E10 EB prior mean MILK10k, model A", f"{m['A']['results']['milk10k']['lac_0.1']['0']['eb_prior_mean']['mean_cov']:.2f}", "0.84"),
        ("E10 label-shift set size MILK10k, model A", f"{m['A']['results']['milk10k']['lac_0.1']['0']['mlls_lsw']['mean_size']:.1f}", "5.2"),
        ("E10 label-shift set size MILK10k, model B", f"{m['B']['results']['milk10k']['lac_0.1']['0']['mlls_lsw']['mean_size']:.1f}", "4.2"),
        ("E10 pooled set size MILK10k, model A", f"{m['A']['results']['milk10k']['lac_0.1']['0']['pooled']['mean_size']:.1f}", "2.8"),
        ("E10 Derm7pt global set size n=50, model A", f"{m['A']['results']['derm7pt']['lac_0.1']['50']['global']['mean_size']:.2f}", "2.39"),
        ("E10 Derm7pt EB set size n=50, model A", f"{m['A']['results']['derm7pt']['lac_0.1']['50']['eb']['mean_size']:.2f}", "2.18"),
    ]
    return out


def sg(x, d=1):
    """Points as written in the text: a negative value is typeset as $-x$."""
    v = f"{100 * x:.{d}f}"
    return f"${v}$" if v.startswith("-") else v


def rng2(vals, d=2):
    """A range 'lo--hi' as written in the text, from a list of values."""
    return f"{min(vals):.{d}f}--{max(vals):.{d}f}"


def posthoc_claims():
    """Post hoc analyses added after the external review (Supplementary S23-S25)."""
    ci = j("Client_influence.json")
    fa = ("A/fedavg_r9", "A-frozen/fedavg_r9", "B/fedavg_r9")
    out = [
        ("S23 FedAvg inflation without client 0, model A", pts(ci["A/fedavg_r9"]["without_client_0"]["inflation"]), "2.1"),
        ("S23 ... 95% CI low, model A", sg(ci["A/fedavg_r9"]["without_client_0"]["ci95"][0]), "$-1.7$"),
        ("S23 ... 95% CI high, model A", pts(ci["A/fedavg_r9"]["without_client_0"]["ci95"][1]), "4.5"),
        ("S23 FedAvg inflation without client 0, A-frozen", pts(ci["A-frozen/fedavg_r9"]["without_client_0"]["inflation"]), "0.9"),
        ("S23 FedAvg inflation without client 0, model B", pts(ci["B/fedavg_r9"]["without_client_0"]["inflation"]), "1.9"),
        ("S23 pooled inflation without client 0, model A", pts(ci["A/pooled_e20"]["without_client_0"]["inflation"]), "7.7"),
        ("S23 ... 95% CI, model A pooled", f"{pts(ci['A/pooled_e20']['without_client_0']['ci95'][0])}--{pts(ci['A/pooled_e20']['without_client_0']['ci95'][1])}", "3.6--10.0"),
        ("S23 largest change leaving out client 1-5", pts(max(abs(v[f"without_client_{o}"]["inflation"] - v["all_clients"]["inflation"])
                                                           for k, v in ci.items() if k != "note" for o in range(1, 6))), "1.4"),
        ("S23 recall gain, >=4 training images (range)", rng2([100 * ci[k]["multiplicity"][">=4"]["difference"] for k in fa], 0), "13--14"),
        ("S23 recall gain, 1 training image (range)", rng2([100 * ci[k]["multiplicity"]["1"]["difference"] for k in fa], 0), "1--4"),
    ]
    sc = j("Simulation_extended.json")["scenarios"]
    large, small = ("heterogeneous_rev", "outlier_large"), ("heterogeneous", "outlier_small", "heavy_tailed", "skewed")
    out += [
        ("S24 EB worst-client q10, large shifted clients", rng2([sc[s]["eb"]["worst_q10"] for s in large]), "0.88--0.89"),
        ("S24 client-wise worst-client q10, same", rng2([sc[s]["clientwise"]["worst_q10"] for s in large]), "0.83--0.84"),
        ("S24 EB lowest client mean, small shifted client", rng2([sc[s]["eb"]["worst_mean"] for s in small]), "0.78--0.85"),
    ]
    ee = j("Equal_epoch.json")
    for mdl, v in (("A-frozen", ("9.0", "8.2", "0.8", "$-1.1$", "3.1", "0.430", "0.417")),
                   ("B", ("8.6", "8.7", "$-0.1$", "$-1.4$", "1.3", "0.525", "0.507"))):
        e = ee[mdl]
        got = (pts(e["inflation_equal_epoch"]["point"]), pts(e["inflation_fixed_step"]["point"]),
               sg(e["difference_equal_minus_fixed"]["point"]), sg(e["difference_equal_minus_fixed"]["ci95"][0]),
               sg(e["difference_equal_minus_fixed"]["ci95"][1]),
               num(e["lesion_ba_pooled"]["fixed"]), num(e["lesion_ba_pooled"]["equal"]))
        names = ("inflation equal-epoch", "inflation fixed-step", "difference", "difference CI low",
                 "difference CI high", "lesion BA pooled fixed", "lesion BA pooled equal")
        out += [(f"S25 {n}, {mdl}", g, t) for n, g, t in zip(names, got, v)]
    return out


def review_claims():
    """Analyses added after the pre-submission review (results/Presubmission_checks.json): value and phrase in the text."""
    r = j("Presubmission_checks.json")
    s5, hb, pc, lo = r["splits5"], r["hiba"], r["personal"], r["loco_rules"]
    t = lambda v, dash="--": f"{sg(v['t_ci95'][0])}{dash}{sg(v['t_ci95'][1])}"
    out = []
    for m, inf, wo, rd in (("A", "6.8|1.0--12.5", "2.5|$-3.0$ to 8.0", "8.2|4.8--11.6"), ("B", "8.8|3.6--13.9", "3.7|$-2.6$ to 10.1", "6.7|3.6--9.9")):
        for key, txt, d in (("inflation", inf, "--"), ("inflation_without_client_0", wo, " to "), ("retrained_split_difference", rd, "--")):
            a, b = txt.split("|")
            out += [(f"Five splits {key}, model {m}", pts(s5[m][key]["mean"]), a), (f"  t-interval, model {m}", t(s5[m][key], d), b)]
    e = s5["E11_t_ci_over_split_seeds"]["A"]
    out.append(("E11 t-interval over split seeds, model A", f"{sg(e[0])} to {pts(e[1])}", "$-1.5$ to 15.2"))
    b = r["own_bn"]["fedavgft1_r9"]
    out += [("Own BatchNorm inflation", pts(b["inflation"]), "8.2"), ("  CI", f"{pts(b['ci95'][0])}--{pts(b['ci95'][1])}", "5.0--11.5"),
            ("  without client 0", pts(b["without_client_0"]), "2.4"),
            ("  CI", f"{sg(b['without_client_0_ci95'][0])} to {pts(b['without_client_0_ci95'][1])}", "$-1.0$ to 5.0")]
    fit = j("BN_and_train_fit.json")
    w, x = (fit["own_batchnorm"][f"inflation_seeds0-2_{q}"] for q in ("all_clients", "without_client_0"))
    out += [("Client-specific BatchNorm, inflation", pts(w["inflation"]), "8.1"), ("  CI", f"{pts(w['ci95'][0])}--{pts(w['ci95'][1])}", "4.9--11.4"),
            ("  without client 0", pts(x["inflation"]), "2.3"), ("  CI", f"{sg(x['ci95'][0])} to {pts(x['ci95'][1])}", "$-1.0$ to 5.0")]
    from scipy.stats import spearmanr
    tb = {k: sum(q["train_ba"] for q in v) / len(v) for k, v in fit["train_fit"].items()}
    for lab, pre, txt in (("16 models", "", "0.81"), ("model A", "A/", "0.89"), ("model B", "B/", "0.75")):
        ks = [k for k in tb if k.startswith(pre)]
        out.append((f"Training BA vs inflation, Spearman, {lab}", num(spearmanr([tb[k] for k in ks], [r["fit_inflation"][k] for k in ks]).statistic, 2), txt))
    for k, txt in (("A/fedavg_r9", "0.665"), ("A/local_e20", "0.950"), ("A/pooled_e20", "0.915"), ("B/fedper_r9", "0.862"), ("B/fedavg_r9", "0.658")):
        out.append((f"Training BA {k}", num(tb[k]), txt))
    for m, k, a, c in (("A", "fedbn_r9", "4.5", "1.6--7.4"), ("A", "fedavgft_r9", "3.4", "0.5--6.2"), ("A", "fedper_r9", "1.8", "$-1.2$ to 4.8"),
                       ("B", "fedavgft_r9", "0.8", "0.4--1.1"), ("B", "fedper_r9", "$-4.6$", "$-10.2$ to 1.0")):
        v = pc[m][k]["diff_mean_of_clients"]
        out += [(f"RQ3 {k} minus FedAvg, model {m}", sg(v["mean"]), a), ("  t-interval", t(v, " to " if "to" in c else "--"), c)]
    out += [("RQ3 FedPer client 4, model A", pts(pc["A"]["fedper_r9"]["diff_mean"][4]), "22.8"),
            ("RQ3 FedPer client 5, model A (loss)", pts(-pc["A"]["fedper_r9"]["diff_mean"][5]), "23.6")]
    for m, mc, q, eb, g in (("A", "0.891", "0.806", "0.896", "$-2.9$"), ("B", "0.894", "0.814", "0.897", "0.5")):
        v = hb[m]["patient_grouped"]["50"]
        out += [(f"HIBA by patient, local mean coverage, model {m}", num(v["local"]["mean_cov"]), mc), ("  q10", num(v["local"]["q10"]), q),
                ("  EB mean coverage", num(v["eb"]["mean_cov"]), eb), ("  H10 mean gain", sg(hb[m]["H10_mean_gain_with_grouped_hiba"]), g)]
    for m, q, g in (("A", "0.808", "2.9"), ("B", "0.799", "0.5")):
        out += [(f"LOCO client-wise q10, model {m}", num(lo[m]["clientwise"]["worst_client_q10"]), q), ("  EB gain", pts(lo[m]["eb_minus_clientwise"]["mean"]), g)]
    p = r["patients"]
    out += [("Patient overlap, lesion split, PAD (%)", f"{100 * p['PAD-UFES-20']['lesion']['test_images_patient_in_training']:.0f}", "41"),
            ("Patient overlap, lesion split, HIBA (%)", f"{100 * p['HIBA']['lesion']['test_images_patient_in_training']:.0f}", "62")]
    return out


def main():
    has_paper = os.path.exists(os.path.join("paper", "paper_single.tex"))
    flat = supp = ""
    if has_paper:
        flat = re.sub(r"\s+", " ", open(os.path.join("paper", "paper_single.tex"), encoding="utf-8").read())
        supp = re.sub(r"\s+", " ", open(os.path.join("paper", "supplement.tex"), encoding="utf-8").read())
    else:
        print("Manuscript sources (paper/) are not in this copy: numbers are compared with the values printed in the paper.")
    bad = 0
    print("=== 1. Key numbers: result file vs paper text ===")
    for label, computed, in_text in claims() + posthoc_claims() + review_claims():
        same = computed == in_text
        pat = r"(?<![\d.])" + re.escape(in_text) + r"(?![\d])"
        found = "(supplement" not in label and re.search(pat, flat) is not None
        if not found and re.search(pat, supp) is not None:      # results moved to Online Resource 1 (30 Dec 2026)
            found, label = True, label + " [supplement]"
        ok = same and (found or not has_paper)
        bad += not ok
        why = "" if ok else (f"  <- result file gives {computed}, text has {in_text}" if not same else "  <- not found in paper text")
        print(f"  {'OK  ' if ok else 'FAIL'} {label:62s} {computed:>6s}{why}")

    print("=== 2. Tables and supplement regenerated from the result files ===")
    tmp = tempfile.mkdtemp()
    for p in ["tables"] + ([os.path.join("paper", "supplement.tex")] if has_paper else []):
        dst = os.path.join(tmp, os.path.basename(p))
        shutil.copytree(p, dst) if os.path.isdir(p) else shutil.copy(p, dst)
    for s in ("make_tables.py", "make_supplement.py") if has_paper else ("make_tables.py",):
        r = subprocess.run([sys.executable, os.path.join("scripts", s)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  FAIL {s}: {r.stderr.strip()[-300:]}")
            bad += 1
    pairs = [(os.path.join(tmp, "tables", f), os.path.join("tables", f)) for f in os.listdir(os.path.join(tmp, "tables"))
             if f.endswith(".tex")]
    if has_paper:
        pairs.append((os.path.join(tmp, "supplement.tex"), os.path.join("paper", "supplement.tex")))
    for old, new in pairs:
        a = open(old, encoding="utf-8").read().replace("\r", "")
        b = open(new, encoding="utf-8").read().replace("\r", "")
        ok = a == b
        bad += not ok
        print(f"  {'OK  ' if ok else 'FAIL'} {os.path.relpath(new)}{'' if ok else '  <- differs from the version regenerated now'}")
    print()
    print("ALL NUMBERS MATCH" if bad == 0 else f"{bad} CHECK(S) FAILED - send this output")


if __name__ == "__main__":
    main()
