"""
Main-paper tables (Table I-IV) as LaTeX (booktabs, IEEE two-column layout), built only from the
result files in results/, splits/ and runs/split_official/ (no hand-typed numbers).

Usage (from the repo folder):  python scripts\\make_tables.py
Writes tables/Table1_dataset.tex ... tables/Table4_conformal.tex and tables/tables_preview.tex
(a stand-alone document that \\input's all four, for checking with pdflatex).
LaTeX packages needed in the paper: booktabs, multirow.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

R, OUT = "results", "tables"
NAMES = {"fedavg_r9": "FedAvg", "fedprox_r9": "FedProx", "scaffold_r9": "SCAFFOLD", "fedbn_r9": "FedBN",
         "fedavgft_r9": "FedAvg-FT", "fedper_r9": "FedPer", "pooled_e20": "Pooled", "local_e20": "Local-only"}
ORDER = ["fedavg_r9", "fedprox_r9", "scaffold_r9", "fedbn_r9", "fedavgft_r9", "fedper_r9", "pooled_e20", "local_e20"]


def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)


def pts(x, ci=None, sign=True):
    """Value in points (x100) with one decimal and an optional 95% interval."""
    f = "{:+.1f}" if sign else "{:.1f}"
    s = f.format(100 * x)
    if ci is not None:
        s += " [" + f.format(100 * ci[0]) + ", " + f.format(100 * ci[1]) + "]"
    return s.replace("-", "$-$")


def write(name, body):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        f.write(body)
    print(f"saved {OUT}/{name}")


# ---------------------------------------------------------------- Table I: clients
SOURCE = {0: "BCN20000", 1: "HAM vidir\\_molemax", 2: "HAM vidir\\_modern", 3: "HAM rosendahl", 4: "MSK",
          5: "HAM vienna\\_dias"}


def table1():
    sp = pd.read_csv(os.path.join("splits", "split_official.csv"))
    au = load("Audit_supplement.json")
    off = {r["client"]: r for r in au["leakage_official"]}
    pc = load("E7_analysis.json")["point"]["per_center"]
    rows = []
    for c in range(6):
        g = sp[sp.center == c]
        lo = off[c]["leaked_same_client"] + off[c]["leaked_other_client_only"]
        rows.append(f"{c} & {SOURCE[c]} & {len(g):,} & {g.lesion_id.nunique():,} & {len(g) / g.lesion_id.nunique():.2f} & "
                    f"{100 * lo:.1f} & {100 * pc['leakage_rate'][c]:.1f} & {pc['new_lesion_images'][c]:.0f} \\\\")
    lo = off["all"]["leaked_same_client"] + off["all"]["leaked_other_client_only"]
    tot = (f"All & & {len(sp):,} & {sp.lesion_id.nunique():,}$^a$ & {len(sp) / sp.lesion_id.nunique():.2f} & "
           f"{100 * lo:.1f} & {100 * np.average(pc['leakage_rate'], weights=[off[c]['test_images'] for c in range(6)]):.1f} & "
           f"{sum(pc['new_lesion_images']):,.0f} \\\\")
    body = r"""\begin{table}[!t]
\centering
\caption{Fed-ISIC2019 clients (``centers'' in FLamby), defined by acquisition source; clients 1, 2 and 5
come from one institution with different devices. Leakage: share of a client's image-level test images
whose lesion also has images in training, in the official FLamby split and as the mean over five
image-level re-splits; new test: mean number of new-lesion test images in the re-splits.}
\label{tab:dataset}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
 & & & & & \multicolumn{2}{c}{Leakage (\%)} & \\
\cmidrule(lr){6-7}
Client & Source & Images & Lesions & Img./lesion & Official & Re-splits & New test \\
\midrule
""" + "\n".join(rows) + "\n\\midrule\n" + tot + r"""
\bottomrule
\multicolumn{8}{@{}p{0.95\linewidth}@{}}{\footnotesize $^a$Nine lesions have images in clients 1 and 2, so the
per-client lesion counts sum to 11,856. No patient identifiers are available, so patient overlap cannot be measured.}
\end{tabular}
\end{table}
"""
    write("Table1_dataset.tex", body)


# ---------------------------------------------------------------- Table V: randomized sibling exposure (E8)
def table5():
    e8 = load("E8_sibling_exposure.json")["families"]
    fu = load("Presubmission_checks.json")["e8_seed_effects"]
    nm = [("A (fine-tuned)", [("fedavg_r9", "FedAvg"), ("fedper_r9", "FedPer"), ("pooled_e20", "Pooled"), ("local_e20", "Local-only")]),
          ("A-frozen", [("effb0frozen_fedavg_r9", "FedAvg"), ("effb0frozen_pooled_e20", "Pooled"), ("effb0frozen_local_e20", "Local-only")]),
          ("B (PanDerm)", [("pandermfrozen_fedavg_r9", "FedAvg"), ("pandermfrozen_fedper_r9", "FedPer-style head"),
                           ("pandermfrozen_pooled_e20", "Pooled"), ("pandermfrozen_local_e20", "Local-only")])]
    assert sum(len(v) for _, v in nm) == len(e8)
    rows = []
    for enc, ms in nm:
        for k, (run, meth) in enumerate(ms):
            f = e8[run]
            seeds = ", ".join(f"{100 * x:+.1f}" for x in fu[run]).replace("-", "$-$")
            rows.append(f"{enc if k == 0 else ''} & {meth} & {pts(f['effect']['ba'], f['ci']['ba'])} & {seeds} \\\\")
        rows.append("\\midrule")
    body = r"""\begin{table}[!t]
\centering
\caption{Randomized sibling exposure (E8), all 11 trained models: balanced accuracy of the fixed target images with
their siblings in training minus without (points, seeds 0--2). The 95\% lesion-bootstrap intervals condition on the
fitted models and allocations.}
\label{tab:exposure}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llcc@{}}
\toprule
Encoder & Method & Effect [95\% CI] & Seeds 0, 1, 2 \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("Table5_exposure.tex", body)


def pad_transfer(pad, key):
    """Transferred LAC coverage at alpha 0.1 on PAD-UFES-20 with its patient-bootstrap interval."""
    t = pad.get(key, {}).get("lac_a0.1", {}).get("transfer")
    return None if t is None else (t["coverage"], t["coverage_ci95"])


# ---------------------------------------------------------------- Table II: scorecard of pre-specified tests
def table2():
    e0 = [json.load(open(f))["bacc_pooled"] for f in sorted(glob.glob(os.path.join("runs", "split_official", "fedavg_r9_s*", "metrics.json")))]
    g1 = float(np.mean(e0))
    gA = load("E1_gate2.json")["fedavg_r9 (PRIMARY)"]
    hA, hB = load("E7_analysis.json"), load("E7_analysis_panderm.json")

    def verdict(ok):
        return r"\textbf{met}" if ok else "not met"

    def h3(d):
        ci = d["ci95"]["h3b.difference"]
        return pts(d["point"]["h3b"]["difference"], ci), ci[0] > 0

    hAv, hAok = h3(hA)
    hBv, hBok = h3(hB)
    rows = [
        ("Pipeline reproduction (Gate 1)", "FedAvg BA on the official split within 0.05 of 0.657", "A", f"{g1:.3f}",
         verdict(abs(g1 - 0.657) <= 0.05)),
        ("Leakage inflation, primary (Gate 2)", "FedAvg inflation $\\ge 2$, CI $>0$", "A", pts(gA["inflation"], gA["ci95"]),
         verdict(gA["inflation"] >= 0.02 and gA["ci95"][0] > 0)),
        ("Personalization and inflation (H3b)", "Local and personalized minus FedAvg $>0$", "A", hAv, verdict(hAok)),
        ("", "", "B", hBv, verdict(hBok)),
    ]
    pad = load("E6_padufes.json") if os.path.exists(os.path.join(R, "E6_padufes.json")) else None
    if pad is not None:
        for mdl, key in (("A", "A"), ("B", "B")):
            t = pad_transfer(pad, key)
            if t is not None:
                cov, ci = t
                rows.append(("Smartphone transfer (PAD)" if mdl == "A" else "", "Transferred coverage below 0.90, CI excl.\\ 0.90" if mdl == "A" else "",
                             mdl, f"{cov:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]", "failure confirmed" if ci[1] < 0.90 else "no failure"))
    e8 = load("E8_sibling_exposure.json") if os.path.exists(os.path.join(R, "E8_sibling_exposure.json")) else None
    if e8 is not None and "primary" in e8:
        p8 = e8["primary"]
        rows.append(("Sibling exposure (E8)", "FedAvg effect $\\ge 2$, CI $>0$", "A", pts(p8["effect"], p8["ci"]), verdict(p8["met"])))
    if os.path.exists(os.path.join(R, "Seed_decomposition.json")):
        sd = load("Seed_decomposition.json")["A"]["robustness_rule"]
        rows.append(("Seed robustness (E11)", "FedAvg inflation $\\ge 2$ in all nine seed pairs", "A",
                     f"min {100 * sd['min_inflation']:+.1f}".replace("-", "$-$"), verdict(sd["all_ge_2pts"])))
    if os.path.exists(os.path.join(R, "External_E10.json")):
        ex = load("External_E10.json")["models"]
        for mdl in ("A", "B"):
            h = ex[mdl]["H10"]
            rows.append(("External test of EB-ShrinkFCP (H10)" if mdl == "A" else "", "q10 gain $>0$ in each dataset, mean $\\ge 2$, guards"
                         if mdl == "A" else "", mdl, f"mean {pts(h['mean_gain'])}", verdict(h["confirmed"])))
        for mdl in ("A", "B"):
            h = ex[mdl]["H12"]["pooled"]
            fails = sum(v["fails"] for v in h.values())
            covs = ", ".join(f"{h[s]['mean_cov']:.3f}" for s in ("derm7pt", "hiba", "milk10k"))
            rows.append(("Label-free external transfer (H12)" if mdl == "A" else "", "Source-pooled threshold fails if coverage $<0.85$"
                         if mdl == "A" else "", mdl, covs, f"failure in {fails}/3"))
    lines = [f"{a} & {b} & {m} & {v} & {r} \\\\" for a, b, m, v, r in rows]
    body = r"""\begin{table*}[!t]
\centering
\caption{Pre-specified tests with a valid analysis. Effects are in balanced-accuracy points (coverage points for
H10), with 95\% lesion-bootstrap intervals (patients for PAD-UFES-20). H12 lists coverage at Derm7pt, HIBA and MILK10k.
The two conformal tests whose bootstrap was invalid (RQ4, not met; 5b, met for model~A only) are reported in Online Resource~1. For the smartphone and label-free rows,
the rule defines failure, so ``failure confirmed'' is an unfavourable result.}
\label{tab:scorecard}
\begin{tabular}{@{}llccl@{}}
\toprule
Test & Hypothesis or criterion & Model & Estimate or summary & Result \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("Table2_scorecard.tex", body)


# ---------------------------------------------------------------- Table III: balanced accuracy by method
def table3():
    A, B = load("E7_analysis.json"), load("E7_analysis_panderm.json")
    sd = load("Presubmission_checks.json")["seed_sd"]
    cols = [(m, kind, met) for m in ("A", "B") for met in ("pooled", "clients") for kind in ("image", "lesion")]
    best = [max(sd[m][k][kind][f"{met}_mean"] for k in sd[m]) for m, kind, met in cols]
    lines = []
    for r in ORDER:
        top, low = [], []
        for (m, kind, met), b in zip(cols, best):
            if r not in sd[m]:
                top.append("--")
                low.append("")
                continue
            v = sd[m][r][kind]
            x = f"{v[met + '_mean']:.3f}"
            top.append(r"\textbf{" + x + "}" if abs(v[met + "_mean"] - b) < 1e-12 else x)
            low.append(f"({v[met + '_sd']:.3f})")
        lines.append(f"{NAMES[r]} & " + " & ".join(top) + r" \\[-1pt]")
        lines.append(" & " + " & ".join(low) + r" \\")
        if r == "fedper_r9":
            lines.append(r"\midrule")
    for d, m in ((A, "A"), (B, "B")):                    # same means as the E7 analysis
        for met, em in (("pooled", "pooled"), ("clients", "mean_of_centers")):
            for kind in ("image", "lesion"):
                for k, v in zip(d["methods"], d["point"][em]["mean_ba"][kind]):
                    assert abs(v - sd[m][k][kind][met + "_mean"]) < 1e-9, (m, k)
    tau = [f"{d['point'][x]['tau_between']:.2f}" for d in (A, B) for x in ("pooled", "mean_of_centers")]
    body = r"""\begin{table*}[!t]
\centering
\caption{Balanced accuracy on image-level (Img) and lesion-grouped (Les) test sets (E2/E7): mean over five seeds, with
the standard deviation over seeds in parentheses. Best mean per column in bold; seeds differ in split and training.
Model~B has no FedBN, and its FedPer entry is the FedPer-style two-layer head.}
\label{tab:ba}
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{Model A (EfficientNet-B0, fine-tuned)} & \multicolumn{4}{c}{Model B (PanDerm-Base, frozen)} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
 & \multicolumn{2}{c}{Pooled} & \multicolumn{2}{c}{Mean of clients} & \multicolumn{2}{c}{Pooled} & \multicolumn{2}{c}{Mean of clients} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}
Method & Img & Les & Img & Les & Img & Les & Img & Les \\
\midrule
""" + "\n".join(lines) + r"""
\midrule
Kendall $\tau_b$ & """ + " & ".join(r"\multicolumn{2}{c}{" + t + "}" for t in tau) + r""" \\
\bottomrule
\end{tabular}
\end{table*}
"""
    write("Table3_balanced_accuracy.tex", body)


# ---------------------------------------------------------------- Table IV: conformal methods on held-out-center models
def table4():
    meth = [("global", "Global$^m$"), ("fcp", "FCP$^m$"), ("clientwise", "Client-wise"), ("eb", "EB-ShrinkFCP")]
    d = load("Presubmission_checks.json")["loco_rules"]
    cells = {k: [d[m][k][f] for m in ("A", "B") for f in ("worst_client_q10", "min_client_mean_coverage", "set_size")] for k, _ in meth}
    lines = []
    for k, lab in meth:
        lines.append(f"{lab} & " + " & ".join(f"{v:.2f}" if j % 3 == 2 else f"{v:.3f}" for j, v in enumerate(cells[k])) + r" \\")
    body = r"""\begin{table}[!t]
\centering
\caption{Conformal thresholds on the 18 LOCO models per encoder (LAC, $\alpha=0.1$; 1,000 calibration draws per model for
every rule). q10: 10th percentile of coverage over draws in the worst client, averaged over models; min cov.: lowest
client mean coverage; $|C|$: mean set size. $^m$Targets the mixture of clients, not each client.}
\label{tab:conformal}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{Model A} & \multicolumn{3}{c}{Model B} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Rule & q10 & min cov. & $|C|$ & q10 & min cov. & $|C|$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("Table4_conformal.tex", body)


def preview():
    body = r"""\documentclass[10pt,twocolumn]{article}
% IEEE-like page for checking widths: 7.16 in text, 0.17 in column gap (the paper itself uses IEEEtran)
\usepackage[paperwidth=8.5in,paperheight=11in,textwidth=7.16in,textheight=9.5in,columnsep=0.17in]{geometry}
\usepackage{mathptmx}
\usepackage{booktabs,multirow}
\begin{document}
\input{Table1_dataset.tex}
\input{Table2_scorecard.tex}
\input{Table3_balanced_accuracy.tex}
\input{Table4_conformal.tex}
\mbox{}
\end{document}
"""
    write("tables_preview.tex", body)


# ---------------------------------------------------------------- Table VI: new dermoscopy sites (E10)
def table6():
    ex = load("External_E10.json")["models"]
    hb = load("Presubmission_checks.json")["hiba"]
    names = {"derm7pt": "Derm7pt", "hiba": "HIBA", "milk10k": "MILK10k"}
    lf = lambda v: f"\\textbf{{{v:.3f}}}" if v < 0.85 else f"{v:.3f}"
    free, lab50 = [], []
    for mdl in ("A", "B"):
        for k, s in enumerate(("derm7pt", "hiba", "milk10k")):
            r = ex[mdl]["results"][s]["lac_0.1"]
            n0, n50 = r["0"], r["50"]
            h = ex[mdl]["H10"]["per_site"][s]
            head = [mdl if k == 0 else "", f"{names[s]} ({ex[mdl]['sites'][s]['lesions']:,})"]
            free.append(" & ".join(head + [f"{lf(n0[m]['mean_cov'])} ({n0[m]['mean_size']:.1f})" for m in ("pooled", "eb_prior_mean", "mlls_lsw")]) + " \\\\")
            lab50.append(" & ".join(head + [f"{n50['global']['q10']:.3f}", f"{n50['local']['q10']:.3f}", f"{n50['eb']['q10']:.3f}",
                                            pts(h["gain_q10"]), f"{h['size_ratio']:.2f}", f"{n50['eb']['mean_cov']:.3f}"]) + " \\\\")
            if s == "hiba":
                g, q = hb[mdl]["patient_grouped"]["50"], hb[mdl]["H10_hiba"]
                lab50.append(" & ".join(["", "\\quad by patient$^a$", f"{g['global']['q10']:.3f}", f"{g['local']['q10']:.3f}",
                                         f"{g['eb']['q10']:.3f}", pts(q["gain_q10"]), f"{q['size_ratio']:.2f}", f"{g['eb']['mean_cov']:.3f}"]) + " \\\\")
        if mdl == "A":
            free.append("\\midrule")
            lab50.append("\\midrule")
    write("Table8_labelfree.tex", r"""\begin{table}[!htb]
\centering
\caption{Label-free thresholds on three external dermoscopy datasets (E10; LAC, $\alpha=0.1$, mean of five seeds): mean
coverage, with the mean set size (of eight classes) in parentheses. Bold: coverage below the failure limit of 0.85
(H12).}
\label{tab:labelfree}
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}llccc@{}}
\toprule
Model & Dataset (lesions) & Source-pooled & EB prior mean & Label-shift weighted \\
\midrule
""" + "\n".join(free) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    write("Table7_external.tex", r"""\begin{table}[!htb]
\centering
\caption{External test with 50 labelled lesions (E10; LAC, $\alpha=0.1$, mean of five seeds, 500 calibration draws):
q10 of coverage by rule, gain of EB-ShrinkFCP over the better of global and local (points), its set-size ratio to that
rule, and its mean coverage. $^a$Post hoc: calibration and evaluation separated by patient. For model~B, the better
reference rule then changes from local to global, which has smaller sets; this raises the size ratio from 0.98 to 1.30.}
\label{tab:external}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}llcccccc@{}}
\toprule
 & & \multicolumn{3}{c}{q10} & \multicolumn{3}{c}{EB-ShrinkFCP} \\
\cmidrule(lr){3-5}\cmidrule(l){6-8}
Model & Dataset (lesions) & Global & Local & EB & Gain & Size ratio & Mean cov. \\
\midrule
""" + "\n".join(lab50) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    preview()
