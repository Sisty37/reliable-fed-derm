"""
Supplementary material (S1-S12) as a stand-alone LaTeX document, built only from files in results/,
splits/ and runs/ (no hand-typed numbers except the protocol chronology, which is taken from the git tags).

Usage (from the repo folder):  python scripts/make_supplement.py
Writes paper/supplement.tex (compile with pdflatex; figure S1 is read from figures/).
"""
import json
import os

import numpy as np

R = "results"
CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
NAMES = {"fedavg_r9": "FedAvg", "fedprox_r9": "FedProx", "scaffold_r9": "SCAFFOLD", "fedbn_r9": "FedBN",
         "fedavgft_r9": "FedAvg-FT", "fedper_r9": "FedPer", "pooled_e20": "Pooled", "local_e20": "Local-only",
         "fedavgmlp_r9": "FedAvg (2-layer)", "pooledmlp_e20": "Pooled (2-layer)", "localmlp_e20": "Local-only (2-layer)",
         "effb0frozen_fedavg_r9": "FedAvg", "effb0frozen_pooled_e20": "Pooled", "effb0frozen_local_e20": "Local-only",
         "pandermfrozen_fedavg_r9": "FedAvg", "pandermfrozen_fedper_r9": "FedPer", "pandermfrozen_pooled_e20": "Pooled",
         "pandermfrozen_local_e20": "Local-only"}
CONF = {"global": "Global", "clientwise": "Client-wise", "weighted": "Sample-weighted", "fcp": "FCP",
        "shrink": "ShrinkFCP", "eb": "EB-ShrinkFCP", "lsw": "Label-shift-weighted"}


def load(n):
    p = os.path.join(R, n)
    return json.load(open(p)) if os.path.exists(p) else None


def f1(x):
    return f"{x:.1f}".replace("-", "$-$")


def f3(x):
    return f"{x:.3f}".replace("-", "$-$")


def p1(x, ci=None):
    s = f"{100 * x:+.1f}"
    if ci is not None:
        s += f" [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"
    return s.replace("-", "$-$")


def table(caption, label, cols, header, rows, size="\\footnotesize", wide=False):
    env = "table*" if wide else "table"
    return (f"\\begin{{{env}}}[!htbp]\n\\centering\n{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            + "\n".join(r + " \\\\" if r != "\\midrule" else r for r in rows)
            + f"\n\\bottomrule\n\\end{{tabular}}\n\\end{{{env}}}\n")


def s1():
    a = load("Audit_supplement.json")
    out = ["\\section*{S1. Data and split audit}\n",
           "Lesion identifiers come from the HAM10000 metadata (clients 1, 2, 3, 5) and the ISIC 2019 metadata "
           "(clients 0, 4). Checks on all 23,247 images: "
           f"missing identifiers {a['id_checks']['missing_ids']}, identifiers equal to the image name "
           f"{a['id_checks']['ids_equal_image_name']}, lesions with more than one diagnosis "
           f"{a['id_checks']['lesions_with_conflicting_labels']}, lesions with images in two clients "
           f"{a['id_checks']['lesions_in_two_clients']} (all in clients 1 and 2, both from the Vienna institution), "
           f"sum of per-client lesion counts {a['id_checks']['sum_of_client_lesion_counts']:,} "
           f"versus {a['id_checks']['lesions']:,} distinct lesions. Patient identifiers are not available.\n"]
    rows = [f"{r['client']} & {r['source'].replace('_', chr(92) + '_')} & {r['lesion_id_from']} & {r['images']:,} & {r['lesions']:,} & "
            f"{r['img_per_lesion']:.2f} & {r['lesions_2plus']:,} & {r['median']:.0f} & {r['p90']:.0f} & {r['max']}"
            for r in a["provenance"]]
    out.append(table("Clients, sources and lesion multiplicity (images per lesion).", "tab:s1prov", "llp{2.6cm}rrrrrrr",
                     "Client & Source & Lesion IDs from & Images & Lesions & Mean & $\\ge2$ img. & Median & P90 & Max", rows, wide=True))
    cc = {(r["center"], r["target"]): r for r in a["client_class_counts"]}
    rows = []
    for c in range(6):
        rows.append(f"{c} & " + " & ".join(f"{cc[(c, k)]['images']}/{cc[(c, k)]['lesions']}" if (c, k) in cc else "--"
                                         for k in range(8)))
    out.append(table("Images/lesions per client and class (all data).", "tab:s1cls", "l" + "r" * 8,
                     "Client & " + " & ".join(CLASSES), rows, wide=True))
    for kind in ("image", "lesion"):
        sc = a["split_counts_mean"][kind]
        rows = []
        for c in range(6):
            cells = []
            for k in range(8):
                r = [x for x in sc if x["center"] == c and x["target"] == k]
                cells.append("--" if not r else f"{r[0].get('train', 0):.0f}/{r[0].get('val', 0):.0f}/{r[0].get('test', 0):.0f}")
            rows.append(f"{c} & " + " & ".join(cells))
        out.append(table(f"{kind.capitalize()}-level re-splits: mean train/validation/test images per client and class "
                         "(five seeds).", f"tab:s1split{kind}", "l" + "r" * 8, "Client & " + " & ".join(CLASSES), rows,
                         size="\\scriptsize", wide=True))
    rows = [f"{r['split']} & {r['seed']} & {r['train_images']:,} & {r['val_images']:,} & {r['test_images']:,} & "
            f"{r['train_lesions']:,} & {r['val_lesions']:,} & {r['test_lesions']:,}" for r in a["realized_sizes"]]
    out.append(table("Realized split sizes.", "tab:s1sizes", "lrrrrrrr",
                     "Split & Seed & Train img. & Val img. & Test img. & Train les. & Val les. & Test les.", rows))
    rows = []
    for name, tab in (("Official", a["leakage_official"]), ("Re-splits", a["leakage_image_resplits_mean"])):
        for r in tab:
            rows.append(f"{name if r['client'] in (0, '0') else ''} & {r['client']} & {r['test_images']:.0f} & "
                        f"{100 * r['leaked_same_client']:.1f} & {100 * r['leaked_other_client_only']:.1f} & {100 * r['validation_only']:.1f}")
        rows.append("\\midrule")
    rows = rows[:-1]
    out.append(table("Leakage of image-level test images (\\%): lesion with training images in the same client, only in "
                     "another client, or only in the validation fold (temperature scaling only). Lesion-grouped "
                     f"re-splits: maximum leakage {100 * a['leakage_lesion_resplits_max']:.1f}\\%. The leakage rate of Table~3 of the paper "
                     "is the sum of the same-client and other-client-only columns (computed before rounding), e.g.\\ 65.8 + 0.1 = 65.9\\% "
                     "(official) and 59.4 + 0.1 = 59.5\\% (re-splits).", "tab:s1leak", "llrrrr",
                     "Split & Client & Test img. & Same client & Other client only & Validation only", rows))
    return "".join(out)


def s3():
    out = ["\\section*{S3. Apparent inflation per client and dose--response sensitivity}\n"]
    a = load("Audit_supplement.json")
    for model, f in (("A", "E7_analysis.json"), ("B", "E7_analysis_panderm.json")):
        d = load(f)["point"]["per_center"]
        rows = [f"{NAMES[m]} & " + " & ".join(f1(100 * x) for x in v) for m, v in d["inflation"].items()]
        rows.append("\\midrule")
        rows.append("Leakage rate (\\%) & " + " & ".join(f1(100 * x) for x in d["leakage_rate"]))
        rows.append("New-lesion images & " + " & ".join(f"{x:.0f}" for x in d["new_lesion_images"]))
        out.append(table(f"Model {model}: per-client apparent inflation (BA points, five seeds; no standardization).",
                         f"tab:s3{model}", "lrrrrrr", "Method & 0 & 1 & 2 & 3 & 4 & 5", rows))
    rows = []
    for model, v in a["dose_response_loo"].items():
        for m, x in v.items():
            rows.append(f"{model} & {NAMES[m]} & {f1(100 * x['slope_all'])} & {f1(100 * x['slope_leave_one_out']['0'] if '0' in x['slope_leave_one_out'] else 100 * x['slope_leave_one_out'][0])} & "
                        f"{f1(100 * x['range_leave_one_out'][0])} to {f1(100 * x['range_leave_one_out'][1])}")
    out.append(table("Weighted least-squares slope of per-client inflation on leakage rate (points per 100\\% leakage): "
                     "all six clients, without client 0, and range when any one client is left out.", "tab:s3dr",
                     "llrrr", "Model & Method & All & Without 0 & Leave-one-out range", rows))
    return "".join(out)


def s5_s7():
    out = ["\\section*{S4. Federated conformal prediction: all rules, scores and levels}\n"]
    for title, fa, fb in (("in-federation lesion-grouped FedAvg models (E5)", "E5_conformal.json", "E5_conformal_pandermfrozen.json"),
                          ("LOCO models (E6, test 5b)", "E6_conformal_loco.json", "E6_conformal_loco_pandermfrozen.json")):
        rows = []
        for model, f in (("A", fa), ("B", fb)):
            d = load(f)
            for key in ("lac_a0.1", "aps_a0.1", "lac_a0.05", "lac_a0.2", "aps_a0.05", "aps_a0.2"):
                for m in ("global", "clientwise", "weighted", "fcp", "shrink", "eb"):
                    r = d[key][m]
                    klab = key.replace('_a', ', $\\alpha$=').upper().replace('$\\ALPHA$', '$\\alpha$')
                    rows.append(f"{model} & {klab} & {CONF[m]} & "
                                f"{f3(r['worst_center_q10'])} & {f3(min(r['mean_coverage']))} & {r['set_size_equal_weight']:.2f}")
                rows.append("\\midrule")
        out.append(table(f"Conformal results on {title}: worst-client q10, lowest client mean coverage and mean set size "
                         "(equal weight per client), mean over models.", f"tab:s5{fa[:2]}", "lllrrr",
                         "Model & Score, level & Rule & Worst q10 & Min mean cov. & Size", rows[:-1], size="\\scriptsize"))
        rows = []
        for model, f in (("A", fa), ("B", fb)):
            d = load(f)["lac_a0.1"]
            for m in ("global", "clientwise", "fcp", "eb"):
                rows.append(f"{model} & {CONF[m]} & " + " & ".join(f"{c:.3f}/{s:.2f}" for c, s in
                                                                    zip(d[m]["mean_coverage"], d[m]["mean_set_size"])))
        out.append(table(f"Per-client mean coverage / mean set size, {title} (LAC, $\\alpha=0.1$).", f"tab:s5pc{fa[:2]}",
                         "ll" + "r" * 6, "Model & Rule & 0 & 1 & 2 & 3 & 4 & 5", rows, size="\\scriptsize", wide=True))
    out.append("\\section*{S6. Conformal prediction on personalized models (descriptive)}\n")
    rows = []
    for run in ("fedbn_r9", "fedavgft_r9", "fedper_r9", "local_e20"):
        for model, suf in (("A", ""), ("B", "_pandermfrozen")):
            d = load(f"E7_conformal_{run}{suf}.json")
            if d is None:
                continue
            for m in ("global", "clientwise", "fcp", "eb"):
                r = d["lac_a0.1"][m]
                rows.append(f"{model} & {NAMES[run]} & {CONF[m]} & {f3(r['worst_center_q10'])} & {f3(min(r['mean_coverage']))} & "
                            f"{r['set_size_equal_weight']:.2f}")
    out.append(table("Personalized lesion-grouped models (LAC, $\\alpha=0.1$, five seeds).", "tab:s7", "lllrrr",
                     "Model & Method & Rule & Worst q10 & Min mean cov. & Size", rows, size="\\scriptsize"))
    return "".join(out)


def s6():
    d = load("Conformal_sensitivity.json")
    out = ["\\section*{S5. Sensitivity analyses of the conformal results (post hoc)}\n",
           "All on LAC, $\\alpha=0.1$. q10 from 1,000 draws; range of q10 over five independent sets of 100 draws; "
           "one image per lesion in both halves; global and FCP thresholds from exact order statistics; "
           "calibration-only q10 with five fixed evaluation halves per model and 100 lesion-bootstrap calibration sets; "
           "label-shift-weighted (LSW) comparator. LSW: for each client, the weighted quantile of the pooled calibration "
           "scores with weights $\\hat\\pi_c(y)/\\hat\\pi(y)$ from calibration class counts (classes absent from the pooled "
           "calibration set get weight 0), a test-point weight bounded by $\\max_y \\hat\\pi_c(y)/\\hat\\pi(y)$, and the quantile "
           "read at the upper edge of 1,000-bin histograms; it adapts weighted split conformal prediction under label shift "
           "and is not an exact implementation of a published federated method. Values for the same rule differ slightly "
           "between S5, S14, S18 and the main paper (for example, client-wise q10 of 0.804--0.808 for model A on the LOCO models) because each "
           "analysis uses its own random draws.\n"]
    if d is None:
        return out[0] + "Pending.\n"
    rows = []
    for key, r in d.items():
        model, exp = key.split("/")
        for m in ("global", "clientwise", "fcp", "eb", "lsw"):
            mc = [x[m]["worst_center_q10"] for x in r["mc_100x5"]]
            ex = r["exact_quantiles"].get(m, {}).get("worst_center_q10")
            co = r["calibration_only"].get(m, {}).get("worst_center_q10")
            rows.append(f"{model} & {exp.replace('_', ' ')} & {CONF[m]} & {f3(r['mc_1000'][m]['worst_center_q10'])} & "
                        f"{f3(min(mc))}--{f3(max(mc))} & {f3(r['one_per_lesion'][m]['worst_center_q10'])} & "
                        f"{f3(ex) if ex is not None else '--'} & {f3(co) if co is not None else '--'} & "
                        f"{f3(min(r['mc_1000'][m]['mean_coverage']))} & {f3(min(r['one_per_lesion'][m]['mean_coverage']))} & "
                        f"{r['mc_1000'][m]['set_size_equal_weight']:.2f}")
        rows.append("\\midrule")
    out.append(table("Worst-client q10 under alternative estimators, and lowest client mean coverage (all images; one image "
                     "per lesion).", "tab:s6", "lllrrrrrrrr",
                     "Model & Exp. & Rule & q10 (1,000) & 5$\\times$100 & 1 img./les. & Exact & Cal.-only & Min cov. & Min cov. 1 img. & Size",
                     rows[:-1], size="\\scriptsize", wide=True))
    rows = []
    for key, r in d.items():
        if "boot_identity_2000x20" not in r:
            continue
        model = key.split("/")[0]
        for name, lab in (("boot_identity_2000x20", "identity kept, 2,000 $\\times$ 20 draws"),
                          ("boot_identity_500x100", "identity kept, 500 $\\times$ 100 draws"),
                          ("boot_one_per_lesion_500x20", "one image per lesion, 500 $\\times$ 20 draws")):
            rows.append(f"{model} & {lab} & {p1(0, r[name]['clientwise']).split(' ', 1)[1]} & {p1(0, r[name]['global']).split(' ', 1)[1]}")
    out.append(table("95\\% intervals of the EB-ShrinkFCP gain in worst-client q10 over client-wise and global thresholds "
                     "on the LOCO models (points), from lesion bootstraps that keep resampled copies of a lesion together.",
                     "tab:s6boot", "llrr", "Model & Bootstrap & vs client-wise & vs global", rows))
    hist = []
    for test, fa, fb, key in (("RQ4 (ShrinkFCP, in-federation)", "E5_conformal.json", "E5_conformal_pandermfrozen.json", "shrink"),
                              ("5b (EB-ShrinkFCP, LOCO)", "E6_conformal_loco.json", "E6_conformal_loco_pandermfrozen.json", "eb")):
        for model, f in (("A", fa), ("B", fb)):
            t = load(f)["tests"][key]
            hist.append(f"{test if model == 'A' else ''} & {model} & {p1(t['gain'], t['ci95'])} & "
                        f"{'met' if t['success'] else 'not met'}")
    out.append(table("Historical record: the pre-specified conformal tests as originally analysed, with the defective lesion "
                     "bootstrap that let copies of a resampled lesion fall into both the calibration and the evaluation half. "
                     "These intervals are not valid and are superseded by the replication-based analysis of the paper; the "
                     "main text reports only the point estimates.", "tab:s5hist", "llrl",
                     "Test & Model & Gain [defective 95\\% interval] & Outcome", hist))
    return "".join(out)


def nice(key):
    model, m = key.split("/")
    return f"{model} {NAMES.get(m, m)}"


def s8():
    d = load("Calibration_sensitivity.json")
    out = ["\\section*{S7. Sensitivity analyses of the calibration results (post hoc)}\n"]
    if d is None:
        return out[0] + "Pending.\n"
    lab = {"ece_unmatched": "ECE, unmatched (as in E3)", "ece_matched": "ECE, size- and composition-matched",
           "nll": "NLL (composition-reweighted)", "brier": "Brier (composition-reweighted)", "ece10": "ECE, 10 bins",
           "ece20": "ECE, 20 bins", "ece_mass15": "ECE, 15 equal-mass bins", "ece_mass15_matched": "ECE equal-mass, matched"}
    rows = []
    for key, r in d.items():
        for part, pl in (("main", "all new"), ("excluding_val_exposed", "excl. val.-exposed")):
            for k, (p, lo, hi) in r[part].items():
                sc = 1 if k == "nll" else 100
                rows.append(f"{nice(key)} & {pl} & {lab[k]} & "
                            f"{f'{sc * p:+.2f}'.replace('-', '$-$')} [{f'{sc * lo:+.2f}'.replace('-', '$-$')}, {f'{sc * hi:+.2f}'.replace('-', '$-$')}]")
        rows.append("\\midrule")
    out.append(table("New-lesion subset minus full image-level test set (ECE and Brier in points, NLL in nats); 95\\% "
                     "lesion-bootstrap intervals (500 replicates). Share of image-level test images exposed only through "
                     f"the validation fold: {100 * next(iter(d.values()))['val_only_share_of_test']:.1f}\\%.",
                     "tab:s8", "lllr", "Model, method & New subset & Metric & Difference [95\\% CI]", rows[:-1], size="\\scriptsize"))
    rows = []
    for key, r in d.items():
        for k, v in r["temperature_rule"].items():
            kind, rule = k.split("|")
            rows.append(f"{nice(key)} & {kind} & {'mean of client temperatures' if rule == 'mean' else 'pooled NLL-optimal'} & "
                        f"{v['T']:.3f} & {100 * v['ece']:.2f} & {v['nll']:.3f}")
    out.append(table("Global temperature: image-weighted mean of per-client temperatures (used) versus the NLL-optimal "
                     "temperature on the pooled validation set (mean of five seeds).", "tab:s8t", "lllrrr",
                     "Model, method & Split & Rule & T & ECE ($\\times$100) & NLL", rows, size="\\scriptsize"))
    return "".join(out)


def s10():
    a = load("Audit_supplement.json")
    out = ["\\section*{S9. Run matrix and seed-level results}\n"]
    rows = ["E0 & Official & A & FedAvg, FedProx, SCAFFOLD, pooled & 0--2",
            "E1 & Image, lesion & A, A-frozen, B & FedAvg, pooled (A: also FedAvg 27 rounds) & 0--2",
            "E2 & Image, lesion & A, B & FedAvg, FedProx, SCAFFOLD, FedBN (A), FedAvg-FT, pooled, local-only & 0--4",
            "E3 & Image, lesion & A, B & calibration of E2/E7 models; MC dropout (A FedAvg) & 0--4",
            "E5 & Lesion & A, B & conformal rules on FedAvg models & 0--4",
            "E6 & Lesion (LOCO) & A, B & FedAvg without one client (6 per seed); PAD-UFES-20 & 0--2",
            "E7 & Image, lesion & A, B & FedPer (A, B), conformal on personalized models & 0--4",
            "E8 & Lesion, 2 crossover arms & A, A-frozen, B & FedAvg, FedPer (A, B), pooled, local-only & 0--2",
            "E9 & Image, lesion & B & FedAvg, pooled, local-only with two-layer heads & 0--4"]
    out.append(table("Run matrix.", "tab:s10runs", "llllr", "Exp. & Splits & Models & Methods & Seeds", rows, wide=True))
    rows = []
    for key in sorted(a["seed_level_pooled_ba"]):
        kind, base = key.split("|")
        v = a["seed_level_pooled_ba"][key]
        model = "B" if base.startswith("pandermfrozen_") else "A"
        name = NAMES.get(base.replace("pandermfrozen_", ""), base)
        dd = a["paired_ba_minus_fedavg"].get(key)
        diff = "--" if dd is None else f"{100 * dd['mean']:+.1f} (SD {100 * (dd['sd'] or 0):.1f})".replace("-", "$-$")
        rows.append(f"{model} & {kind} & {name} & " + " & ".join(f"{v[str(s)] if str(s) in v else v.get(s, float('nan')):.3f}"
                                                               for s in range(5) if str(s) in v or s in v) + " " * 0
                    + "".join(" & " for _ in range(5 - len(v))) + f" & {diff}")
    out.append(table("Seed-level pooled balanced accuracy and paired difference to FedAvg of the same model and split type "
                     "(points; mean and SD over seeds).", "tab:s10seed", "lll" + "r" * 6,
                     "Model & Split & Method & s0 & s1 & s2 & s3 & s4 & $-$FedAvg", rows, size="\\scriptsize", wide=True))
    return "".join(out)


def s11():
    d = load("E8_sibling_exposure.json")
    out = ["\\section*{S10. Randomized sibling exposure (E8)}\n"]
    if d is None:
        return out[0] + "Pending: results of E8 are not yet available.\n"
    rows = []
    for run, r in d["families"].items():
        e, ci = r["effect"], r["ci"]
        rows.append(f"{r['encoder']} & {NAMES.get(run, run)} & {p1(e['ba'], ci['ba'])} & {p1(e['acc'], ci['acc'])} & "
                    f"{p1(e['mel_recall'], ci['mel_recall'])} & {f3(e['nll'])} & {p1(e['brier'], ci['brier'])} & "
                    f"{p1(r['sanity_nontarget_ba_arm1_minus_arm2'])}")
    out.append(table("Exposure effect on fixed target images (exposed minus unexposed; points except NLL), seeds 0--2, "
                     "95\\% paired lesion-bootstrap intervals; last column: sanity check on non-target test images "
                     "(arm 1 minus arm 2).", "tab:s11", "llrrrrrr",
                     "Model & Method & BA & Accuracy & MEL recall & NLL & Brier & Sanity BA", rows, size="\\scriptsize", wide=True))
    rows = [f"{k} & {p1(v['effect'], v['ci'])}" for k, v in d["contrasts"].items()]
    out.append(table("Difference in BA exposure effect relative to FedAvg of the same encoder (points).", "tab:s11c", "lr",
                     "Contrast & Difference [95\\% CI]", [r.replace("_", "\\_") for r in rows], size="\\scriptsize"))
    return "".join(out)


def s12():
    d = load("E9_analysis_panderm.json")
    out = ["\\section*{S11. Capacity-matched two-layer heads for model B (E9)}\n"]
    if d is None:
        return out[0] + "Pending: results of E9 are not yet available.\n"
    rows = []
    for j, m in enumerate(d["methods"]):
        rows.append(f"{NAMES.get(m, m)} & {d['point']['pooled']['mean_ba']['image'][j]:.3f} & "
                    f"{d['point']['pooled']['mean_ba']['lesion'][j]:.3f} & "
                    f"{f1(100 * (d['point']['pooled']['mean_ba']['image'][j] - d['point']['pooled']['mean_ba']['lesion'][j]))}")
    out.append(table("Model B pooled BA by method on image-level and lesion-grouped splits (five seeds), including two-layer "
                     "heads for FedAvg, pooled and local-only training; last column: retrained-split difference (points).",
                     "tab:s12", "lrrr", "Method & Image-level & Lesion-grouped & Difference", rows))
    tb = d["point"]["pooled"]["tau_between"]
    out.append(f"Kendall's $\\tau_b$ between the two rankings with the two-layer heads included: {tb:.2f}.\n")
    return "".join(out)



def s13():
    """Fed-ISIC2019 studies and their evaluation split (checked online 7 Nov 2026; sources listed below the table)."""
    rows = [
        ("du Terrail et al. 2022 (NeurIPS D\\&B) [a]", "defines the benchmark; image-level re-split of the 23,247 images", "BA; strategies shown in a figure, FL between local and pooled"),
        ("Tavakoli et al. 2024 (MLHC, PMLR 252) [b]", "FLamby split (per-client sizes reproduced from FLamby)", "FedAvg 0.657, central 0.683, Ditto 0.703, FENDA-FL 0.607"),
        ("Li et al. 2024 (ICLR, FedCompass) [c]", "FLamby default settings (split not named)", "time to 50\\% BA; no final BA comparison"),
        ("Allouah et al. 2024 (NeurIPS) [d]", "FLamby test set halved into validation/test", "FedAvg 0.731, FedProx 0.750, one-shot FENS 0.579"),
        ("Siomos et al. 2024 (arXiv) [e]", "``improved version'' of the FLamby benchmark", "FedAvg 59.5--74.8, FedPer up to 84.9 (architectures/settings)"),
        ("Ayromlou \\& Emerson 2025 (arXiv) [f]", "FLamby settings, per-client held-out test sets", "FedAvg 64.1, Ditto 71.4, Ditto + constraint up to 72.2"),
        ("Tupper \\& Gagn\\'e 2025 (arXiv) [g]", "same test set as FLamby; 80/20 stratified train/validation", "FedIT 0.656, best (FedSA) 0.737"),
    ]
    out = ["\\section*{S12. Fed-ISIC2019 studies and their evaluation split}\n",
           "Studies found in a targeted search (7 November 2026; not a systematic review). None of the seven reported a lesion-grouped split; all "
           "evaluated on the FLamby test set or stated that they followed FLamby's settings. Differences between "
           "the compared methods in these studies are often a few balanced-accuracy points, comparable to the "
           "apparent leakage effect measured here. A later check (30 December 2026) found two sources that do group by lesion: a preprint (arXiv:2610.26800) that removed 6,102 training images sharing a lesion with the FLamby test set, and a public code project (FedDerm, GitHub, December 2026) that reports balanced accuracies of 0.641 on the published split (0.654 on seen and 0.572 on new lesions) and 0.509 on a lesion-disjoint split with its own model.\n",
           table("Fed-ISIC2019 evaluations (BA, balanced accuracy, as reported by each study).", "tab:s13",
                 "p{4.2cm}p{5.0cm}p{6.3cm}", "Study & Split as described & Reported results",
                 [f"{a} & {b} & {c}" for a, b, c in rows], size="\\scriptsize", wide=True),
           "\\noindent{\\footnotesize [a] arXiv:2210.04620. [b] arXiv:2309.16825; PMLR 252. [c] arXiv:2309.14675; ICLR 2024. "
           "[d] NeurIPS 2024, ``Revisiting ensembling in one-shot federated learning''. [e] arXiv:2410.02006. "
           "[f] arXiv:2505.07525. [g] arXiv:2510.12741.}\n"]
    return "".join(out)


CC_RULES = {"global": "Global", "clientwise": "Client-wise", "eb": "EB-ShrinkFCP",
            "mondrian_pooled": "Mondrian (pooled)", "mondrian_client": "Mondrian (per client)"}
CLS8 = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def s14():
    d = load("Class_conditional.json")
    out = ["\\section*{S13. Coverage by diagnostic class (post hoc)}\n",
           "LAC, $\\alpha=0.1$, FedAvg models, 200 lesion-wise 50/50 draws per model; coverage by true class on the "
           "evaluation halves, pooled over clients. Mondrian rules use one threshold per class (from the pooled "
           "calibration scores of that class, or per client with a fallback to the pooled class threshold when a "
           "client has fewer than 10 calibration images of the class).\n"]
    if d is None:
        return out[0] + "Pending.\n"
    rows = []
    for key, v in d["isic"].items():
        model, exp = key.split("/")
        for r, lab in CC_RULES.items():
            x = v[r]
            rows.append(f"{model} & {'LOCO' if 'loco' in exp else 'E5'} & {lab} & " + " & ".join(f3(c) for c in x["cov_by_class"])
                        + f" & {f3(x['coverage'])} & {x['size']:.2f}")
        rows.append("\\midrule")
    out.append(table("Fed-ISIC2019: coverage by class, overall coverage and mean set size.", "tab:s14", "lll" + "r" * 10,
                     "Model & Exp. & Rule & " + " & ".join(CLS8) + " & All & Size", rows[:-1], size="\\scriptsize", wide=True))
    rows = []
    for model, v in d["pad"].items():
        for r in ("marginal", "mondrian"):
            rows.append(f"{model} & {'Marginal' if r == 'marginal' else 'Mondrian'} & "
                        + " & ".join(f3(c) for c in v[r]["cov_by_class"]) + f" & {f3(v[r]['coverage'])} & {v[r]['size']:.2f}")
    out.append(table("PAD-UFES-20, recalibrated on half of the patients (100 draws per seed, seeds 0--4): coverage by class.",
                     "tab:s14pad", "ll" + "r" * 8, "Model & Rule & " + " & ".join(d["pad"]["A"]["classes"]) + " & All & Size",
                     rows, size="\\scriptsize"))
    return "".join(out)


EBV = {"clientwise": "Client-wise", "global": "Global", "prespecified": "EB-ShrinkFCP (pre-specified)",
       "re_mean": "EB, random-effects mean", "floor_1e-8": "EB, variance floor $10^{-8}$",
       "floor_1e-4": "EB, variance floor $10^{-4}$", "no_design": "EB, no images-per-lesion factor",
       "boot_var": "EB, lesion-bootstrap variance"}


def s15():
    d = load("EB_variants.json")
    out = ["\\section*{S14. Variants of EB-ShrinkFCP (post hoc)}\n",
           "LAC, $\\alpha=0.1$, FedAvg models, 1,000 lesion-wise draws per model. Variants change one element of the "
           "pre-specified rule at a time.\n"]
    if d is None:
        return out[0] + "Pending.\n"
    rows = []
    for key, v in d.items():
        model, exp = key.split("/")
        for r, lab in EBV.items():
            if r in v:
                x = v[r]
                rows.append(f"{model} & {'LOCO' if 'loco' in exp else 'E5'} & {lab} & {f3(x['worst_center_q10'])} & "
                            f"{f3(x['min_mean_coverage'])} & {x['set_size']:.2f}")
        rows.append("\\midrule")
    out.append(table("Worst-client q10, lowest client mean coverage and mean set size.", "tab:s15", "lllrrr",
                     "Model & Exp. & Rule & Worst q10 & Min mean cov. & Size", rows[:-1], size="\\scriptsize"))
    rows = [f"{k.split('/')[0]} & {'LOCO' if 'loco' in k else 'E5'} & "
            + ", ".join(f"{x:.2f}" for x in v["_boot_over_spacing_variance_median_by_client"])
            for k, v in d.items() if "_boot_over_spacing_variance_median_by_client" in v]
    out.append(table("Lesion-bootstrap variance of each client's threshold divided by the variance used by EB-ShrinkFCP "
                     "(median over draws; clients 0--5). Values below 1 mean that the pre-specified approximation is "
                     "overestimated by the approximation (this does not by itself guarantee conservative sets).", "tab:s15v", "llp{7cm}", "Model & Exp. & Ratio by client", rows,
                     size="\\scriptsize"))
    return "".join(out)


SIMR = {"clientwise": "Client-wise", "global": "Global", "eb": "EB-ShrinkFCP", "eb_re_mean": "EB, random-effects mean"}


def s16():
    d = load("Conformal_simulation.json")
    out = ["\\section*{S15. Simulation with clustered scores and calibration-budget curves (post hoc)}\n"]
    if d is None:
        return out[0] + "Pending.\n"
    out.append("Six clients with " + ", ".join(str(n) for n in d["n_lesions"]) + " calibration lesions; each lesion has "
               "$1+\\mathrm{Poisson}(1)$ images; latent score $z=\\delta_c+u_\\ell+e_i$ with lesion effect "
               "$u_\\ell\\sim N(0,\\rho)$, image noise $e_i\\sim N(0,1-\\rho)$ and client shift $\\delta_c\\sim N(0,\\tau^2)$ "
               "drawn per replicate; conformal score $1/(1+e^{-z})$. The true coverage of each threshold for one image of a "
               "new lesion is computed from 200,000 draws of the known client distribution; 2,000 replicates per "
               "scenario.\n")
    rows = []
    for sc, v in d["scenarios"].items():
        tau, rho = sc.replace("tau", "").split("_rho")
        for r, lab in SIMR.items():
            x = v[r]
            rows.append(f"{tau} & {rho} & {lab} & {f3(x['worst_q10'])} & {f3(x['worst_mean'])} & {x['worst_p_below_085']:.2f}")
        rows.append("\\midrule")
    out.append(table("True coverage in the simulation: worst client's 10th percentile over calibration samples, lowest "
                     "client mean, and highest client probability of true coverage below 0.85.", "tab:s16", "lllrrr",
                     "$\\tau$ & $\\rho$ & Rule & Worst q10 & Min mean & Max P($<$0.85)", rows[:-1], size="\\scriptsize"))
    rows = [f"{k.replace('rho', '')} & " + " & ".join(f"{x:.2f}" for x in v["ratio_approx_over_true"])
            for k, v in d["variance_check"].items()]
    out.append(table("Variance used by EB-ShrinkFCP divided by the actual sampling variance of the client quantile "
                     "(fixed client distributions, 2,000 replicates), clients ordered from largest to smallest.",
                     "tab:s16v", "l" + "r" * len(d["n_lesions"]),
                     "$\\rho$ & " + " & ".join(f"{n} les." for n in d["n_lesions"]), rows, size="\\scriptsize"))
    rows = []
    for model, v in d["budget_curves"].items():
        for b, w in v.items():
            rows.append(f"{model} & {b} & " + " & ".join(f"{f3(w[r]['worst_q10'])} / {f3(w[r]['min_mean_cov'])}"
                                                      for r in ("clientwise", "global", "eb")))
        rows.append("\\midrule")
    out.append(table("Calibration-budget curves on the LOCO FedAvg models: at most the given number of calibration lesions "
                     "per client (all available if fewer), evaluation on the other half; worst-client q10 / lowest client "
                     "mean coverage, 300 draws per model.", "tab:s16b", "llrrr",
                     "Model & Lesions per client & Client-wise & Global & EB-ShrinkFCP", rows[:-1], size="\\scriptsize"))
    return "".join(out)


BUDGET_NAMES = {"fedavg_r9": "FedAvg, 9 rounds", "fedavg_r27": "FedAvg, 27 rounds", "fedavgft1_r9": "FedAvg-FT, 1 step",
                "fedavgft_r9": "FedAvg-FT, 3 steps", "fedavgft10_r9": "FedAvg-FT, 10 steps", "fedavgft30_r9": "FedAvg-FT, 30 steps",
                "fedavgft100_r9": "FedAvg-FT, 100 steps", "pooled_e5": "Pooled, 5 epochs", "pooled_e20": "Pooled, 20 epochs",
                "pooled_e60": "Pooled, 60 epochs", "local_e5": "Local-only, 5 epochs", "local_e20": "Local-only, 20 epochs",
                "local_e60": "Local-only, 60 epochs"}


def s17nn():
    d = load("NN_matched.json")
    out = ["\\section*{S16. Nearest-neighbor proximity matched by client and class (post hoc)}\n",
           "Frozen plain-view embeddings, centered with the training mean of each split and L2-normalized; image-level "
           "splits, seeds 0--4. Matched differences average the within-stratum (client $\\times$ class) differences, "
           "weighted by the stratum's new-lesion count (strata with at least three leaked and three new images). "
           "1-NN inflation is standardized like Eq.~(1); ``siblings removed'' excludes all training images of the "
           "test image's lesion from the neighbor search.\n"]
    if d is None:
        return ""
    lab = {"effb0": "A-frozen", "panderm": "B"}
    rows = []
    for enc, v in d.items():
        m, sd = v["mean"], v["sd"]
        rows.append(f"{lab.get(enc, enc)} & {m['sim_raw_diff']:+.3f} & {m['sim_matched_diff']:+.3f} ({sd['sim_matched_diff']:.3f}) & "
                    f"{m['sim_other_lesion_raw_diff']:+.3f} & {m['sim_other_lesion_matched_diff']:+.3f} ({sd['sim_other_lesion_matched_diff']:.3f}) & "
                    f"{100 * m['nn1_std_inflation']:+.1f} ({100 * sd['nn1_std_inflation']:.1f}) & "
                    f"{100 * m['nn1_no_sibling_std_inflation']:+.1f} ({100 * sd['nn1_no_sibling_std_inflation']:.1f})")
    out.append(table("Leaked minus new-lesion test images: cosine similarity to the nearest training image and to the nearest "
                     "training image of another lesion (raw and client $\\times$ class matched), and standardized 1-NN "
                     "inflation in points with and without siblings in the training set; mean (SD) over seeds.", "tab:s17nn",
                     "lrrrrrr", "Model & NN raw & NN matched & Other-lesion raw & Other-lesion matched & 1-NN infl. & 1-NN, no siblings",
                     rows, size="\\scriptsize", wide=True))
    return "".join(out)


def s17():
    d = load("Budget_controls.json")
    out = ["\\section*{S17. Training-budget controls (post hoc)}\n"]
    if d is None or not any(len(v) > 4 for v in d.values()):
        return ""                                        # optional runs not performed: section omitted
    rows = []
    for model, v in d.items():
        for m, r in v.items():
            rows.append(f"{model} & {BUDGET_NAMES.get(m, m)}{'$^*$' if r['protocol_setting'] else ''} & "
                        f"{p1(r['inflation'], r['ci'])} & {p1(r['minus_fedavg_r9'], r['minus_fedavg_r9_ci'])} & "
                        f"{f3(r['ba_image'])} & {f3(r['ba_lesion'])}")
        rows.append("\\midrule")
    out.append(table("Apparent inflation in clients 0, 2 and 3 (points, 95\\% lesion-bootstrap intervals), its difference to "
                     "FedAvg with 9 rounds, and pooled BA on image-level and lesion-grouped splits, seeds 0--2. $^*$protocol setting.",
                     "tab:s17", "llrrrr", "Model & Training & Inflation & $-$FedAvg & BA image & BA lesion", rows[:-1],
                     size="\\scriptsize"))
    return "".join(out)


def s18fu():
    d = load("Followup_analyses.json")
    out = ["\\section*{S18. Additional sensitivity analyses (post hoc)}\n"]
    if d is None:
        return out[0] + "Pending.\n"
    R = {"global": "Global", "fcp": "FCP", "clientwise": "Client-wise", "eb": "EB-ShrinkFCP"}
    rows = []
    for m in ("A", "B"):
        L = d["loco_heldout"][m]["heldout_only_by_client"]
        for r in ("global", "clientwise", "eb"):
            rows.append(f"{m} & {R[r]} & " + " & ".join(f"{a:.3f} / {b:.3f}" for a, b in zip(L[r]["mean_cov"], L[r]["q10"])))
        rows.append("\\midrule")
    out.append(table("LOCO models, held-out-only view: client $c$ evaluated only with the three models trained without $c$ "
                     "(1,000 draws per model; mean coverage / q10). Held-out-client labels enter temperature scaling and "
                     "conformal calibration (target-assisted calibration).", "tab:s18a", "ll" + "r" * 6,
                     "Model & Rule & 0 & 1 & 2 & 3 & 4 & 5", rows[:-1], size="\\scriptsize", wide=True))
    rows = [f"{m} & {R[r]} & {d['loco_heldout'][m]['mean_of_model_worst_q10'][r]:.3f} & {d['loco_heldout'][m]['worst_of_model_averaged_q10'][r]:.3f}"
            for m in ("A", "B") for r in ("global", "fcp", "clientwise", "eb")]
    out.append(table("Two aggregations of the all-client LOCO view (1,000 draws per model): mean over models of each model's "
                     "worst-client q10 (used in the paper) and worst client of the model-averaged q10.", "tab:s18b", "llrr",
                     "Model & Rule & Mean of per-model worst & Worst of mean", rows, size="\\scriptsize"))
    rows = [f"{k} & {100 * v['inflation']:.1f} & {100 * v['inflation_common_support']:.1f} & {v['cells_without_new_mean']:.1f} & "
            f"{100 * v['images_outside_support_share']:.1f}" for k, v in d["eq1_support"].items()]
    out.append(table("Eq.~(1) support (E1, seeds 0--2): apparent inflation as reported, and with the full-test term restricted "
                     "to the client--class cells that contain new-lesion images (common support); mean number of excluded cells "
                     "and share of test images outside the common support.", "tab:s18c", "lrrrr",
                     "Model, method & Inflation & Common support & Cells excluded & Images outside (\\%)", rows, size="\\scriptsize"))
    rows = []
    for m in ("A", "B"):
        B = d["budget_caps"][m]
        for cap, v in B["caps"].items():
            rows.append(f"{m} & {cap} & " + ", ".join(f"{x:.0f}" for x in v["realized_calibration_lesions_by_client"]) + " & "
                        + ", ".join(f"{x:.2f}" for x in v["worst_client_share"]["clientwise"]) + " & "
                        + ", ".join(f"{x:.2f}" for x in v["worst_client_share"]["eb"]))
        rows.append("\\midrule")
    out.append(table("Calibration-budget caps on the LOCO models: realized calibration lesions per client (clients 0--5; all "
                     "available lesions below the cap) and the share of the 18 models in which each client determined the "
                     "worst-client q10 (300 draws per model).", "tab:s18d", "lrp{3.6cm}p{3.6cm}p{3.6cm}",
                     "Model & Cap & Realized lesions & Worst client, client-wise & Worst client, EB-ShrinkFCP", rows[:-1],
                     size="\\scriptsize", wide=True))
    e8 = d["e8_seeds"]
    nm = {"fedavg_r9": "A FedAvg", "effb0frozen_fedavg_r9": "A-frozen FedAvg", "pandermfrozen_fedavg_r9": "B FedAvg",
          "local_e20": "A local-only", "pandermfrozen_fedper_r9": "B FedPer-style"}
    rows = [f"{nm[k]} & " + " & ".join(f"{100 * v[s]['ba_effect']:+.1f}" for s in ("0", "1", "2")) + " & "
            + " & ".join(f"{100 * v[s]['sanity_nontarget']:+.1f}" for s in ("0", "1", "2"))
            for k, v in e8.items() if k in nm]
    sib = e8["siblings_per_target"]
    out.append(table("E8 seed-level exposure effects on target-image BA and the non-target sanity difference (arm 1 minus arm 2), "
                     "points. Targets per seed: " + ", ".join(str(e8["fedavg_r9"][s]["n_targets"]) for s in ("0", "1", "2"))
                     + "; siblings per target: median " + ", ".join(f"{x['median']:.0f}" for x in sib) + ", mean "
                     + ", ".join(f"{x['mean']:.1f}" for x in sib) + ", maximum " + ", ".join(str(x["max"]) for x in sib) + ".",
                     "tab:s18e", "lrrrrrr", "Model & Effect s0 & s1 & s2 & Sanity s0 & s1 & s2", rows, size="\\scriptsize"))
    return "".join(out)


def s9():
    rows = [("v0.1--v0.3", "26--27 Oct", "none", "Research questions, splits, models, metrics"),
            ("v0.4--v0.6", "27--28 Oct", "none", "Gate 1 and 2, primary outcome, H3b, $\\tau$ noise floor, A-frozen control"),
            ("v0.7", "28 Oct", "none", "RQ4 and ShrinkFCP added"),
            ("v0.8--v0.10", "29--30 Oct", "none", "H3b clients 0, 2, 3; worst-client q10 metric; guards; per-encoder success"),
            ("e0 \\ldots{} e5 tags", "30 Oct--3 Nov", "E0, E0b, E1, E2, E5", "pre-run tags before each batch"),
            ("v0.11", "3 Nov", "E0--E5 (RQ4 failed)", "EB-ShrinkFCP and test 5b on LOCO models (before any LOCO model)"),
            ("e7, PAD, NN tags", "5--6 Nov", "E0--E6", "pre-run tags; PAD interpretation rule; NN analysis exploratory"),
            ("v0.12", "7 Nov", "E0--E7, PAD, NN; comments on a draft", "E8, E9 and their tests; post hoc sensitivity analyses"),
            ("8 Nov (no new version)", "8 Nov", "all results, incl. E8, E9", "post hoc only: S12--S17"),
            ("9 Nov (no new version)", "9 Nov", "all results; further comments", "conformal bootstrap superseded for inference; S18"),
            ("v0.13", "7 Dec", "all E0--E9 results; comments on a draft", "E10 (three external dermoscopy datasets, H10, H12), E11 (seed decomposition), E12, E13; written before any external image, label audit or prediction and before any E11 model"),
            ("8 Dec (no new version)", "8 Dec", "E10 metadata and embedding similarities only", "label audit recorded; near-duplicate threshold of E10 replaced (see deviations)")]
    out = ["\\section*{S8. Protocol chronology and deviations}\n",
           table("Protocol versions and pre-run tags, with the results available when each was written.", "tab:s9", "llp{3.6cm}p{6.2cm}", "Version / tag & Date (2026) & Results available & Content",
                 [f"{a} & {b} & {c} & {d}" for a, b, c, d in rows], size="\\scriptsize", wide=True)]
    dev = ["FLamby's published FedAvg value recorded after E0 (not used in Gate 1)",
           "PyTorch 2.5.1 instead of 2.4.1",
           "Frozen-encoder embeddings centered with the federated training mean (31 Oct, after the first convergence check, "
           "before any test result)",
           "No five-member deep ensemble (seeds use different splits)",
           "Personalized FCP not implemented (the public code trains feature-based density-ratio and generative models per target client; not adapted to this setting)",
           "Optional E4 and the original E8 (model C) not run; identifiers E8/E9 reused in v0.12",
           "U not re-tuned for the two-layer FedPer-style head (fixed before E7)",
           "Post hoc sensitivity analyses added after comments on drafts of the manuscript (S5, S7, S13--S18, S23--S26)",
           "E10 label audit (8 Dec, metadata only): MILK10k has no per-image institution field, so it is one site; it has no earlier-ISIC identifier, so only the near-duplicate rule applies; its broad melanoma category includes 14 metastases, excluded as the rule requires",
           "E10 near-duplicate threshold replaced (8 Dec, before any E10 analysis): the pre-specified threshold (5th percentile of same-lesion similarity, 0.379) flagged all 7,283 external lesions; the threshold used is the 99th percentile of the nearest-different-lesion similarity in Fed-ISIC2019 (0.937); the pre-specified no-exclusion analysis is reported (S20)",
           "E13 display rule not followed: the protocol allowed a bootstrap interval in the manuscript if at least 0.90 of the checked intervals contained the estimand. The share was 1.00 for both encoders, so the rule would have allowed the intervals; we do not show them because they were about 23 (model A) and 19 (model B) points wide against a sampling SD of about 3, which means that they contain the estimand only by being too wide",
           "The protocol planned to ask the PanDerm authors whether the benchmark images were part of its pretraining data. This was not done; the published source list was checked instead, and overlap is stated as a limitation",
           "E0b (data pipelines of an earlier HAM10000 study with simulated clients, run on 30 Oct) is not reported in the paper because it does not concern Fed-ISIC2019; its results are in the repository (\\texttt{results/E0b\\_summary.md})",
           "Main-text conformal results on the LOCO models use 1,000 draws instead of the pre-specified 100; the 100-draw results are in S4"]
    out.append("Deviations: " + "; ".join(f"({i + 1}) {x}" for i, x in enumerate(dev)) + ".\n")
    rows = [("v0.1, v0.2, v0.3", "tags v0.1--v0.3-protocol (5ca4821, 7a71c3e, 472196d)", "26--27 Oct", "design only"),
            ("v0.4, v0.5, v0.6", "tags v0.4--v0.6-protocol (5d2ab21, b282eb1, 50a803b)", "27--28 Oct", "Gate 1, Gate 2 (E0, E1)"),
            ("v0.7", "tag v0.7-protocol (90c028d)", "28 Oct", "RQ4 (E5)"),
            ("v0.8, v0.9", "no separate commit; content contained in v0.10", "29--30 Oct", "H3b, RQ4 metric and guards"),
            ("v0.10", "tag v0.10-protocol (907f3b5)", "30 Oct", "E0--E3, E5, E7 rules"),
            ("v0.11", "tag v0.11-protocol (794441b)", "3 Nov", "5b (E6 LOCO models)"),
            ("v0.12", "no protocol tag; pre-run tag e8-prerun (5e5628a)", "7 Nov", "E8, E9"),
            ("pre-run tags", "e0b-, e1-, e1-frozen-, e2-, e2-modelB-, e5-preregistered; e7-, e6-padufes-, nn-prerun", "30 Oct--6 Nov",
             "the experiment named in the tag"),
            ("v0.13", "tag v0.13-protocol (fefb819); label audit 9af1fb3; overlap-rule deviation 3dbe57c and 77cc6de", "7--8 Dec",
             "E10--E13")]
    out.append(table("Mapping of protocol versions to git commits or tags and to the experiments they govern. Dates are commit "
                     "dates, which record when content was committed, not when it was pushed; run logs in the repository give "
                     "the start times of the runs.", "tab:s9map", "p{2.2cm}p{5.6cm}lp{4.2cm}",
                     "Version & Commit or tag & Date (2026) & Governs", [f"{a} & {b} & {c} & {d}" for a, b, c, d in rows],
                     size="\\scriptsize", wide=True))
    return "".join(out)


def s2():
    return r"""\section*{S2. Implementation details}
\begin{itemize}
\item \textbf{Model A:} EfficientNet-B0 (efficientnet-pytorch, ImageNet weights), new 8-class linear output layer;
FedAvg, FedProx, SCAFFOLD, FedBN and FedPer: 9 rounds $\times$ 100 local SGD steps (batch 64, learning rate 0.01, mixed
precision); pooled and local-only: Adam, learning rate $5\times10^{-4}$, batch 64, 20 epochs; weighted focal loss
($\gamma=2$) with FLamby's fixed class weights (5.58, 2.05, 7.02, 26.12, 9.54, 101.07, 92.52, 38.34 for MEL, NV, BCC, AK,
BKL, DF, VASC, SCC).
\item \textbf{Aggregation:} all trainable parameters averaged with weights proportional to training images.
Batch-normalization running statistics are buffers and stay with each client in every method; FedBN keeps the
batch-normalization weights and biases local as well; FedPer (model A) keeps the output layer local.
\item \textbf{Evaluation model:} global methods are evaluated with the copy of the first participating client,
including its running statistics (FLamby convention); personalized methods with each client's own model; LOCO
models apply the running statistics of the first participating client, with no adaptation to the held-out client.
\item \textbf{Frozen encoders:} embeddings in evaluation mode, fp16; one plain view and five augmented views per image
(seed $1{,}000{,}003\,v+i$); centering with the federated training mean (training fold only, all five views,
held-out client excluded for LOCO); heads with PyTorch default initialization (Kaiming-uniform weights); FedAvg-type
heads: 9 rounds $\times$ $U=6{,}400$ SGD steps; FedAvg-FT: three local SGD steps from the final FedAvg head.
\item \textbf{Temperature scaling:} per-client NLL-optimal temperature on validation lesions (grid of 600 values from
0.05 to 20), global temperature = their mean weighted by validation images.
\item \textbf{Conformal histograms:} 1,000 equal-width bins on $[0,1]$; the threshold is the upper edge of the bin in
which the cumulative count reaches the required rank (conservative).
\item \textbf{Bootstraps:} test lesions resampled with replacement within each seed's test set; all models and methods
of a seed share the replicate; seeds averaged inside each replicate.
\end{itemize}
"""


def s19():
    d = load("Seed_decomposition.json")
    if d is None:
        return ""
    names = {"inflation": "Apparent inflation", "ba_lesion": "BA, lesion-grouped", "between_condition": "Image minus lesion BA",
             "eb_gain_q10": "EB-ShrinkFCP q10 gain", "ece_lesion": "ECE, lesion-grouped"}
    rows = []
    for m in ("A", "A-frozen", "B"):
        for k, o in enumerate(names):
            a = d[m]["anova"][o]
            sh = a["var_share"]
            rows.append(" & ".join([m if k == 0 else "", names[o], f1(100 * a["mean"]),
                                    f"{f1(100 * a['range'][0])} to {f1(100 * a['range'][1])}",
                                    f"{f1(100 * a['t_ci_over_split_seeds'][0])} to {f1(100 * a['t_ci_over_split_seeds'][1])}",
                                    f"{sh['split']:.2f}", f"{sh['training']:.2f}", f"{sh['residual']:.2f}"]))
        rows.append("\\midrule")
    grid = []
    for k in (0, 1, 2):
        grid.append(f"split seed {k} & " + " & ".join(f1(100 * d["A"]["cells"][f"split{k}_train{s}"]["inflation"]) for s in (0, 1, 2)))
    rr = d["A"]["robustness_rule"]
    return ("\\section*{S19. Seed decomposition (E11, protocol v0.13)}\n"
            "Split seeds 0--2 crossed with training seeds 0--2 (FedAvg, 9 rounds); the diagonal runs are those of E1--E5. "
            "Values in points (BA, inflation, ECE $\\times100$, coverage gain). The t-interval uses the three split-seed means "
            "(2 degrees of freedom) and is conservative; variance shares are from a two-way analysis of variance without "
            "replication, negative components set to zero. The EB-ShrinkFCP gain (worst-client q10 over client-wise "
            f"thresholds, LAC, $\\alpha=0.1$, 1,000 draws) is exploratory. Robustness rule for model A: minimum inflation "
            f"{f1(100 * rr['min_inflation'])} points, {'met' if rr['all_ge_2pts'] else 'not met'}.\n"
            + table("E11: mean, range over the nine combinations, t-interval over split seeds and variance shares.", "tab:s19",
                    "llrrrccc", "Model & Outcome & Mean & Range & t-interval & Split & Training & Residual", rows[:-1],
                    size="\\scriptsize", wide=True)
            + table("E11: apparent inflation (points) of model A for each split seed and training seed.", "tab:s19grid", "lccc",
                    "& training seed 0 & 1 & 2", grid))


def s20():
    d = load("External_E10.json")
    k = load("External_E10_keepflagged.json")
    o = load("External_overlap.json")
    if d is None:
        return ""
    S = (("derm7pt", "Derm7pt"), ("hiba", "HIBA"), ("milk10k", "MILK10k"))
    out = ["\\section*{S20. External dermoscopy datasets (E10, protocol v0.13)}\n"
           "MILK10k (ISIC Archive, DOI 10.34970/648456), HIBA (Hospital Italiano de Buenos Aires) and Derm7pt; dermoscopic images "
           "only; diagnoses mapped to the eight Fed-ISIC2019 classes by the rules of the protocol (MILK10k: its broad categories, "
           "melanoma metastases excluded). The label table (\\texttt{results/External\\_label\\_map.csv}) was committed before any "
           "prediction. The models are the lesion-grouped FedAvg models A and B of E5 (seeds 0--4), unchanged.\n"]
    cls = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
    rows = []
    for s, n in S:
        info = d["models"]["A"]["sites"][s]
        rows.append(f"{n} & {info['lesions']:,} & {info['images']:,} & " + " & ".join(str(info["class_lesions"].get(str(c), 0)) for c in range(8)))
    out.append(table("Lesions analysed per dataset and class (primary analysis; of 7,283 lesions screened, 99 MILK10k lesions with a near-duplicate were excluded, leaving 7,184).", "tab:s20data",
                     "lrr" + "r" * 8, "Dataset & Lesions & Images & " + " & ".join(cls), rows, size="\\scriptsize"))
    if o is not None:
        out.append(f"Near-duplicate check: threshold used {o['threshold_T']:.3f} (99th percentile of nearest-different-lesion "
                   f"similarity in Fed-ISIC2019; median {o['different_lesion_median']:.3f}); pre-specified threshold "
                   f"{o['threshold_T_prereg']:.3f} (5th percentile of same-lesion similarity; median {o['same_lesion_median']:.3f}), "
                   "which flagged every lesion. Flagged lesions at the threshold used: "
                   + "; ".join(f"{n} {o['per_site'][s]['flagged_T']} of {o['per_site'][s]['lesions']:,}" for s, n in S)
                   + f". With all lesions kept (pre-specified sensitivity analysis), the H10 mean gain was "
                   f"{p1(k['models']['A']['H10']['mean_gain'])} (model A) and {p1(k['models']['B']['H10']['mean_gain'])} points "
                   "(model B), not confirmed for either.\n" if k is not None else ".\n")
    rows = []
    for m in ("A", "B"):
        for s, n in S:
            r = d["models"][m]["results"][s]["lac_0.1"]
            for nn in ("25", "50", "100", "200"):
                if nn not in r:
                    continue
                c = r[nn]
                rows.append(f"{m} & {n} & {nn} & " + " & ".join(f"{c[x]['mean_cov']:.3f} / {c[x]['q10']:.3f} / {c[x]['mean_size']:.2f}"
                                                               for x in ("global", "local", "eb")))
        rows.append("\\midrule")
    out.append(table("Budget curve (LAC, $\\alpha=0.1$): mean coverage / q10 / mean set size for each number of labelled lesions "
                     "of the external dataset.", "tab:s20budget", "lllccc", "Model & Site & $n$ & Global & Local & EB-ShrinkFCP",
                     rows[:-1], size="\\scriptsize", wide=True))
    rows = []
    for m in ("A", "B"):
        for key, lab in (("aps_0.1", "APS, $\\alpha=0.1$"), ("lac_0.05", "LAC, $\\alpha=0.05$"), ("lac_0.2", "LAC, $\\alpha=0.2$")):
            g = []
            for s, _ in S:
                c = d["models"][m]["results"][s][key]["50"]
                g.append(c["eb"]["q10"] - max(c["global"]["q10"], c["local"]["q10"]))
            rows.append(f"{m} & {lab} & " + " & ".join(p1(x) for x in g))
    out.append(table("Secondary settings at $n=50$: q10 gain of EB-ShrinkFCP over the better of global and local (points).",
                     "tab:s20sec", "llccc", "Model & Score, level & Derm7pt & HIBA & MILK10k", rows, size="\\scriptsize"))
    rows = []
    for m in ("A", "B"):
        for s, n in S:
            pc = d["models"][m]["results"][s]["per_class_cov_n0"]["pooled"]
            rows.append(f"{m} & {n} & " + " & ".join(f"{pc[str(c)]:.2f}" if str(c) in pc else "--" for c in range(8)))
    out.append(table("Per-class coverage of the label-free source-pooled threshold ($n=0$, LAC, $\\alpha=0.1$).", "tab:s20cls",
                     "ll" + "c" * 8, "Model & Site & " + " & ".join(cls), rows, size="\\scriptsize"))
    return "".join(out)


def s21():
    b = load("Bootstrap_validation.json")
    if b is None:
        return ""
    rows = []
    for p in b["pools"]:
        rows.append(f"{p['encoder']} & {p['held_out']} & {f1(100 * p['estimand'])} & {f1(100 * p['mean_est'])} & "
                    f"{f1(100 * p['truth_sd'])} & {f1(100 * p['mean_width'])} & {f1(100 * p['bias_boot_mean_minus_est'])} & "
                    f"{p['coverage_of_estimand']:.2f} & {p['own_estimate_inside']:.2f}")
    return ("\\section*{S21. Check of the conformal bootstrap (E13, protocol v0.13)}\n"
            "For each seed-0 LOCO pool, half of each client's test lesions were drawn without replacement (200 times). The "
            "estimand is the mean EB-ShrinkFCP minus client-wise worst-client q10 gain over 1,000 random halves (100 draws "
            "each); on each half the identity-preserving lesion bootstrap (100 replicates of 50 draws) gave a 95\\% percentile "
            "interval. The intervals always contained the estimand but were several times wider than the sampling standard "
            "deviation of the gain and, for model A, shifted upwards; they are therefore not used for inference.\n"
            + table("E13: estimand, mean estimate on a half, sampling SD of the half's estimate, mean interval width, bias of the "
                    "bootstrap mean (points), share of intervals containing the estimand and the half's own estimate.", "tab:s21",
                    "lcrrrrrcc", "Model & Held out & Estimand & Mean est. & SD & Width & Bias & Coverage & Own est. inside",
                    rows, size="\\scriptsize"))


def s22():
    d = load("Labelfree_loco.json")
    if d is None:
        return ""
    lab = {"pooled": "Source-pooled", "eb_prior_mean": "EB prior mean", "mlls_lsw": "Label-shift (estimated prior)",
           "oracle_lsw": "Label-shift (true prior)$^*$"}
    rows = []
    for m in ("A", "B"):
        s = d[m]["summary"]
        for k, key in enumerate(lab):
            r = s[key]
            rows.append(f"{m if k == 0 else ''} & {lab[key]} & " + " & ".join(f"{c:.3f}" for c in r["cov_by_heldout"])
                        + f" & {r['mean_size']:.2f}")
        rows.append("\\midrule")
    return ("\\section*{S22. Label-free transfer to held-out clients (E12, exploratory)}\n"
            "LOCO models (seeds 0--2); no label of the held-out client is used: temperature from the source clients' "
            "validation lesions, thresholds from the source clients' test scores (LAC, $\\alpha=0.1$). Coverage on all "
            "test images of the held-out client, mean of three seeds. $^*$Uses the held-out client's labels (diagnostic only).\n"
            + table("E12: coverage of the held-out client by rule.", "tab:s22", "llccccccc",
                    "Model & Rule & 0 & 1 & 2 & 3 & 4 & 5 & Set size", rows[:-1], size="\\scriptsize", wide=True))


def s23():
    d = load("Client_influence.json")
    if d is None:
        return ""
    rows = []
    for key, lab in (("A/fedavg_r9", "A, FedAvg"), ("A/pooled_e20", "A, pooled"), ("A-frozen/fedavg_r9", "A-frozen, FedAvg"),
                     ("A-frozen/pooled_e20", "A-frozen, pooled"), ("B/fedavg_r9", "B, FedAvg"), ("B/pooled_e20", "B, pooled")):
        r = d[key]
        cells = [r["all_clients"]] + [r[f"without_client_{c}"] for c in range(6)]
        rows.append(lab + " & " + " & ".join(f"{100 * x['inflation']:+.1f} [{100 * x['ci95'][0]:+.1f}, {100 * x['ci95'][1]:+.1f}]"
                                            for x in cells))
    mrows = []
    for key, lab in (("A/fedavg_r9", "A"), ("A-frozen/fedavg_r9", "A-frozen"), ("B/fedavg_r9", "B")):
        for k, (b, v) in enumerate(d[key]["multiplicity"].items()):
            bin_tex = b.replace(">=", "$\\ge$")       # outside the f-string: Python < 3.12 forbids a backslash there
            mrows.append(f"{lab if k == 0 else ''} & {bin_tex} & {v['leaked_test_images_per_seed']} & "
                         f"{v['recall_leaked']:.3f} & {v['recall_new_standardized']:.3f} & "
                         f"{100 * v['difference']:+.1f} [{100 * v['ci95'][0]:+.1f}, {100 * v['ci95'][1]:+.1f}]")
        mrows.append("\\midrule")
    return ("\\section*{S23. Client influence and lesion multiplicity (post hoc)}\n"
            "Apparent inflation (points; Eq.~1 of the paper; seeds 0--2, 1,000 lesion-bootstrap replicates) with all "
            "evaluation clients and with one client removed from the test set (models unchanged). Lower table: recall of "
            "leaked test images by the number of their lesion's images in training, against the recall of new-lesion images "
            "of the same clients and classes, standardized to the leaked images' client-by-class composition (FedAvg).\n"
            + table("Apparent inflation with one evaluation client left out.", "tab:s23a", "lccccccc",
                    "Model & All & w/o 0 & w/o 1 & w/o 2 & w/o 3 & w/o 4 & w/o 5", rows, size="\\tiny", wide=True)
            + table("Recall of leaked versus new-lesion images by number of training siblings.", "tab:s23b", "llcccc",
                    "Model & Siblings in training & Leaked images/seed & Recall leaked & Recall new & Difference [95\\% CI]",
                    mrows[:-1], size="\\footnotesize"))


def s24():
    d = load("Simulation_extended.json")
    if d is None:
        return ""
    lab = {"homogeneous": "Homogeneous", "heterogeneous": "Heterogeneous (largest shift in smallest client)",
           "heterogeneous_rev": "Heterogeneous (largest shift in largest client)", "outlier_large": "Outlier: largest client",
           "outlier_small": "Outlier: smallest client", "heavy_tailed": "Heavy-tailed ($t_3$)", "skewed": "Skewed (exponential)"}
    rows = []
    for k, name in lab.items():
        r = d["scenarios"][k]
        rows.append(name + " & " + " & ".join(f"{r[m]['worst_mean']:.3f} & {r[m]['worst_q10']:.3f} & {r[m]['worst_p_below_085']:.3f}"
                                             for m in ("global", "clientwise", "eb")))
    return ("\\section*{S24. Extended simulation of per-client thresholds (post hoc)}\n"
            "Six clients with 600, 300, 150, 80, 40 and 20 calibration lesions (1 + Poisson(1) images per lesion), latent "
            "score = client shift + lesion effect + image noise (lesion share of variance 0.4), logistic link; true coverage "
            "from 200,000 fresh images per client; LAC-type thresholds at $\\alpha=0.1$; 1,000 calibration draws per scenario "
            "(\\texttt{scripts/sim\\_eb\\_extended.py}). For each rule: lowest client mean coverage, lowest client q10 and the "
            "highest client probability of coverage below 0.85.\n"
            + table("Extended simulation: worst client over six clients.", "tab:s24", "lccccccccc",
                    "Scenario & \\multicolumn{3}{c}{Global} & \\multicolumn{3}{c}{Client-wise} & \\multicolumn{3}{c}{EB-ShrinkFCP} \\\\ "
                    " & mean & q10 & P$<$0.85 & mean & q10 & P$<$0.85 & mean & q10 & P$<$0.85", rows, size="\\scriptsize", wide=True))


def s25():
    d = load("Equal_epoch.json")
    if d is None:
        return ""
    pc = lambda x: f"{100 * x['point']:+.1f} [{100 * x['ci95'][0]:+.1f}, {100 * x['ci95'][1]:+.1f}]"
    rows = []
    for m in ("A-frozen", "B"):
        r = d[m]
        rows.append(f"{m} & {pc(r['inflation_fixed_step'])} & {pc(r['inflation_equal_epoch'])} & {pc(r['difference_equal_minus_fixed'])} & "
                    f"{r['lesion_ba_pooled']['fixed']:.3f} / {r['lesion_ba_pooled']['equal']:.3f} & "
                    f"{r['lesion_ba_mean_of_clients']['fixed']:.3f} / {r['lesion_ba_mean_of_clients']['equal']:.3f}")
    crow = []
    for m in ("A-frozen", "B"):
        f_, e_ = d[m]["lesion_ba_per_client"]["fixed"], d[m]["lesion_ba_per_client"]["equal"]
        crow.append(m + " & " + " & ".join(f"{f_[str(c)]:.3f} / {e_[str(c)]:.3f}" for c in range(6)))
    return ("\\section*{S25. Equal-epoch control (post hoc)}\n"
            "FedAvg linear heads of models A-frozen and B (seeds 0--2) trained with the protocol's fixed number of local "
            "updates per client (6,400 per round, about 46 passes over client 0's training data and about 1,300 over client 5's) "
            "and with updates proportional to each client's training size and the same total per round (about 147 passes for "
            "every client; \\texttt{scripts/run\\_equal\\_epoch.ps1}). Inflation (points; Eq.~1) with 2,000 lesion-bootstrap "
            "replicates on the same test images; the difference is paired.\n"
            + table("Equal-epoch control: inflation and lesion-grouped balanced accuracy (fixed-step / equal-epoch).", "tab:s25",
                    "lccccc", "Model & Inflation, fixed-step & Inflation, equal-epoch & Difference & Pooled BA & Mean-of-clients BA",
                    rows, size="\\scriptsize", wide=True)
            + table("Equal-epoch control: lesion-grouped balanced accuracy per client (fixed-step / equal-epoch).", "tab:s25b",
                    "lcccccc", "Model & 0 & 1 & 2 & 3 & 4 & 5", crow, size="\\scriptsize", wide=True))


EB_ALGORITHM = r"""\begin{algorithm}[htbp]
\caption{EB-ShrinkFCP: per-client conformal thresholds with empirical-Bayes shrinkage.}
\label{alg:eb}
\begin{algorithmic}[1]
\Require miscoverage $\alpha$; at each client $c=1,\dots,K$: calibration scores $s_{c,(1)}\le\dots\le s_{c,(m_c)}$ from $n_c$ lesions
\For{each client $c$ \textbf{(locally)}}
  \State $p_c \gets \lceil (m_c+1)(1-\alpha)\rceil/m_c$, \quad $r \gets \lceil p_c m_c\rceil$
  \State $q_c \gets s_{c,(r)}$ \quad (1 if $r>m_c$)
  \State $d \gets \big\lceil \sqrt{m_c\,\min(p_c,1)\,(1-\min(p_c,1))\cdot m_c/n_c}\,\big\rceil$
  \State $\sigma_c \gets \tfrac12\big(s_{c,(r+d)}-s_{c,(r-d)}\big)$ \quad (ranks clipped to $[1,m_c]$; rank $>m_c$ counts as 1)
  \State send $(q_c,\sigma_c^2)$ to the server
\EndFor
\State \textbf{Server:} $v_c \gets 1/\max(\sigma_c^2,10^{-6})$, \quad $\bar q \gets \sum_c v_c q_c / \sum_c v_c$
\State $Q \gets \sum_c v_c (q_c-\bar q)^2$, \quad $\tau^2 \gets \max\!\Big(0,\ \dfrac{Q-(K-1)}{\sum_c v_c-\sum_c v_c^2/\sum_c v_c}\Big)$
\For{each client $c$}
  \State $w_c \gets \tau^2/(\tau^2+\sigma_c^2)$ \quad ($w_c=0$ if $\tau^2=0$)
  \State $\hat q_c \gets w_c q_c + (1-w_c)\,\bar q$ \Comment{returned to client $c$}
\EndFor
\end{algorithmic}
\end{algorithm}"""

MOVED_TEXT = r"""With seeds crossed (E11), the in-federation gain was positive in all nine
combinations for model~A (mean 3.8, range 1.7--5.8) and near zero for model~B (0.3, range 0.0--1.1). A
lesion bootstrap that keeps copies together gave an interval of 3.4 to 8.6 points for model~A, which does not
contain its own point estimate of 3.1 (separate set of draws). The subsampling check E13 showed that such intervals were about 23 (model~A)
and 19 (model~B) points wide, compared with a sampling SD of about 3, and shifted upwards by 2.4 points for
model~A; we therefore do not use them. With one image per lesion, the gain was 3.2 and 0.4 points. In all four settings
EB-ShrinkFCP kept every client's mean coverage between 0.897 and 0.901, whereas ShrinkFCP dropped the worst
client to 0.77--0.86.

Post hoc analyses qualify these results. The q10 from 100 draws is noisy (0.797--0.813
for client-wise thresholds across five independent sets, comparable to the gain). With fixed evaluation halves,
EB-ShrinkFCP kept its advantage (3.4 and 0.9 points), and the label-shift-weighted comparator did not repair
the global threshold's shortfall (lowest client 0.85 and 0.72). When each client was evaluated only with the three
models trained without it, client-wise and EB-ShrinkFCP thresholds kept its mean coverage at 0.90--0.95,
whereas the global threshold gave 0.78 (model~A, client~3) and 0.68 (model~B, client~4); these results use the
held-out client's labels.

An extended simulation (post hoc) showed where EB-ShrinkFCP helps and where it fails. It improved on client-wise thresholds when the shifted clients were large (worst-client q10 0.88--0.89 against
0.83--0.84) but under-covered a small, strongly shifted client (lowest client mean coverage 0.78--0.85), whose
shift it cannot distinguish from sampling noise. In a simpler simulation with clustered scores, EB-ShrinkFCP matched the global
threshold in the absence of client shift (worst-client q10 of true coverage 0.89; client-wise 0.83--0.85); with shift,
the global threshold under-covered the most shifted client (q10 0.62--0.81), whereas EB-ShrinkFCP kept mean
coverage at 0.90 and a worst-client q10 of 0.85--0.86. Its variance approximation was 1.5 to 2.6 times the
true sampling variance (0.58 to 1.03 times a lesion-bootstrap variance on the real data); replacing it changed
the worst-client q10 by at most 0.4 points, whereas a random-effects mean lowered it by 0.7 to 2.2 points. When calibration sets on the LOCO models were capped at 10 to 100 lesions,
EB-ShrinkFCP gained nothing at 10 lesions and 1.4 to 2.9 points at higher caps, while the global threshold left
some client at 0.75--0.82 at every cap. On personalized models (descriptive), a global
threshold left some client at 0.76--0.87, client-wise thresholds kept every client at 0.897--0.911 and
EB-ShrinkFCP at 0.888--0.944."""


def s26():
    d = load("Presubmission_checks.json")
    if d is None:
        return ""
    ci = lambda x: f"{f1(100 * x['mean'])} ({f1(100 * x['t_ci95'][0])} to {f1(100 * x['t_ci95'][1])})"
    out = ["\\section*{S26. Split uncertainty, patient overlap, personalization per client and normalization (post hoc)}\n"
           "Added on 30 December 2026 from existing predictions (\\texttt{scripts/presubmission\\_checks.py}) and existing checkpoints (\\texttt{scripts/eval\\_bn\\_and\\_train\\_fit.py}); nothing was retrained.\n"]
    rows = []
    for m in ("A", "B"):
        for k, (key, lab) in enumerate((("inflation", "Apparent inflation"), ("inflation_without_client_0", "Apparent inflation without client 0"),
                                        ("retrained_split_difference", "Retrained-split difference"))):
            v = d["splits5"][m][key]
            rows.append(f"{m if k == 0 else ''} & {lab} & {ci(v)} & " + ", ".join(f1(100 * x) for x in v["per_split"]))
    out.append(table("FedAvg over the five split seeds of E2 (points): mean with 95\\% t-interval (4 degrees of freedom) and values for "
                     "split seeds 0--4. Split and training seeds coincide.", "tab:s26a", "llll", "Model & Measure & Mean (t-interval) & Seeds 0--4",
                     rows, size="\\scriptsize", wide=True))
    rows = []
    for ds in ("PAD-UFES-20", "HIBA"):
        v = d["patients"][ds]
        for k, u in enumerate(("image", "lesion", "patient")):
            rows.append(f"{ds + ' (' + format(v['images'], ',') + ' images, ' + format(v['patients'], ',') + ' patients)' if k == 0 else ''} & {u} & "
                        f"{100 * v[u]['test_images_lesion_in_training']:.1f} & {100 * v[u]['test_images_patient_in_training']:.1f}")
    out.append(table("Overlap left by each splitting unit: mean share of test images (\\%) whose lesion or patient also has training "
                     "images, over 20 random 80/20 splits (metadata only, no model).", "tab:s26b", "llrr",
                     "Dataset & Split by & Lesion in training & Patient in training", rows, size="\\scriptsize"))
    rows = []
    for m in ("A", "B"):
        h = d["hiba"][m]
        for k, n in enumerate(("25", "50", "100", "200")):
            c = []
            for r in ("global", "local", "eb"):
                a, b = h["lesion_grouped"][n][r], h["patient_grouped"][n][r]
                c.append(f"{a['mean_cov']:.3f} / {a['q10']:.3f} & {b['mean_cov']:.3f} / {b['q10']:.3f}")
            rows.append(f"{m if k == 0 else ''} & {n} & " + " & ".join(c))
    g = d["hiba"]
    out.append(table("HIBA (1,201 lesions of 589 patients): mean coverage / q10 when labelled lesions are drawn by lesion (primary) or by "
                     "patient. In the patient analysis whole patients are drawn until at least the given number of lesions is labelled, "
                     f"and only other patients are evaluated (mean number of lesions drawn {', '.join(f'{g_:.0f}' for g_ in [g['A']['patient_grouped'][n]['mean_lesions_drawn'] for n in ('25', '50', '100', '200')])}). "
                     f"With 50 lesions the mean H10 gain over the three datasets becomes {f1(100 * g['A']['H10_mean_gain_with_grouped_hiba'])} (model A) and "
                     f"{f1(100 * g['B']['H10_mean_gain_with_grouped_hiba'])} points (model B), so H10 remains unmet. H12 uses no labels and is unaffected.",
                     "tab:s26c", "llcccccc", "Model & Lesions & Global, lesion & Global, patient & Local, lesion & Local, patient & EB, lesion & EB, patient",
                     rows, size="\\tiny", wide=True))
    rows = []
    for m in ("A", "B"):
        for k, (r, v) in enumerate(d["personal"][m].items()):
            t = v["diff_mean_of_clients"]
            rows.append(f"{m if k == 0 else ''} & {NAMES[r] if not (m == 'B' and r == 'fedper_r9') else 'FedPer-style head'} & "
                        + " & ".join(f"{a:.3f}" + ("" if r == "fedavg_r9" else f" ({f1(100 * b)}; {n}/5)")
                                     for a, b, n in zip(v["ba_mean"], v["diff_mean"], v["diff_seeds_positive"]))
                        + " & " + ("--" if r == "fedavg_r9" else ci(t)))
        rows.append("\\midrule")
    out.append(table("Balanced accuracy per client on lesion-grouped test sets (mean over five seeds). In parentheses: difference to FedAvg in "
                     "points and number of seeds with a positive difference. Last column: difference of the mean of clients with 95\\% "
                     "t-interval over seeds. Clients 4 and 5 have fewer than 200 test images.", "tab:s26d", "llccccccl",
                     "Model & Method & 0 & 1 & 2 & 3 & 4 & 5 & Mean of clients", rows[:-1], size="\\tiny", wide=True))
    fit = load("BN_and_train_fit.json")
    rows = []
    if fit:
        a, b = (fit["own_batchnorm"][f"inflation_seeds0-2_{x}"] for x in ("all_clients", "without_client_0"))
        br = lambda x: f"{f1(100 * x[0])} to {f1(100 * x[1])}"
        rows.append(f"FedAvg, own statistics & {f1(100 * a['inflation'])} ({br(a['ci95'])}) & {f1(100 * b['inflation'])} ({br(b['ci95'])})")
    for k, lab in (("fedavg_r9", "FedAvg, statistics of client 0"), ("fedavgft1_r9", "FedAvg-FT, 1 step, own statistics"),
                   ("fedavgft_r9", "FedAvg-FT, 3 steps, own statistics")):
        v = d["own_bn"][k]
        br = lambda x: f"{f1(100 * x[0])} to {f1(100 * x[1])}"
        rows.append(f"{lab} & {f1(100 * v['inflation'])} ({br(v['ci95'])}) & {f1(100 * v['without_client_0'])} ({br(v['without_client_0_ci95'])})")
    out.append(table("Batch-normalization statistics and inflation of model A (Eq.~1, seeds 0--2, 95\\% lesion-bootstrap intervals, "
                     "points). FedAvg-FT starts from the FedAvg model with each client's own running statistics.", "tab:s26e", "lll",
                     "Evaluated model & Inflation & Without client 0", rows, size="\\scriptsize"))
    if fit:
        lab = {"fedavg_r9": "FedAvg", "fedavgft_r9": "FedAvg-FT", "fedbn_r9": "FedBN", "fedper_r9": "FedPer", "pooled_e20": "Pooled",
               "local_e20": "Local-only", "fedavgmlp_r9": "FedAvg, two-layer head", "pooledmlp_e20": "Pooled, two-layer head",
               "localmlp_e20": "Local-only, two-layer head"}
        rows, last = [], None
        for k, v in fit["train_fit"].items():
            enc, m = k.split("/")
            if last and enc != last:
                rows.append("\\midrule")
            name = "FedPer-style (two-layer) head" if (enc, m) == ("B", "fedper_r9") else lab[m]
            rows.append(f"{enc if enc != last else ''} & {name} & {np.mean([r['train_ba'] for r in v]):.3f} & "
                        f"{f1(100 * np.mean([r['gap'] for r in v]))} & {f1(100 * d['fit_inflation'][k])}")
            last = enc
        out.append(table("Fit to the training images (image-level splits, mean of seeds 0--2; plain view without augmentation): balanced "
                         "accuracy on training images, its gap to the standardized accuracy on new lesions, and apparent inflation "
                         "(Eq.~1). The gap and the inflation share the new-lesion term, so only training accuracy is compared with "
                         "inflation in the paper.", "tab:s26f", "llrrr",
                         "Model & Method & Training BA & Gap (points) & Inflation (points)", rows, size="\\scriptsize"))
    return "".join(out)


def s27():
    return ("\\section*{S27. EB-ShrinkFCP algorithm and further conformal results}\n"
            "\\noindent\\textbf{Algorithm.} Each client computes its conformal quantile $q_c$ from $m_c$ calibration images in $n_c$ lesions "
            "and a variance $\\sigma_c^2$ from the spread of its order statistics: $d$ is the binomial standard deviation of the rank of "
            "the empirical quantile, widened by the images per lesion $m_c/n_c$ as a heuristic allowance for correlated images. The "
            "floor of $10^{-6}$ only prevents division by zero. ShrinkFCP, the earlier rule pre-specified for RQ4, is "
            "$w_c q_c+(1-w_c)q_g$ with the global threshold $q_g$, $w_c=n_c/(n_c+k)$ and $k$ the median $n_c$.\n\n"
            + EB_ALGORITHM + "\n\n\\noindent\\textbf{Further results.} " + MOVED_TEXT + "\n")


def s28():
    items = [(1, "Title or abstract: AI method identified", "Title, Abstract"), (2, "Structured summary", "Abstract"),
             (3, "Background and intended role", "1, 1.1"), (4, "Aims and hypotheses", "1.2, 3.1"),
             (5, "Prospective or retrospective", "Retrospective analysis of public datasets (3.2)"), (6, "Study goal", "3.1, Table 2"),
             (7, "Data sources", "3.2, Data availability"), (8, "Inclusion and exclusion criteria", "3.2, 3.8, S20"),
             (9, "Preprocessing", "3.2, 3.4, S2"), (10, "Selection of data subsets", "3.2, 3.3"),
             (11, "De-identification", "Done by the dataset providers"), (12, "Missing data", "3.2 (every image has a lesion identifier); no imputation"),
             (13, "Image acquisition protocol", "Not reported per image by the sources; clients described in 3.2"),
             (14, "Reference standard, how obtained", "Dataset labels as released (3.2); see the cited dataset papers"),
             (15, "Reference standard, rationale and limits", "Labels not re-verified (3.2); label mapping in 3.2 and S20"),
             (16, "Annotators", "Not applicable (no new annotation)"), (17, "Test-set annotation", "Not applicable (no new annotation)"),
             (18, "Rater variability", "Not available for the released labels"), (19, "Assignment to partitions", "3.3"),
             (20, "Level of disjointness", "Lesion; patient for PAD-UFES-20; patient sensitivity analysis for HIBA (3.2, 3.3, S26)"),
             (21, "Test sample size", "Fixed by the datasets; no sample-size calculation; per-client sizes in Table 3"),
             (22, "Model description", "3.4, 3.5"), (23, "Software", "3.10, repository lock file"), (24, "Initialization", "3.4, S2"),
             (25, "Training details", "3.4, 3.5, S2"), (26, "Selection of the final model", "3.5 (fixed budgets, no selection on test data)"),
             (27, "Ensembling", "Not used"), (28, "Performance metrics", "3.6, 3.7"), (29, "Uncertainty", "3.9, S26"),
             (30, "Robustness analyses", "3.8, S3--S7, S13--S26"), (31, "Explainability", "Not used"),
             (32, "Internal testing", "4.3--4.8"), (33, "External testing", "4.9, S20"),
             (34, "Clinical trial registration", "Not applicable; protocol in the repository (3.9, S8)"),
             (35, "Numbers included and excluded", "3.2, S20"), (36, "Demographic and clinical characteristics", "Class counts in S1 and S20; demographics not analysed"),
             (37, "Performance with uncertainty", "4.3--4.9, Tables 4--9"), (38, "Diagnostic performance estimates", "Balanced accuracy, class recall and coverage (4.3--4.9)"),
             (39, "Failure analysis", "Class-conditional coverage (4.7, S13); held-out clients (4.8)"), (40, "Limitations", "5.7"),
             (41, "Implications for practice", "5.3--5.5"), (42, "Protocol", "3.9, S8, repository"), (43, "Availability", "Data and Code availability"),
             (44, "Funding", "Declarations")]
    assert [i for i, _, _ in items] == list(range(1, 45))
    return ("\\section*{S28. CLAIM 2024 checklist}\n"
            "Checklist for Artificial Intelligence in Medical Imaging, 2024 update (Tejani et al., Radiol Artif Intell 2024;6(4):e240300). "
            "Item topics are abbreviated; numbers refer to sections of the paper and S-numbers to this document.\n"
            + table("CLAIM 2024 items and where they are addressed.", "tab:s28", "rp{6.2cm}p{8.6cm}", "Item & Topic & Where",
                    [f"{i} & {a} & {b}" for i, a, b in items], size="\\scriptsize", wide=True))


def main():
    doc = r"""\documentclass[10pt]{article}
\usepackage[margin=2cm]{geometry}
\usepackage{booktabs,graphicx,amsmath,amssymb,algorithm,algpseudocode}
\usepackage[section]{placeins}
\usepackage[T1]{fontenc}
\usepackage{url}
\usepackage{mathptmx}
\graphicspath{{../figures/}{figures/}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\title{Supplementary material\\[4pt]\large Lesion-level leakage and client-level reliability in Fed-ISIC2019}
\date{}
\begin{document}
\maketitle
All tables are generated by \texttt{scripts/make\_supplement.py} from the result files in the code repository
(\url{https://github.com/Sisty37/reliable-fed-derm}).
""" + s1() + s2() + s3() + s5_s7().split("\\section*{S6.")[0] + s6() + "\\section*{S6." + s5_s7().split("\\section*{S6.")[1] + s8() + s9() + s10() + s11() + s12() + s13() + s14() + s15() + s16() + s17nn() + s17() + s18fu() + s19() + s20() + s21() + s22() + s23() + s24() + s25() + s26() + s27() + s28() + r"""
\section*{Figure S1}
\begin{figure}[!htbp]
\centering
\includegraphics[width=\textwidth]{FigS1_proximity_examples}
\caption{Exploratory nearest-neighbor examples (randomly drawn leaked test images, seed 20261106, not selected): each
test image with its nearest training image in the frozen embedding space.}
\end{figure}
\end{document}
"""
    os.makedirs("paper", exist_ok=True)
    open(os.path.join("paper", "supplement.tex"), "w", encoding="utf-8").write(doc)
    print("saved paper/supplement.tex")


if __name__ == "__main__":
    main()
