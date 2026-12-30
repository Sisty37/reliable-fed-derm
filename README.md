# Lesion-level leakage and client-level reliability in Fed-ISIC2019

Code, lesion-grouped splits, model predictions and the full protocol history for the manuscript
**"Lesion-level leakage and client-level reliability in Fed-ISIC2019: an audit of federated skin lesion
classification"** (under review).

**In short.** Fed-ISIC2019, a widely used federated skin-lesion benchmark, splits *images* rather
than *lesions* into training and test sets. Many lesions were photographed several times, so views of the same
lesion end up on both sides. We measured how much this inflates accuracy, whether it changes which federated
method looks best, and how reliable calibration and conformal prediction sets are for each client, on held-out
clients and on three external dermoscopy datasets.

<p align="center">
  <img src="docs/figures/Fig1_design_leakage.png" width="900" alt="One lesion, three images: image-level versus lesion-grouped splitting, and the leaked share of each client's test set">
</p>
<p align="center"><sub><b>Fig. 1</b> (a) An image-level split puts two views of one melanoma in training and the third in test;
a lesion-grouped split keeps them together. (b) Share of each client's test images whose lesion is also in training.</sub></p>

## Key findings

| | Finding | Number |
| --- | --- | --- |
| 1 | Leakage is very uneven across the six clients | 0.1% to 93% of each client's test images have a sibling image in training (official split) |
| 2 | Leaky test sets overstate accuracy, with every encoder | FedAvg balanced accuracy **+8.1 points** (95% CI 4.7–11.2) over new lesions; up to 16 points for centralized training |
| 3 | Sibling images in training raise accuracy themselves (lesions with several images) | Randomized sibling exposure: **+9.1 points** (5.5–12.3) on the *same* test images |
| 4 | Leakage can reorder methods | Ranking agreement image-level vs lesion-grouped: Kendall's τb 0.79 (fine-tuned EfficientNet-B0) but **0.05** (frozen PanDerm) |
| 5 | One shared conformal threshold under-covers some clients | Lowest client mean coverage 0.72–0.83 at a 0.90 target |
| 6 | A per-client empirical-Bayes rule (EB-ShrinkFCP) helped on the benchmark but **not** on new data | External test: gain −2.3 and +0.6 points (pre-specified criterion not met) |
| 7 | Thresholds without target labels are unreliable | Coverage 0.58–0.68 at one held-out client; 25 labelled lesions per external dataset brought mean coverage to 0.92–0.93 (0.90–0.91 at HIBA when lesions are drawn by patient) |

<table>
<tr>
<td width="50%"><img src="docs/figures/Fig3_leakage_inflation.png" alt="Apparent leakage inflation per encoder and training regime"><br>
<sub><b>Fig. 3</b> Apparent inflation (full image-level test set minus standardized new-lesion subset) with 95% lesion-bootstrap CI.</sub></td>
<td width="50%"><img src="docs/figures/Fig4_rankings.png" alt="Method rankings on image-level and lesion-grouped test sets"><br>
<sub><b>Fig. 4</b> Method rankings on image-level (left) and lesion-grouped (right) test sets.</sub></td>
</tr>
<tr>
<td><img src="docs/figures/Fig7_conformal.png" alt="Per-client conformal coverage on leave-one-client-out models"><br>
<sub><b>Fig. 7</b> Per-client conformal coverage (mean and 10th percentile) on leave-one-client-out models; developmental evidence.</sub></td>
<td><img src="docs/figures/Fig9_external_sites.png" alt="Conformal coverage on three external dermoscopy datasets"><br>
<sub><b>Fig. 9</b> Coverage on MILK10k, HIBA and Derm7pt by number of labelled lesions from each dataset.</sub></td>
</tr>
</table>

**Recommendation for federated benchmarks:** split by lesion (or patient), report accuracy, calibration and
coverage per client, and confirm new methods on data that were not used to design them.

## Study design

<p align="center">
  <img src="docs/figures/Fig2_framework.png" width="900" alt="Study framework">
</p>

Six Fed-ISIC2019 clients (23,247 dermoscopy images, 11,847 lesions); image-level and lesion-grouped splits;
three encoders (EfficientNet-B0 fine-tuned, the same network frozen, frozen PanDerm-Base); up to eight training
methods (FedAvg, FedProx, SCAFFOLD, FedBN, FedAvg-FT, FedPer, pooled, local-only); stress tests on held-out
clients, PAD-UFES-20 smartphone images and three external dermoscopy datasets. All tests were fixed in a
version-controlled protocol before the corresponding runs, and failed tests are reported.

## Repository layout

```
reliable-fed-derm/
├── LICENSE                MIT License (code only)
├── PROTOCOL.md            protocol v0.1–v0.13 with the full amendment log
├── fedderm/               library: data loading, models, federated training, conformal methods
├── scripts/               every experiment, analysis, table, figure and check (see tables below)
├── splits/                locked split files with SHA-256 checksums (see splits/README.md)
├── runs/                  run logs, metrics and predictions of every model (weights not included)
├── results/               JSON results of every analysis; the paper's numbers come from here
├── tables/                LaTeX tables generated by scripts/make_tables.py
├── figures/               paper figures (PDF) generated by scripts/make_figures.py
├── paper/                 manuscript sources, supplement and the journal (Springer) version in paper/jiim/
├── docs/figures/          PNG copies of the key figures for this README
└── tests/                 integrity tests of the split files
```

## Quick check (no GPU, about a minute)

```
pip install -r requirements.txt          # exact versions: requirements-lock.txt
python -m pytest tests                    # split integrity: no lesion in both train and test, same 23,247 images
python scripts\verify_numbers.py          # recomputes the paper's key numbers, tables and supplement from results\
```

`verify_numbers.py` ends with `ALL NUMBERS MATCH` when every number in the paper text, every table and the
supplement agree with the result files. The copy for double-blind review leaves out `paper/` and the scripts that build
the manuscript files; there the script checks the numbers and the tables only. Commands are shown for Windows PowerShell; on Linux or macOS use `/`.

## Using the lesion-grouped splits in your own work

Each split file in `splits/` has one row per image with the columns `image, center, target, lesion_id, fold`
(`fold` is `train` or `test`; `center` is the Fed-ISIC2019 client 0–5; `target` is the class index in the order
MEL, NV, BCC, AK, BKL, DF, VASC, SCC). For a leakage-free benchmark use `resplit_lesion_seed{0..4}.csv`:

```python
import pandas as pd
split = pd.read_csv("splits/resplit_lesion_seed0.csv")
train, test = split[split.fold == "train"], split[split.fold == "test"]
assert not set(train.lesion_id) & set(test.lesion_id)   # no lesion on both sides
```

The images themselves are not redistributed; obtain Fed-ISIC2019 through FLamby (see Data below).

## Checking your own split for leakage

`scripts/leakage_audit.py` needs only pandas and a table with image, fold, group (patient or lesion) and client columns:

```
python scripts\leakage_audit.py splits\split_official.csv --group lesion_id --client center
```

On the official Fed-ISIC2019 split this prints 92.7, 0.1, 72.5, 49.3, 3.0 and 55.7% for clients 0-5 (65.9% overall).

## Data and models

Fed-ISIC2019 via FLamby (commit `edacf54`) in `data\fedisic`; PAD-UFES-20 in `data\padufes20`; MILK10k, HIBA and
Derm7pt in `data\external\{milk10k,hiba,derm7pt}` (see `scripts\prepare_external.py`); the PanDerm-Base checkpoint in
`..\models\panderm`. None of these is redistributed here: each dataset keeps its own licence (ISIC 2019 and
MILK10k CC-BY-NC, PAD-UFES-20 and HIBA CC-BY, Derm7pt CC-BY-NC-SA), and frozen-encoder embeddings and
PanDerm-derived heads are not shared because of the PanDerm licence. `python scripts\record_environment.py`
writes the Python and GPU versions and the SHA-256 checksums of the checkpoints and metadata files to
`results\Environment.json`.

The code in this repository is released under the MIT License (`LICENSE`). The licence covers the code only, not the
datasets, the encoder checkpoints or the dermoscopy images shown in the figures.

## Full reproduction (GPU)

| Step | Command | Output |
| --- | --- | --- |
| Splits | `python scripts\prepare_fedisic.py`, `scripts\make_e1_splits.py`, `scripts\make_e8_splits.py`, `scripts\hash_splits.py` | `splits\` |
| E0, E1, E2, E7 (model A) | `python scripts\train_fl.py --method <m> --seed <s> --split <csv>`; `scripts\finetune_fedavg.py`; `scripts\run_e7.ps1` | `runs\` |
| Frozen encoders | `python scripts\extract_embeddings.py`; `python scripts\train_linear.py --encoder {effb0,panderm} ...` | `embeddings\`, `runs\` |
| E6 (LOCO, PAD-UFES-20) | `train_fl.py` / `train_linear.py` with `--exclude-center`; `scripts\padufes_predict.py` | `runs\` |
| E8, E9 | `scripts\run_e8_modelA.ps1`, `scripts\run_e8e9_linear.ps1` | `runs\sibexp_*`, `runs\resplit_*` |
| Budget controls (post hoc) | `scripts\run_budget_ft.ps1` | `runs\` |
| E10 new sites (v0.13) | `prepare_external.py --inspect`, `prepare_external.py`, `external_predict.py`, `external_overlap.py`, `external_analysis.py [--keep-flagged]` | `splits\external.csv`, `runs\external\`, `results\External_*.json` |
| E11 seed decomposition (v0.13) | `scripts\run_seed_decomp.ps1`; `seed_decomp_analysis.py` | `runs\resplit_*`, `results\Seed_decomposition.json` |
| E12, E13, model-level LOCO (v0.13) | `labelfree_loco.py`, `bootstrap_validation.py`, `faculty_checks.py` | `results\Labelfree_loco.json`, `Bootstrap_validation.json`, `Faculty_checks.json` |
| Post hoc after external review (S23–S25) | `client_influence.py`, `sim_eb_extended.py`, `scripts\run_equal_epoch.ps1` + `equal_epoch_analysis.py` | `results\Client_influence.json`, `Simulation_extended.json`, `Equal_epoch.json` |
| Gate 2, E2/E7, E3/E6, E5/E6 conformal, E8 | `gate2.py`, `e2_analysis.py`, `e3_e6_analysis.py`, `e5_conformal.py [--loco]`, `padufes_analysis.py`, `e8_analysis.py` | `results\*.json` |
| Post hoc analyses | `audit_supplement.py`, `conformal_sensitivity.py`, `calibration_sensitivity.py`, `sim_leakage_conformal.py`, `nn_proximity.py`, `nn_matched.py`, `budget_analysis.py`, `followup_analyses.py` | `results\*.json` |
| Pre-submission checks (30 Dec 2026, post hoc) | `presubmission_checks.py`; `eval_bn_and_train_fit.py` (needs images, checkpoints and embeddings) | `results\Presubmission_checks.json`, `results\BN_and_train_fit.json` |
| Figures of the JIIM version | `make_figures_jiim.py` | `figures_jiim\` |
| Tables, figures, supplement | `make_tables.py`, `make_figures.py`, `make_supplement.py`, `build_single.py` | `tables\`, `figures\`, `paper\supplement.tex`, `paper\paper_single.tex` |
| Check | `python scripts\check_runs.py`; `python scripts\verify_numbers.py` | consistency report |

## Where each table and figure comes from

| Item | Input results | Script |
| --- | --- | --- |
| Table 3 (`Table1_dataset.tex`) | `Audit_supplement.json`, `E7_analysis.json` | `make_tables.py` |
| Table 4 (`Table2_scorecard.tex`) | `E1_gate2.json`, `E7_analysis*.json`, `E5/E6_conformal*.json`, `E6_padufes.json`, `E8_sibling_exposure.json`, `Seed_decomposition.json`, `External_E10.json` | `make_tables.py` |
| Table 5 (`Table5_exposure.tex`) | `E8_sibling_exposure.json` | `make_tables.py` |
| Table 6 (`Table3_balanced_accuracy.tex`) | `E7_analysis*.json` | `make_tables.py` |
| Table 7 (`Table4_conformal.tex`) | `E6_conformal_loco*.json`, `Conformal_sensitivity.json` | `make_tables.py` |
| Table 8 (`Table6_external.tex`) | `External_E10.json` | `make_tables.py` |
| Fig. 1 | `splits\split_official.csv`, images | `make_figures.py` |
| Fig. 2 | (study design, no results) | `make_figures.py` |
| Fig. 3 | `E1_gate2*.json` | `make_figures.py` |
| Fig. 4, 5 | `E7_analysis*.json`, `NN_proximity.json` | `make_figures.py` |
| Fig. 6 | `E3_E6_analysis*.json`, `E7_calibration*.json` | `make_figures.py` |
| Fig. 7 | `Presubmission_checks.json` (1,000 draws, the run behind Table 7), `Faculty_checks.json` | `make_figures_jiim.py` |
| Fig. 8 | `E6_padufes.json`, `E3_E6_analysis*.json` | `make_figures.py` |
| Fig. 9 | `External_E10.json` | `make_figures.py` |
| Supplement S1–S25 | all `results\*.json` | `make_supplement.py` |
| Journal (JIIM, Springer) version | `paper\paper_single.tex`, `paper\supplement.tex` | `build_jiim.py`, `build_supplement_jiim.py` → `paper\jiim\` |

## Protocol

`PROTOCOL.md` holds the protocol and its amendment log; git tags `v0.1-protocol` to `v0.13-protocol` and the
pre-run tags (`*-preregistered`, `*-prerun`) mark the states before each batch of runs. Supplementary S8 maps
versions to commits and tags.

## Citation

The manuscript is under review; a citation will be added here on publication. Until then, please cite this
repository.
