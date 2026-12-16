# Reliable Federated Dermoscopy

Code, data splits, predictions and protocol history for:
**Lesion-level leakage and client-level reliability in Fed-ISIC2019: an audit of federated skin lesion classification**

All commands run from the repository folder (Windows PowerShell shown; Linux/macOS work the same with `/`).

## Environment

    pip install -r requirements.txt          # exact versions: requirements-lock.txt
    python scripts\record_environment.py      # writes results\Environment.json (Python, GPU, SHA-256 checksums)

Data: Fed-ISIC2019 via FLamby (commit edacf54) in `data\fedisic`, PAD-UFES-20 in `data\padufes20`,
PanDerm-Base checkpoint in `..\models\panderm` (not redistributed).

## Workflow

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
| Post hoc analyses | `scripts\run_posthoc_analyses.ps1` (audit, conformal and calibration sensitivity, class-conditional, EB variants, simulation), `nn_matched.py`, `budget_analysis.py`, `followup_analyses.py` | `results\*.json` |
| Tables, figures, supplement | `make_tables.py`, `make_figures.py`, `make_supplement.py`, `build_single.py` | `tables\`, `figures\`, `paper\supplement.tex`, `paper\paper_single.tex` |
| Check | `python scripts\check_runs.py`; `python scripts\verify_numbers.py` | consistency report |

## Main tables and figures

| Item | Input results | Script |
| --- | --- | --- |
| Table 1 (`Table1_dataset.tex`) | `Audit_supplement.json`, `E7_analysis.json` | `make_tables.py` |
| Table 2 (`Table2_scorecard.tex`) | `E1_gate2.json`, `E7_analysis*.json`, `E5/E6_conformal*.json`, `E6_padufes.json`, `E8_sibling_exposure.json`, `Seed_decomposition.json`, `External_E10.json` | `make_tables.py` |
| Table 3 (`Table5_exposure.tex`) | `E8_sibling_exposure.json` | `make_tables.py` |
| Table 4 (`Table3_balanced_accuracy.tex`) | `E7_analysis*.json` | `make_tables.py` |
| Table 5 (`Table4_conformal.tex`) | `E6_conformal_loco*.json`, `Conformal_sensitivity.json` | `make_tables.py` |
| Table 6 (`Table6_external.tex`) | `External_E10.json` | `make_tables.py` |
| Fig. 1 | `splits\split_official.csv`, images | `make_figures.py` |
| Fig. 2 | (study design, no results) | `make_figures.py` |
| Fig. 3 | `E1_gate2*.json` | `make_figures.py` |
| Fig. 4, 5 | `E7_analysis*.json`, `NN_proximity.json` | `make_figures.py` |
| Fig. 6 | `E3_E6_analysis*.json`, `E7_calibration*.json` | `make_figures.py` |
| Fig. 7 | `E6_conformal_loco*.json`, `Faculty_checks.json` | `make_figures.py` |
| Fig. 8 | `E6_padufes.json`, `E3_E6_analysis*.json` | `make_figures.py` |
| Fig. 9 | `External_E10.json` | `make_figures.py` |
| Supplement S1–S25 | all `results\*.json` | `make_supplement.py` |
| Journal (JIIM, Springer) version | `paper\paper_single.tex`, `paper\supplement.tex` | `build_jiim.py`, `build_supplement_jiim.py` → `paper\jiim\` |

## Protocol

`PROTOCOL.md` holds the protocol and its amendment log; git tags `v0.1-protocol` to `v0.13-protocol` and the
pre-run tags (`*-preregistered`, `*-prerun`) mark the states before each batch of runs. Supplementary S8 maps
versions to commits and tags.
