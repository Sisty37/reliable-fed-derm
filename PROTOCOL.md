# Pre-specified Study Protocol

**Version:** 0.13 (7 December 2026; Section 5d added after all E0–E9 results and a faculty review of the manuscript, before any image, label audit or prediction of the external datasets of Section 5d and before any E11 model was trained, see Section 12). Earlier: 0.12 (7 November 2026; Section 5c added after all E0–E7 results and an external review of the manuscript), 0.11 (3 November 2026; Section 5b, written after E5), 0.10 (30 October 2026). Version 0.1 is locked at git tag `v0.1-protocol` (commit 5ca4821); changes since then are listed in Section 12. Versions 0.1–0.10 were written before any experiment had been run; v0.11 was written after E5 and before any E6 model was trained; v0.12 was written after E0–E7 and before any E8 or E9 model was trained. Each version is time-stamped by its git tag (`v0.1-protocol` … `v0.7-protocol` and `v0.10-protocol`; v0.8 and v0.9 were not committed separately, so their changes are contained in the v0.10 commit and dated in Section 12); tags are pushed to a remote repository (GitHub) so that their dates are held by a third party.
**Study:** Revisiting Federated Skin Lesion Benchmarks: Lesion-Level Leakage, Calibration and Conformal Coverage on Real Centers.

Any change after the tag is recorded in Section 12 with date and reason. Results obtained before a change are kept and reported.

## 1. Research questions

- **RQ1** (mother paper FW1, FW2, FW5): On six real Fed-ISIC2019 centers with a lesion-grouped split, how reliable are federated accuracy, calibration and conformal coverage, overall, per center, for melanoma, on unseen centers, and under a domain shift to smartphone images?
- **RQ2** (prerequisite): Centralized studies show that lesion leakage can inflate dermoscopy metrics, with mixed evidence on its size. How unevenly is leakage distributed across the Fed-ISIC2019 centers, and how much does it change federated method rankings and per-center accuracy, calibration and conformal coverage?
- **RQ3**: Does personalization improve per-center calibration and coverage, or only accuracy? Does the qualitative conclusion of FENDA-FL (personalized methods under-perform on Fed-ISIC2019) hold under a lesion-grouped split?
  - **H3b:** local and personalized models gain most from leakage, because a leaked lesion's sibling images sit in the same center (92.7% of center 0's test images are leaked). Operationalized with the primary measure computed per method and per center: inflation(m, c) = balanced accuracy of method m on center c's image-level test set minus its reweighted balanced accuracy on center c's new-lesion subset. Tested in **centers 0, 2 and 3**, the centers with substantial leakage and enough new-lesion test images (182, 185 and 229 in the official split; similar in the re-splits): H3b is supported if the mean inflation of local-only, FedAvg-FT, FedBN and FedPer exceeds that of FedAvg, averaged over these three centers with weights proportional to their new-lesion counts, with the bootstrap interval of the difference above zero. **Dose-response (secondary):** across all six centers, the per-center inflation of each method is related to the center's leakage rate (0.1% to 92.7%) by a weighted least-squares slope with a lesion-bootstrap interval; centers 1, 4 and 5 (little leakage or few images) anchor the low end.
- **RQ4 (method):** Does shrinking each center's conformal threshold toward the federated global threshold, in proportion to how little calibration data the center has, make coverage in small centers less variable (fewer calibration draws with low coverage) without inflating prediction sets?

## 2. Data

- Fed-ISIC2019 from FLamby (commit edacf54), 23,247 images, 6 centers, 8 classes; images resized and colour-normalized with FLamby's scripts.
- Lesion IDs from the HAM10000 metadata and `ISIC_2019_Training_Metadata.csv`. **Check before E0** (`scripts/check_lesion_ids.py`): per center, images per lesion and the number of IDs that equal the image name. For any center whose IDs are per-image placeholders, the leakage rate is reported as a lower bound and that center is excluded from per-center leakage claims. **Result (27 Oct 2026):** no placeholder IDs in any center (0 of 23,247 IDs equal the image name); 11,847 lesions in total. Images per lesion: center 0 (BCN) 3.47, center 1 (Vidir Molemax) 1.00, center 2 1.98, center 3 1.46, center 4 (MSK) 1.02 (15 lesions with 2+ images), center 5 1.58. The low leakage of centers 1 (0.1%) and 4 (3.0%) therefore reflects genuinely few repeat images per lesion, not missing IDs. Same-lesion images recorded under different IDs cannot be excluded; the perceptual-hash and embedding check addresses this. **ID provenance:** center 0 IDs are `BCN_*` and center 4 IDs `MSK*` (both from `ISIC_2019_Training_Metadata.csv`); centers 1, 2, 3 and 5 are `HAM_*` from the HAM10000 metadata; no ID was missing, so the `IMG_` fallback in `audit_fedisic_leakage.py` was never used. **HAM10000 cross-check:** centers 1, 2, 3 and 5 contain 10,015 images and 7,470 unique lesions (11,847 − 3,576 BCN − 801 MSK), exactly the published HAM10000 counts. **MSK check (done, 27 Oct 2026):** for center 4, 0.0% of lesion IDs carry the same number as their image (e.g. image ISIC_0012669 → lesion MSK4_0011183), and the 819 images map to 801 lesion IDs; the IDs are therefore an independent lesion numbering, not per-image placeholders, and center 4's 3.0% leakage is taken at face value.
- PAD-UFES-20 is a **domain-shift stress test** (smartphone clinical images, not dermoscopy, not an unseen center). Six of the eight classes are shared (MEL, NV, BCC, AK, SCC, BKL; SEK→BKL, ACK→AK). Model probabilities are restricted to these six classes and renormalized. Patient-grouped use only.
- **Pretraining overlap:** model B (PanDerm) was pretrained on about 2.1 million skin images including ISIC 2024 tiles; ISIC 2019, HAM10000, BCN20000 and PAD-UFES-20 are not listed among its pretraining sources. "Not listed" is not the same as "not seen": before E1 we check the PanDerm supplementary material and ask the authors. If ISIC 2019 or HAM10000 images were used, model B is reported as possibly contaminated and analysis 2f relies on the model A contrast only. Models pretrained on PAD-UFES-20 (e.g. MedSigLIP) are excluded.

## 3. Splits (files in `splits/`, checksums in `splits/SHA256SUMS.txt`)

| Name | Definition | Use |
| --- | --- | --- |
| official | FLamby fixed split (image-level, stratified by center) | **E0:** reproduce published results |
| resplit_image_seed{0–4} | 20% test per center, image-level, stratified by class | Leaky condition |
| resplit_lesion_seed{0–4} | 20% test per center, lesion-grouped, class quotas; cross-center lesions kept in train | Clean condition |

- **Validation:** within each training set, 10% of lesions are held out **lesion-grouped in both conditions**; they are used for temperature scaling and, where needed, checkpoint choice. (A leaky-validation variant was considered and dropped: an image-level validation set must be removed from training, which changes the training set and needs retraining. Leaky calibration is already captured, because the conformal calibration half of the image-level test set shares lesions with training.)
- **Conformal calibration/evaluation:** within each test set, halves are drawn by lesion, repeated 100 times.
- **New-lesion subset:** for models trained on image-level splits, test images whose lesion does not appear in training. Balanced accuracy is the mean of per-class recalls, so the class mix itself does not matter; what matters is the center mix within each class. **Reweighting:** for each class, recall on the new-lesion subset is the weighted mean of per-center recalls, with weights equal to each center's share of that class in the full image-level test set (renormalized over centers that have new-lesion images of that class). A class with fewer than 5 new-lesion images (pooled over centers) is dropped from **both** terms of the inflation. **Remaining threat:** new-lesion images are mostly single-image lesions, which may differ from multi-image lesions even after reweighting (e.g. in difficulty or follow-up status); this is stated as a limitation. **Sensitivity check:** the between-condition difference (balanced accuracy of the image-level model on its own test set minus that of the lesion-grouped model on its own test set) is reported alongside, and we state whether both point the same way.
- **Per-center version (H3b, analysis 2e):** inflation is computed within one center, with no center reweighting; a class with fewer than 5 new-lesion images in that center is dropped from both terms.

## 4. Models and training

| Setting | Value |
| --- | --- |
| Model A (main, anchor) | EfficientNet-B0, ImageNet pretrained, full fine-tuning (comparable with published Fed-ISIC2019 results) |
| Model A-frozen (control for 2f) | Same EfficientNet-B0 and ImageNet weights, frozen; federated linear head. To keep augmentation comparable, training embeddings are computed for 5 augmented views per image with FLamby's training transforms; validation and test use the plain view. Remaining differences from model A besides the regime: a fixed set of 5 views instead of fresh augmentation each step, and a linear head instead of the full network |
| Model B (main, foundation model) | PanDerm-Base (ViT-B/16, dermatology foundation model, CC-BY-NC-ND), frozen; embeddings as for A-frozen (5 augmented views for training); federated linear head |
| Linear heads (A-frozen, B) | SGD lr 0.01, batch 64, same rounds and local updates as model A. **Convergence check** on training loss only: if the pooled training loss falls by more than 1% over the last round, local updates per round are doubled and the run repeated. The check is run **once per model (A-frozen, B)** on the lesion-grouped split, seed 0, FedAvg; the resulting number of local updates is then fixed and used unchanged for every split type, seed and method of that model |
| Model C (ablation only, if time) | DINOv3 ConvNeXt-Tiny, full fine-tuning; E1 and E2 (FedAvg, FedProx, FedAvg-FT), 3 seeds. FedBN not applicable (LayerNorm) |
| Loss | Weighted focal loss, γ = 2, FLamby class weights |
| Federated optimizer | SGD, lr 0.01, batch 64, 100 local updates per round, 9 rounds |
| FedProx μ | 0.001 |
| SCAFFOLD | SGD lr 0.01, server lr 1.0 |
| Fine-tuning (FedAvg-FT) | 3 local steps |
| Pooled (centralized) | Adam, lr 5e-4, batch 64, 20 epochs |
| Local-only | Same as pooled, per center |
| Initialization | ImageNet only; no warm start from pooled models |
| Rounds | 9 (FLamby). **27 rounds** for model A FedAvg is part of E1, because under-trained models may memorize less and understate leakage |
| Seeds | 5 (E2, E7), 3 (E0, E0b, E1, E4, E6) |

**FLamby settings verified** against `flamby/datasets/fed_isic2019/common.py` and `flamby/config_isic2019.json` (commit edacf54): batch 64, pooled Adam lr 5e-4 for 20 epochs, `get_nb_max_rounds(100)` = 9; FedAvg, FedProx (μ 0.001), SCAFFOLD (server lr 1.0) and FedAvg-FT (3 steps) with SGD lr 0.01. No hyperparameter is tuned on any test set.

## 5. Calibration and conformal prediction

- Temperature scaling per client on its validation lesions; global temperature = sample-weighted mean.
- Split conformal with LAC and APS scores; target coverage 90% (main), also 80% and 95%.
- Aggregation: global (pooled scores), client-wise (each center's own quantile), sample-weighted quantile; baselines FCP (Lu et al., 2023) and personalized FCP (Min et al., 2025).
- **Proposed: shrinkage federated conformal calibration (ShrinkFCP, RQ4).** For center c, let m_c be the number of calibration **images** (scores are per image) and n_c the number of calibration **lesions**. q_c is the center's own conformal quantile at level ⌈(m_c+1)(1−α)⌉/m_c and q_g the global quantile obtained federatedly (each client shares a 1,000-bin histogram of its scores, as in FCP-style aggregation; no raw scores leave the client). The threshold is q̂_c = w_c·q_c + (1 − w_c)·q_g with w_c = n_c/(n_c + k), using **lesions** (n_c), the unit of independence; in center 0 m_c is about 3.5 times n_c. k = 0 gives client-wise and k → ∞ gives global calibration. **Primary k is a fixed rule: k = the median over centers of n_c** (calibration lesions per center, about 162 in the lesion-grouped splits, giving center 5 a weight of about 0.15), so that a center of median size gets weight 0.5; it needs no tuning and is not affected by noise in small validation sets. **Sensitivity:** a data-driven k chosen from {0, 10, 25, 50, 100, 200, 500, ∞} on validation lesions (each center's validation lesions split 50/50 into calibration and evaluation by lesion, 100 repeats, objective = the primary RQ4 metric below) and the full curve of the primary metric over the k grid are reported; center 5 has only about 35 validation lesions, so the data-driven k is treated as indicative. Shrinkage does not carry a finite-sample coverage guarantee per center; this is stated and coverage is assessed empirically.
- **RQ4 metric:** client-wise calibration already gives each center about 90% coverage on average, so the problem in small centers is variance, not mean shortfall. For each center, the **10th percentile of coverage over the 100 calibration/evaluation splits** (lower-tail coverage) and **P(coverage < 0.85)** are computed. Primary: the worst-center lower-tail coverage, min over centers of the 10th percentile.
- **Noise floor:** in center 5 the calibration half has about 28 lesions (about 44 images) and the evaluation half about 44 images, so even perfectly calibrated methods vary by about 4 points from each half (about 6 points together), and the worst-center 10th percentile is expected near 0.82 for any method. Absolute lower-tail coverage is therefore not read as failure; RQ4 rests on the paired gain between methods on the same splits.
- **Interval for the gain:** lesion-wise cluster bootstrap of the test set (2,000 replicates); within each replicate, 20 calibration/evaluation splits are redrawn and shared by all methods, so the gain is paired.
- **Success criterion (RQ4, fixed now):** for **each** of the lesion-grouped models A and B separately, at α = 0.1, ShrinkFCP raises the worst-center lower-tail coverage by at least 2 points compared with the **reference**, defined as whichever of global and client-wise calibration has the higher worst-center lower-tail coverage, with the lesion-bootstrap interval of the gain above zero; and (i) mean set size (equal weight per center) is no more than 10% larger than the reference's, and (ii) no center's mean coverage falls below 0.89. FCP and personalized FCP are reported as comparisons. If the criterion is not met, the result is reported as negative.
- PAD-UFES-20: (i) transfer, using the Fed-ISIC2019 lesion-grouped calibration scores restricted to the six shared classes; (ii) recalibrated on 50% of PAD-UFES-20 patients and evaluated on the other 50%, repeated 100 times.

## 5b. Amendment v0.11 (3 November 2026): bias-aware shrinkage, tested on held-out models

**Why.** E5/E5b (run 3 November 2026 on the lesion-grouped FedAvg models, seeds 0–4) answered RQ4
negatively for both models (`results/E5_summary.md`). The assumption behind ShrinkFCP, that small
centers mainly suffer from variance, did not hold: one shared threshold leaves some centers short of
nominal coverage on average (between-center shift), so shrinking toward the pooled threshold imports
that bias. This amendment specifies, before any E6 model exists, one new method derived from that
finding and the test it must pass. ShrinkFCP and its RQ4 result stay as they are.

**EB-ShrinkFCP (empirical-Bayes shrinkage).** For each calibration draw and α:
1. Each client c computes, on its own calibration half, q_c (level ⌈(m_c+1)(1−α)⌉/m_c, threshold 1
   if above 1) and an estimate of its sampling variance. With p = the level, d = ⌈√(m_c·p(1−p)·D_c)⌉
   and design effect D_c = m_c/n_c (images per calibration lesion), σ_c = (s₍ᵣ₊d₎ − s₍ᵣ₋d₎)/2, where
   s₍ᵢ₎ are the client's sorted calibration scores, r is the rank used for q_c, ranks are clipped to
   [1, m_c], and an upper rank above m_c counts as score 1. The client shares q_c and σ_c² only.
2. The server computes precision weights v_c = 1/max(σ_c², 10⁻⁶), the weighted mean
   q̄ = Σ v_c q_c / Σ v_c, Q = Σ v_c (q_c − q̄)² and the DerSimonian–Laird between-center variance
   τ² = max(0, (Q − (K − 1)) / (Σ v_c − Σ v_c² / Σ v_c)).
3. Threshold q̂_c = w_c q_c + (1 − w_c) q̄ with w_c = τ²/(τ² + σ_c²) (w_c = 0 if τ² = 0).
No tuning constant; when centers differ much more than their sampling noise, w_c → 1 (client-wise);
when they do not, the noisy centers borrow from the others.

**Test (fixed now).** Held-out data: the leave-one-center-out models of E6 (lesion-grouped, FedAvg,
9 rounds; 6 held-out centers × seeds 0–2; models A and B), whose predictions do not exist yet. For
each E6 model, conformal calibration is run over all 6 centers (the held-out center calibrates on
its own test lesions, like every other center) exactly as in Section 5 (lesion halves, 100 splits,
LAC, α = 0.1). Primary metric per model: worst-center lower-tail coverage; averaged over the 18 models.
Reference: global or client-wise, whichever is higher. **Success**, for each of models A and B: gain
≥ 2 points over the reference with the lesion-bootstrap interval above zero (2,000 replicates,
20 splits each, all 18 models resampled and averaged inside each replicate), mean set size (equal
weight per center) ≤ 1.10 × the reference's, and every center's mean coverage ≥ 0.89. ShrinkFCP is
evaluated on the same models. Results of EB-ShrinkFCP on the E5 models are reported as post hoc.
If the criterion is not met, the result is reported as negative.

## 5c. Amendment v0.12 (7 November 2026): randomized sibling exposure (E8) and capacity-matched heads (E9)

**Why.** The primary leakage outcome (Gate 2) compares one model's accuracy on all test images with
its accuracy on the new-lesion subset. That contrast is observational: leaked and new lesions can
differ in class mix, multiplicity and difficulty, so it measures apparent optimism, not the causal
effect of having a sibling image in training. An external review of the manuscript (6 November 2026)
asked for a controlled intervention. Separately, model B's FedPer-style head has two layers while the
other model-B heads are linear, so its rank change mixes personalization with head capacity. This
amendment is written after all E0–E7 results and before any E8 or E9 model is trained. The optional
experiments E4 (balancing applied to all splits) and E8 of v0.10 (model C, calibration-set size) were
not run; the identifiers E8 and E9 are reused here for the new experiments.

**E8 design (randomized crossover on fixed test images).** Lesion-grouped re-splits with validation
fold, seeds 0–2 (`scripts/make_e8_splits.py`). Target lesions: test lesions with ≥ 2 test images; one
randomly drawn image per target lesion is its fixed target image, the others are its siblings.
Target lesions are randomized to two groups, stratified by center × class and paired by sibling count.
Arm 1 adds the siblings of group 1 to training (same center) and removes those of group 2; arm 2 does
the reverse. Everything else (other training images, validation, target and other test images) is
identical, and the two arms differ by < 0.2% in training size. Each target image is thus predicted once
exposed and once unexposed by models with the same recipe and seed. Models: model A FedAvg (9 rounds),
FedPer, pooled and local-only; model A-frozen FedAvg, pooled and local-only; model B FedAvg, FedPer,
pooled and local-only; recipes unchanged from Section 4 and E7.

**E8 analysis (`scripts/e8_analysis.py`).** Exposure effect = metric on target images when exposed
minus when unexposed (balanced accuracy over classes with ≥ 5 target images; also accuracy, melanoma
recall, NLL, Brier), seeds averaged; per center for centers with ≥ 50 target lesions in every seed;
differences in effect between methods of the same encoder. Intervals: 2,000 paired bootstrap replicates
over target lesions. Sanity check: BA on non-target test images, arm 1 minus arm 2 (expected ≈ 0).
**Primary test (fixed now):** model A FedAvg; sibling exposure causes evaluation optimism if the BA
effect is ≥ 2 points with the 95% interval above zero. All other E8 results are secondary and
descriptive. The effect applies to lesions with several images; it is not an estimate for single-image
lesions.

**E9 (descriptive).** Model B with two-layer heads (Linear(768,256)–ReLU–Linear(256,8), PyTorch default
initialization) for FedAvg, pooled and local-only (`train_linear.py --head mlp`), same optimizers, rounds
and U as the FedPer-style head, both split types, seeds 0–4. Reported: balanced accuracy, inflation and
rank next to the FedPer-style head (`e2_analysis.py --final --e9`). H3b and its groups are unchanged.

**Post hoc sensitivity analyses on existing predictions (no new training).** Listed in Section 12 as
deviations of 7 November 2026; all are labelled post hoc in the manuscript.

## 5d. Amendment v0.13 (7 December 2026): independent confirmation, seed decomposition and label-free transfer

**Why.** A faculty review of the manuscript (7 December 2026) raised three points. (1) In every
experiment the split seed equals the training seed, so split-to-split and training-to-training
variation cannot be separated. (2) The corrected conformal interval for the EB-ShrinkFCP gain
(model A, +3.1 points, interval [3.4, 8.6]) does not contain its own point estimate; the bootstrap is
biased for the worst-client 10th percentile, was not validated, and the earlier bootstrap was
defective, so the main conformal claim has no trustworthy interval. (3) Test pools are reused:
EB-ShrinkFCP was designed after ShrinkFCP failed on the same data; the leave-one-center-out (LOCO)
models of the 5b test are scored on the same test lesions; and the held-out center calibrates on its
own labels, so it is not unseen. This amendment answers each point with new data or new runs.
It is written after all E0–E9 results and **before** any image, label audit or model prediction of
the three external datasets below and before any E11 model is trained; it is time-stamped by the git
tag `v0.13-protocol`. Sections 5, 5b and 5c and their outcomes are unchanged; the 5b test on Fed-ISIC2019
is relabelled in the manuscript as **developmental** (the data that motivated the method were reused),
and E10 below is the **confirmatory** test of EB-ShrinkFCP.

### E10. Independent confirmation on new dermoscopy sites (answers points 2 and 3)

**Data (never used in this study before this amendment).** Dermoscopic images only.
- **MILK10k** (ISIC Archive, DOI 10.34970/648456, CC-BY-NC; 5,240 lesions, one dermoscopic image per
  lesion, collected at five institutions).
- **HIBA** (Hospital Italiano de Buenos Aires Skin Lesions, ISIC Archive, DOI 10.34970/559884, CC-BY;
  dermoscopic images, lesion and patient IDs).
- **Derm7pt** (Kawahara et al., 2019; 1,011 cases, one dermoscopic image per case, CC-BY-NC-SA).
- **Pretraining overlap:** none of the three is listed among PanDerm's pretraining sources; PanDerm was
  pretrained on data from 11 institutions, and MILK10k comes from institutions represented among the
  PanDerm authors, so for model B unseen images cannot be guaranteed (stated as a limitation; model A,
  pretrained on ImageNet only, is unaffected).

**Sites.** Each dataset is one site. If the MILK10k metadata carries a per-image institution field,
each institution with at least 150 mapped lesions is its own site and the rest are pooled into one
site; this is decided from the metadata before any prediction. PAD-UFES-20 (smartphone images) is not
part of E10.

**Labels.** Mapped to the eight Fed-ISIC2019 classes by fixed rules on the most specific diagnosis text
(MILK10k: its own 11 broad categories): melanoma → MEL (metastases excluded); melanocytic nevus of any
type → NV; basal cell carcinoma → BCC; actinic keratosis, Bowen disease / intraepidermal carcinoma /
squamous cell carcinoma in situ → AK (as in the HAM10000 "akiec" class that Fed-ISIC2019 labels AK);
invasive squamous cell carcinoma and keratoacanthoma → SCC; seborrheic keratosis, solar lentigo,
lichen-planus-like keratosis → BKL; dermatofibroma → DF; haemangioma, angioma, angiokeratoma, pyogenic
granuloma, haemorrhage and other vascular lesions → VASC. Everything else (e.g. inflammatory, other
benign or malignant, collision tumours, Derm7pt "lentigo", "melanosis", "miscellaneous") is excluded.
`scripts/prepare_external.py --inspect` prints the full diagnosis-to-class table; it is checked and
committed before `external_predict.py` is run. Probabilities over all eight classes are used (no
restriction).

**Overlap with Fed-ISIC2019 (exclusions fixed now).** (i) MILK10k lesions whose earlier ISIC image
identifier is one of the 23,247 Fed-ISIC2019 images. (ii) Near-duplicates: PanDerm-Base plain-view
embeddings, centred with the Fed-ISIC2019 mean and L2-normalized; the threshold T is the 5th percentile,
over all Fed-ISIC2019 images whose lesion has at least two images, of the cosine similarity to the most
similar other image of the same lesion (computed on Fed-ISIC2019 only). An external lesion is excluded if
any of its images has similarity ≥ T to any Fed-ISIC2019 image. Counts are reported; a sensitivity
analysis keeps them.

**Models.** The lesion-grouped FedAvg models A and B (9 rounds, seeds 0–4) trained on all six
Fed-ISIC2019 centers, unchanged; global temperature from Fed-ISIC2019 validation lesions (as in E5).
No model is trained, fine-tuned or tuned on any external dataset.

**Conformal setting.** LAC, α = 0.1 (primary); APS and α = 0.05, 0.2 secondary. The federation is the six
Fed-ISIC2019 centers (calibration scores = each center's full lesion-grouped test set of the same seed)
plus the new site, which has a **labelled calibration budget of n lesions** drawn at random (all images of
a drawn lesion); coverage and mean set size are measured on all images of the site's remaining lesions.
n ∈ {0, 25, 50, 100, 200} (n = 50 primary; a budget is skipped if it exceeds half of the site's lesions);
500 random draws per site × model × seed × n. Methods for the new site:
- **global:** pooled federated quantile over the six source centers and the new site's n lesions
  (histogram, as in Section 5);
- **local:** the site's own conformal quantile from its n lesions (client-wise);
- **EB-ShrinkFCP:** exactly as specified in Section 5b, with the seven clients; the threshold of the new
  site is used;
- **label-free (n = 0):** (a) source-pooled quantile; (b) the EB prior mean q̄ of the six source centers;
  (c) label-shift-weighted conformal (Podkopaev and Ramdas, 2021) with the site's class prior estimated
  from its unlabelled predictions by maximum-likelihood label-shift estimation (EM of Saerens et al.,
  2002; 1,000 iterations or change < 10⁻⁸), weights π̂_site(y)/π_source(y), test-point weight
  max_y of the weights.

**Per-unit statistics.** For each site × model × seed × n × method: mean coverage, 10th percentile of
coverage over the 500 draws (q10), P(coverage < 0.85) and mean set size; seeds are averaged within a site.

**Confirmatory test H10 (fixed now), for each of models A and B separately**, at n = 50, α = 0.1, LAC.
Reference = whichever of global and local has the higher seed-averaged q10 at that site. EB-ShrinkFCP is
**confirmed** for a model if all four hold: (i) the q10 gain over the reference is > 0 at **every** site;
(ii) the mean gain over sites is ≥ 2 points; (iii) at every site EB's mean set size ≤ 1.10 × the
reference's; (iv) at every site EB's mean coverage ≥ 0.89. Otherwise the result is reported as **not
confirmed**. The decision uses replication over independent sites, not a bootstrap interval. Each site's
estimate is reported with its seed range and, only if E13 validates it, a lesion-bootstrap interval.

**H12 (label-free transfer to unseen sites, fixed now).** For each label-free method (n = 0), transfer is
reported as **failing** at a site if the seed-averaged coverage is below 0.85. All sites, both models
and all three label-free methods are reported. The budget curve (n = 0 to 200) shows how many labelled
lesions a new site needs before each method reaches mean coverage ≥ 0.89 and q10 ≥ 0.85.

### E11. Seed decomposition (answers point 1)

Split seeds 0–2 × training seeds 0–2, both split types (image-level and lesion-grouped, with validation
fold), FedAvg 9 rounds, models A (`train_fl.py`), A-frozen and B (`train_linear.py`); the diagonal runs
exist, the 6 off-diagonal runs per split type and model are new (12 GPU runs for model A). Recipes are
unchanged. Outcomes per run: (a) Gate 2 inflation of the image-level model (definition of Section 10,
point estimate); (b) balanced accuracy of the lesion-grouped model on its own test set; (c) the
between-condition difference; (d) for the lesion-grouped models, the worst-center q10 gain of
EB-ShrinkFCP over client-wise calibration (Section 5 setting, 1,000 draws) and the global-temperature
ECE. Analysis: two-way ANOVA without replication per outcome; variance components for split seed,
training seed and residual (negative estimates set to 0); mean with a t-interval over the three split
seeds (each averaged over training seeds; 2 degrees of freedom, conservative). **Robustness rule (fixed
now):** the Gate 2 conclusion is robust to the split seed if the inflation is ≥ 2 points in all nine
split × training combinations for model A. Outcome (d) is exploratory (Fed-ISIC2019 data reused).

### E12. Label-free transfer on the LOCO models (exploratory, Fed-ISIC2019 reused)

For each LOCO model, the held-out center is treated as having no labels: temperature from the source
centers' validation lesions, and the three label-free thresholds of E10 from the source centers' test
scores; coverage on all test images of the held-out center. This is labelled exploratory because these
test pools were used before; E10 is the confirmatory counterpart on new data.

### E13. Validity of the conformal intervals (answers point 2)

Bootstrap intervals for the worst-center q10 are not used for any decision in the manuscript. Their
behaviour is checked by subsampling: for the six LOCO pools of seed 0 (one per held-out center) and each encoder, a random
half of each center's test lesions is drawn without replacement (200 times); on each half the
identity-preserving lesion bootstrap (100 replicates × 50 draws) gives a 95% percentile interval for the
EB minus client-wise gain, and the estimand is the mean gain over 1,000 random halves (each with
100 draws). Reported: bias of the bootstrap mean, and the share of intervals that contain the estimand.
A bootstrap interval is shown in the manuscript only if this share is ≥ 0.90; otherwise model-level
(E5/E6) and site-level (E10) replication summaries are shown instead.

## 6. Experiments

| ID | Content | Runs (model A; models A-frozen and B take minutes each) | RQ |
| --- | --- | --- | --- |
| E0 | **Official-split reproduction:** model A FedAvg, FedProx, SCAFFOLD, pooled; compared with FLamby and FENDA-FL published balanced accuracy | 12 | Anchor check |
| E0b | **Mother paper's data pipelines** on HAM10000 (centers 1, 2, 3, 5; 10,015 images, 7,470 lesions), three label-skewed clients (the mother paper, p. 298, does not state how they were built; we use a Dirichlet α = 0.5 class partition), model A FedAvg. Three arms: **(a) as described in the text:** 60/20/20 split by lesion (p. 293), class balancing of the training set only (p. 294); **(b) as implied by the tables:** balancing of the whole dataset to the Table 3 targets (22,520 images, flips and 90° rotations; the Table 3 original counts sum to 9,993, close to the full dataset) followed by an image-level stratified split **70/15/15** (test share 15% from Table 9; the validation share is our assumption), because the Table 9 test supports equal 15% of the Table 3 targets for every class (e.g. 501 of 3,342 dermatofibroma, while HAM10000 has 115 dermatofibroma images); **(c) image-level stratified 60/20/20 with training-set balancing exactly as in (a)**, so that (a) and (c) differ only in lesion grouping. **Leakage metric per arm:** the share of test images whose lesion also appears in training, and the share whose source image (before augmentation copies) also appears in training; copies are tracked by source-image ID. Arm (b) reproduces a data pipeline consistent with the published tables, not the authors' code, which is not available; results are reported as properties of the pipelines. FedHybridXAI's model is not re-run (the paper gives no code link; XAI is outside this study's scope) | 9 | RQ2, link to mother paper |
| E1 | FedAvg + pooled; image-level vs lesion-grouped; models A, A-frozen, B; plus model A FedAvg at 27 rounds | 12 + 6 (27 rounds) | RQ2, Gate 2 |
| E2 | FedAvg, FedProx, FedBN (A only), SCAFFOLD, FedAvg-FT, pooled, local-only; both split types; models A and B | 70 | RQ2 |
| E3 | Softmax, MC-Dropout (20 passes), one 5-member deep ensemble per condition (from the 5 seeds; its uncertainty comes from the lesion bootstrap only), conformal; on E2 models | post hoc | RQ2, RQ1 |
| E4 | Balancing/augmentation applied to training only vs to all splits | 6 | RQ2 |
| E5 | Conformal aggregation strategies on lesion-grouped models A and B | post hoc | RQ1 |
| E5b | **ShrinkFCP** vs global, client-wise, FCP, personalized FCP on lesion-grouped models A and B; α = 0.05, 0.1, 0.2; primary k = median n_c, data-driven k and the full k curve as sensitivity; also on leave-one-center-out (E6) models | post hoc | RQ4 |
| E6 | Leave-one-center-out (lesion-grouped models); PAD-UFES-20 stress test | 18 | RQ1 |
| E7 | Personalization vs global (A: FedBN, FedAvg-FT, FedPer; B: FedAvg-FT from the global linear head (3 local steps) and a FedPer-style two-layer head with a federated hidden layer of 256 units and client-specific output layers, because a client-specific linear head on a frozen encoder would equal local-only training; personalized FCP): accuracy, ECE, coverage per center; subgroups; both split types; H3b | 10 (FedPer) + E2 | RQ3 |
| E8 | Model C if time; calibration-set size | about 12 | Ablation |

Model A total: about 143 run slots; the 12 E1 runs at 9 rounds (FedAvg and pooled, seeds 0–2) are reused in E2, so about 131 trainings are new. All checkpoints are kept, because E3, E5, E5b and E6 are post hoc. **Frozen encoders:** about 140,000 forward passes per encoder (5 augmented views plus 1 plain view of 23,247 images, plus PAD-UFES-20), so about 280,000 for EfficientNet-B0 and PanDerm-Base together; with JPEG decoding and augmentation on a laptop CPU this takes roughly 1–3 hours, and the embeddings, stored in fp16, need about 0.6 GB of disk (about 1.1 GB in fp32).

**Analysis 2f (RQ2):** does the inflation depend on the adaptation regime? **Primary contrast:** model A (full fine-tuning) vs model A-frozen (same architecture and pretraining). **Secondary:** model B, which also differs in architecture and pretraining data, so a difference there is not attributed to memorization alone.

## 7. Metrics

- Balanced accuracy (as FLamby), macro-F1, AUROC, melanoma recall; ECE (15 equal-width bins), class-wise ECE, Brier score; coverage (marginal, per center, per class, per subgroup), average set size, singleton rate, rate of sets containing both melanoma and nevus; Kendall's τ between method rankings.
- **Absent classes:** per-center balanced accuracy, macro-F1 and macro-AUROC are averaged over the classes present in that center's test set; the class list per center is reported.
- **Small centers:** ECE for centers with fewer than 200 test images (centers 4 and 5) is reported with its bootstrap interval and flagged as imprecise.

## 8. Reporting rules from the sample-size analysis

- Per-center coverage is reported for all six centers with 95% intervals.
- Melanoma coverage is reported pooled and for center 0; **centers 2, 3 and 4 are labelled indicative**; centers 1 and 5 (4 and 9 melanoma test images in the official split) are not reported per center.
- Class-conditional results are reported only for classes present in a center's test set.

## 9. Statistics

- **Intervals:** 95% intervals by lesion-wise cluster bootstrap (2,000 resamples of test lesions). For a contrast within the same model and test set (e.g. reported vs new-lesion performance), the same resampled lesions are used for both terms; seeds are averaged inside each bootstrap replicate. **Limitation:** these intervals reflect test-set sampling only, not variation between training runs; the seed-to-seed range is reported next to every interval.
- **No signed-rank tests on seeds:** with 5 paired seeds the smallest two-sided Wilcoxon p-value is 2/32 = 0.0625 (0.25 with 3 seeds), so seed-level tests cannot reach 0.05. Decisions use effect sizes with bootstrap intervals; seed-to-seed spread is reported descriptively.
- **Primary outcome (one):** see Gate 2. All other comparisons are secondary, reported as effect sizes with intervals, without significance claims.
- **Rankings:** Kendall's τ between the method rankings of the two split types is compared with a **noise floor**, the τ between rankings from different seeds within the same split type; τ intervals by bootstrap over lesions.
- **Meaningful difference (fixed now):** at least 2 percentage points, with the 95% interval excluding zero.

## 10. Decision gates

- **Gate 1 (after E0):** reference value = FENDA-FL's FedAvg global-model balanced accuracy on the Fed-ISIC2019 test set, **0.657** (EfficientNet-B0, FLamby split). Gate 1 passes if model A FedAvg on the official split (mean of 3 seeds, pooled test set, balanced accuracy) is within ±5 points of 0.657. FLamby's own published FedAvg value is recorded next to it before E0. If Gate 1 fails, the pipeline is debugged before E1.
- **Gate 2 (after E1), primary outcome:** inflation of model A FedAvg (9 rounds) = balanced accuracy on its own image-level test set minus reweighted balanced accuracy on the new-lesion subset of the same test set, same model; interval as in Section 9. If the inflation is at least 2 points with the interval above zero, RQ2 is the headline. Otherwise the headline is RQ1 and RQ2 is reported as a small or null effect with its interval. Melanoma recall, coverage, ECE, the between-condition difference and the 27-round result are secondary.
- **Scope gate (after E5):** if time is short, E7 and E8 are reduced; E0, E1, E2, E5, E5b are never dropped.

## 11. Integrity, registration and release

- `tests/test_splits.py`: no lesion in both train and test of lesion-grouped splits; image-level and lesion-grouped train sizes within 1%; full splits cover the same 23,247 images.
- Split files are never edited by hand; checksums verified before each experiment batch.
- All runs are logged, including failed and negative ones.
- The protocol is not registered externally; its versions are fixed by git tags, and the repository (with full history) is released with the paper. Later changes are logged here.
- Release: code, configurations, split files (lesion IDs dropped if the ISIC licence requires). PanDerm-derived heads or embeddings are released only if the PanDerm authors confirm this is allowed under CC-BY-NC-ND.

## 12. Deviations log

| Date | Change | Reason |
| --- | --- | --- |
| 27 Oct 2026 | RQ2 reworded to state that centralized leakage is prior evidence and to focus on the federated, per-center effect; analysis 2e added (per-center effect vs per-center leakage rate) | Literature round 3 found 2026 centralized leakage studies (incl. one with no AUC effect); no data analysed |
| 27 Oct 2026 | RQ3 extended to re-test FENDA-FL and FedOPAL conclusions; FedPer added to E7 and E7 run on both split types | Two Fed-ISIC2019 personalization studies found in round 3; no data analysed |
| 27 Oct 2026 | Backbones: model B (PanDerm-Base, frozen, federated linear head) added to E1, E2, E5, E7; former E8 backbones (ResNet18, MobileNetV3, ViT-Tiny) replaced by DINOv3 ConvNeXt-Tiny as optional ablation; analysis 2f added; pretraining-overlap rule added (MedSigLIP excluded) | Reviewer expectation of recent models; foundation model allows a full-fine-tuning vs frozen comparison within 6 GB GPU; no data analysed |
| 27 Oct 2026 (v0.4) | Wilcoxon tests on seeds dropped; one primary outcome defined for Gate 2 (within-model inflation on the reweighted new-lesion subset, lesion bootstrap); Gate 1 added; E0 (official-split reproduction) and E0b (mother-paper setting) added; model A-frozen control added for 2f; 27 rounds moved into E1; lesion-grouped validation stated for both conditions and a leaky-validation variant added; new-lesion reweighting; lesion-ID check; SCAFFOLD added to E2; RQ3 reworded to the qualitative FENDA-FL conclusion and H3b added; τ noise floor; absent-class and small-center metric rules; centers 2–4 indicative; PAD-UFES-20 defined as a domain-shift stress test with 6-class restriction and two calibration sources; ensemble variance clarified; OSF registration and release rule added | External methodological review of v0.3; no data analysed |
| 27 Oct 2026 (v0.5) | Leaky-validation variant dropped (would need retraining); new-lesion reweighting defined per class over centers, with a drop rule, a stated threat and a between-condition sensitivity check; E0b reworded and specified (mother paper pp. 293, 294, 298; Dirichlet α = 0.5 clients, as the mother paper does not state its partition); lesion-ID provenance, HAM10000 cross-check (7,470 lesions) and MSK check added; A-frozen and B use 5 augmented embedding views and a pre-specified convergence rule; Gate 1 reference fixed at 0.657 (FENDA-FL); E0b seeds stated; H3b operationalized; bootstrap limitation stated | Second external methodological review; no data analysed |
| 27 Oct 2026 (v0.6) | Planned OSF registration dropped; versions are time-stamped by git tags and the full history is released with the paper | Author's decision; no data analysed |
| 28 Oct 2026 (v0.7) | RQ4 and experiment E5b added: shrinkage federated conformal calibration (ShrinkFCP) with k chosen on validation lesions and a fixed success criterion | A method contribution addressing the small-center calibration problem the study is designed to measure; post hoc, no extra training; no data analysed |
| 29 Oct 2026 (v0.8) | E0b given three arms (text pipeline; pipeline implied by the mother paper's Tables 3 and 9; image-level), with page and table references; H3b tested in centers 0, 2, 3 plus a dose-response across centers; convergence check fixed once per model and reused for all splits; frozen-encoder compute corrected; ShrinkFCP primary metric changed to worst-center lower-tail coverage (10th percentile over 100 splits) with an explicit reference baseline, set-size and mean-coverage guards; primary k fixed by rule (median n_c), data-driven k as sensitivity; git tags pushed to a remote | Third external methodological review; no data analysed |
| 29 Oct 2026 (v0.9) | E0b arm (b) split fixed at 70/15/15 and arm (c) given the same training-only balancing as arm (a); per-arm leakage metric with source-image tracking; per-center drop rule for H3b and 2e; ShrinkFCP noise floor, paired bootstrap with 20 redrawn splits per replicate, success required for each of models A and B; embeddings stored in fp16 | Fourth external methodological review; no data analysed |
| 30 Oct 2026 (v0.10) | ShrinkFCP: images (m_c) used for the quantile level and lesions (n_c) for the weight; model B personalization in E7 defined as FedAvg-FT and a FedPer-style two-layer head (a client-specific linear head would be local-only); RQ order fixed; E0b wording "no code link in the paper"; E1/E2 run reuse and checkpoint retention stated | Fifth external methodological review; no data analysed |
| 3 Nov 2026 (v0.11) | Section 5b added: EB-ShrinkFCP (DerSimonian–Laird empirical-Bayes shrinkage of client thresholds) with a fixed success criterion, tested on the E6 leave-one-center-out models; ShrinkFCP and RQ4 unchanged | E5/E5b results (RQ4 not met for models A and B; between-center shift identified); specified before any E6 model was trained |
| 7 Nov 2026 (v0.12) | Section 5c added: E8 randomized sibling-exposure crossover (primary test fixed) and E9 capacity-matched two-layer heads for model B; post hoc sensitivity analyses on existing predictions: cluster bootstrap keeping lesion identity, one-image-per-lesion conformal evaluation, exact-quantile check of the histogram thresholds, calibration-only variability of the lower-tail coverage on a fixed evaluation half, size-matched ECE with NLL and Brier, NLL-optimal global temperature, leave-one-center-out dose-response, per-center set sizes, validation–test overlap audit of the image-level splits, label-shift-weighted federated conformal comparator (personalized FCP was not implemented), data/split audit tables | External review of the manuscript (6 November 2026) after all E0–E7 results; written before any E8/E9 model was trained |
| 8 Nov 2026 (post hoc, no protocol change) | Further post hoc analyses on existing predictions, after the E8/E9 results: class-conditional (Mondrian) coverage diagnostic on Fed-ISIC2019 and PAD-UFES-20; EB-ShrinkFCP variants (random-effects mean, variance floors, no images-per-lesion factor, lesion-bootstrap variance); simulation with clustered synthetic scores and calibration-budget curves; client × class matched nearest-neighbour proximity (scripts/nn_matched.py); training-budget controls with new runs (FedAvg-FT with 1–100 local steps, FedAvg with 27 rounds, pooled and local-only with 5 and 60 epochs; seeds 0–2; scripts/run_budget_ft.ps1); literature table of Fed-ISIC2019 evaluations | Remaining points of the external review of 6 November 2026; none changes a pre-specified test or its outcome |
| 9 Nov 2026 (reporting change, no protocol change) | Conformal inference: the pre-specified bootstrap for RQ4/5b, which let copies of a resampled lesion fall into both halves, is reported only as the historical outcome and superseded for inference by the identity-preserving bootstrap (500 x 100 draws, paired) with 1,000-draw point estimates; post hoc analyses (scripts/followup_analyses.py): held-out-only LOCO conformal view, both aggregations of worst-client q10, Eq. (1) common-support sensitivity, realized calibration budgets and worst client per cap, E8 seed-level effects | Follow-up external review of 8 November 2026; no pre-specified test criterion changed |
| 7 Dec 2026 (v0.13) | Section 5d added: E10 confirmatory test of EB-ShrinkFCP and label-free transfer on three new dermoscopy datasets (MILK10k, HIBA, Derm7pt) with fixed decision rules; E11 seed decomposition (split seeds 0–2 × training seeds 0–2); E12 label-free transfer on the LOCO models (exploratory); E13 subsampling check of the conformal bootstrap; bootstrap intervals for worst-center q10 no longer used for decisions; the 5b test is relabelled developmental | Faculty review of 7 December 2026 (seed confounding, invalid interval, reuse of test pools); written before any external image, label audit or prediction and before any E11 model was trained |
| 7 Dec 2026 (v0.13, label audit) | E10 label audit (metadata only, no image opened, no prediction made): MILK10k has no per-image institution field (attribution 'MILK study team' for all) so it is one site; it has no earlier-ISIC identifier column, so overlap rule (i) cannot be applied and rule (ii) (near-duplicates) is the only overlap check; MILK10k's broad MEL category includes 14 melanoma metastases, which are excluded as the rule requires; HIBA 'Squamous cell carcinoma, NOS' maps to SCC and HIBA vascular lesions (no diagnosis_3) map to VASC from diagnosis_2, as the rules give | Metadata of the downloaded bundles; recorded before external_predict.py was run |
| 8 Dec 2026 (v0.13, overlap rule) | E10 overlap rule (ii) replaced: the pre-registered threshold (5th percentile of same-lesion nearest similarity; T = 0.379 on centred PanDerm embeddings) flagged all 7,283 external lesions, because the nearest Fed-ISIC2019 image of any lesion is usually more similar than that, so the rule could not separate duplicates. New rule: T = 99th percentile, over all Fed-ISIC2019 images, of the similarity to the nearest image of a different lesion; counts at the 99.9th percentile and the pre-registered no-exclusion sensitivity analysis (--keep-flagged) are also reported | Output of external_overlap.py only (embedding similarities; no label or prediction used); fixed before external_analysis.py was run |
