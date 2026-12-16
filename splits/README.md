# Split files (locked)

These files define every training/test split used in the paper. They were written by the scripts below, their
SHA-256 checksums are in `SHA256SUMS.txt` (`python scripts/hash_splits.py` recomputes them), and they are never
edited by hand. `python -m pytest tests` checks their integrity.

Columns (Fed-ISIC2019 files): `image, center, target, lesion_id, fold`. `center` is the client 0-5, `target` the
class index in the order MEL, NV, BCC, AK, BKL, DF, VASC, SCC, and `fold` is `train`, `test` or (in `e1/`) `val`.

| File | What it is | Written by |
| --- | --- | --- |
| `split_official.csv` | FLamby's official image-level split (23,247 images) | `audit_fedisic_leakage.py` |
| `split_clean.csv`, `split_control.csv` | official split without the leaked training images, and a size-matched random removal (initial audit) | `audit_fedisic_leakage.py` |
| `resplit_image_seed{0..4}.csv` | image-level re-splits (20% of each client's images in test) | `audit_fedisic_leakage.py` |
| `resplit_lesion_seed{0..4}.csv` | **lesion-grouped** re-splits (20% of each client's lesions in test); use these for leakage-free benchmarking | `audit_fedisic_leakage.py` |
| `e1/*_val.csv` | the re-splits with a lesion-grouped validation fold (10% of training lesions), used from E1 onwards | `make_e1_splits.py` |
| `e8/sibexp_*` | randomized sibling-exposure arms of E8 | `make_e8_splits.py` |
| `e0b/` | splits of the E0b reproduction arms | `make_e0b_splits.py` |
| `padufes20.csv` | PAD-UFES-20 smartphone images (test only, grouped by patient) | `prepare_padufes.py` |
| `external.csv` | MILK10k, HIBA and Derm7pt lesions of E10 (test only) | `prepare_external.py` |
