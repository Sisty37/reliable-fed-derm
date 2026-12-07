"""
E10 (protocol v0.13, Section 5d): prepare the three external dermoscopy datasets.

Expected folders (unzip each download here; sub-folder layout does not matter, files are found by name):
  data/external/milk10k/   MILK10k complete bundle from the ISIC Archive (DOI 10.34970/648456)
  data/external/hiba/      HIBA Skin Lesions complete bundle from the ISIC Archive (DOI 10.34970/559884)
  data/external/derm7pt/   Derm7pt release (meta/meta.csv and images/)

Step 1, labels only, no images are opened and no model is run:
  python scripts/prepare_external.py --inspect
  -> results/External_inspect.txt   (CSV files, columns, value counts)
  -> results/External_label_map.csv (every diagnosis text -> Fed-ISIC2019 class, with counts)
  Send both files back; the label table is checked and committed before Step 2.

Step 2, build the split file and preprocess the images exactly like Fed-ISIC2019
(FLamby resize_images.py: RGB, shorter edge 224 px, colour constancy, JPEG):
  python scripts/prepare_external.py
  -> splits/external.csv  (image, dataset, site, patient_id, lesion_id, diagnosis, target, center, fold, prior_isic)
  -> data/external/preprocessed/<dataset>/<name>.jpg

Class indices as in Fed-ISIC2019: MEL 0, NV 1, BCC 2, AK 3, BKL 4, DF 5, VASC 6, SCC 7.
"""
import argparse
import glob
import io
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ROOT = os.path.join("data", "external")
DATASETS = ["milk10k", "hiba", "derm7pt"]
CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
MILK_BROAD = {"mel": 0, "nv": 1, "bcc": 2, "akiec": 3, "bkl": 4, "df": 5, "vasc": 6, "sccka": 7}
MIN_SITE_LESIONS = 150
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ----------------------------------------------------------------------------- label rules (fixed in v0.13)
def map_text(text):
    """Most specific diagnosis text -> class index, or None (excluded). Rules of protocol Section 5d."""
    if not isinstance(text, str) or not text.strip():
        return None
    s = re.sub(r"[\s_\-]+", " ", text.lower()).strip()
    if "metasta" in s:
        return None
    if "collision" in s:
        return None
    if "melanoma" in s:
        return 0
    if "basal cell" in s:
        return 2
    if "keratoacanthoma" in s:
        return 7
    if "squamous cell carcinoma" in s:
        return 3 if "in situ" in s else 7
    if "bowen" in s or "intraepidermal carcinoma" in s or "intraepithelial carcinoma" in s:
        return 3
    if "actinic keratosis" in s or "solar or actinic" in s:
        return 3
    if ("seborrheic keratosis" in s or "seborrhoeic keratosis" in s or "solar lentigo" in s
            or "lichen planus like" in s or "lichenoid keratosis" in s or "benign keratosis" in s):
        return 4
    if "dermatofibroma" in s:
        return 5
    if any(k in s for k in ("hemangioma", "haemangioma", "angioma", "angiokeratoma", "pyogenic granuloma",
                            "hemorrhage", "haemorrhage", "vascular")):
        return 6
    if ("nevus" in s or "naevus" in s or "nevi" in s) and not any(
            k in s for k in ("sebace", "becker", "comedon", "epidermal nevus", "epidermal naevus")):
        return 1
    return None


# ----------------------------------------------------------------------------- helpers
def csvs(ds):
    return sorted(glob.glob(os.path.join(ROOT, ds, "**", "*.csv"), recursive=True))


def read(path):
    return pd.read_csv(path, low_memory=False)


def image_index(ds):
    idx = {}
    for p in glob.glob(os.path.join(ROOT, ds, "**", "*"), recursive=True):
        if p.lower().endswith(IMG_EXT) and "preprocessed" not in p:
            idx.setdefault(os.path.splitext(os.path.basename(p))[0].lower(), p)
    return idx


def most_specific(row, cols):
    for c in reversed(cols):
        v = row.get(c)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def diag_cols(df):
    cols = sorted([c for c in df.columns if re.fullmatch(r"diagnosis_\d+", c.lower())], key=lambda c: int(c.split("_")[-1]))
    if not cols:
        cols = [c for c in df.columns if c.lower() in ("diagnosis", "dx", "diagnostic")]
    return cols


def isic_meta(ds):
    """The ISIC Archive bundle's metadata table (the CSV with an isic_id column and the most rows)."""
    best = None
    for p in csvs(ds):
        df = read(p)
        if "isic_id" in df.columns and (best is None or len(df) > len(best[1])):
            best = (p, df)
    if best is None:
        raise SystemExit(f"{ds}: no CSV with an isic_id column found under {os.path.join(ROOT, ds)}")
    return best


def fedisic_images():
    sp = pd.read_csv(os.path.join("splits", "split_official.csv"))
    return set(sp.image.astype(str))


# ----------------------------------------------------------------------------- per dataset tables
def table_isic(ds):
    """HIBA and MILK10k: one row per dermoscopic image with lesion, patient, diagnosis text and class."""
    path, m = isic_meta(ds)
    if "image_type" in m.columns:
        m = m[m.image_type.astype(str).str.lower().str.contains("dermoscop")]
    out = pd.DataFrame({"name": m.isic_id.astype(str)})
    out["lesion_id"] = m["lesion_id"].astype(str).values if "lesion_id" in m.columns else out["name"].values
    out["patient_id"] = m["patient_id"].astype(str).values if "patient_id" in m.columns else out["lesion_id"].values
    dcols = diag_cols(m)
    out["diagnosis"] = [most_specific(r, dcols) for r in m[dcols].to_dict("records")] if dcols else None
    out["target"] = out["diagnosis"].map(map_text)
    # MILK10k: lesion-level broad categories (one-hot ground-truth file), if present
    if ds == "milk10k":
        for p in csvs(ds):
            g = read(p)
            low = {c.lower(): c for c in g.columns}
            if {"mel", "nv", "bcc", "bkl"} <= set(low) and "lesion_id" in g.columns:
                cats = [c for c in g.columns if c.lower() in MILK_BROAD or c.lower() in
                        ("inf", "ben_oth", "mal_oth")]
                broad = g.set_index("lesion_id")[cats].idxmax(axis=1).str.lower()
                out["diagnosis"] = out.lesion_id.map(broad).fillna(out["diagnosis"])
                out["target"] = out.lesion_id.map(broad).map(MILK_BROAD)
                # protocol v0.13: melanoma metastases are excluded (MILK10k's broad MEL category includes them)
                spec = pd.Series([most_specific(r, dcols) for r in m[dcols].to_dict("records")] if dcols else [None] * len(m))
                out.loc[spec.fillna("").str.lower().str.contains("metasta").values, "target"] = None
                break
    site_col = next((c for c in m.columns if c.lower() in ("institution", "site", "center", "centre")), None)
    if site_col is None and "attribution" in m.columns and m.attribution.nunique() > 1:
        site_col = "attribution"
    out["site_raw"] = m[site_col].astype(str).values if site_col else ds
    prior = [c for c in m.columns if "isic" in c.lower() and c != "isic_id"]
    out["prior_isic"] = m[prior].astype(str).agg(";".join, axis=1).values if prior else ""
    return out, path, site_col, prior


def table_derm7pt():
    meta = next((p for p in csvs("derm7pt") if os.path.basename(p).lower() == "meta.csv"), None)
    if meta is None:
        raise SystemExit("derm7pt: meta/meta.csv not found under data/external/derm7pt")
    m = read(meta)
    out = pd.DataFrame({"name": m["derm"].astype(str).map(lambda x: os.path.splitext(os.path.basename(x))[0]),
                        "lesion_id": "d7p_" + m["case_num"].astype(str), "diagnosis": m["diagnosis"].astype(str)})
    out["patient_id"] = out["lesion_id"]
    out["target"] = out["diagnosis"].map(map_text)
    out["site_raw"] = "derm7pt"
    out["src"] = [os.path.join(os.path.dirname(os.path.dirname(meta)), "images", d) for d in m["derm"].astype(str)]
    out["prior_isic"] = ""
    return out, meta, None, []


def build_table(ds):
    return table_derm7pt() if ds == "derm7pt" else table_isic(ds)


# ----------------------------------------------------------------------------- modes
def inspect():
    buf = io.StringIO()

    def w(x=""):
        print(x)
        buf.write(str(x) + "\n")

    rows = []
    for ds in DATASETS:
        w(f"==================== {ds}")
        if not os.path.isdir(os.path.join(ROOT, ds)):
            w("  folder missing")
            continue
        w(f"  image files found: {len(image_index(ds))}")
        for p in csvs(ds):
            df = read(p)
            w(f"  --- {p}: {len(df)} rows")
            w(f"      columns: {list(df.columns)}")
            for c in df.columns:
                cl = c.lower()
                if (cl.startswith("diagnosis") or cl in ("image_type", "attribution", "copyright_license", "institution",
                                                         "site", "center", "dx", "diagnostic") or "isic" in cl and cl != "isic_id"):
                    vc = df[c].astype(str).value_counts()
                    w(f"      {c}: {df[c].nunique()} distinct; " + "; ".join(f"{k} ({v})" for k, v in vc.head(60).items()))
        try:
            t, path, site_col, prior = build_table(ds)
        except SystemExit as e:
            w(f"  table not built: {e}")
            continue
        w(f"  metadata used: {path}; site column: {site_col}; prior-ISIC columns: {prior}")
        w(f"  dermoscopic images: {len(t)}, lesions: {t.lesion_id.nunique()}, patients: {t.patient_id.nunique()}")
        k = t.dropna(subset=["target"])
        w(f"  mapped images: {len(k)}, lesions: {k.lesion_id.nunique()}")
        w("  per class (lesions): " + ", ".join(f"{CLASSES[int(c)]} {n}" for c, n in
                                                  k.groupby("target").lesion_id.nunique().items()))
        w("  per site (mapped lesions): " + ", ".join(f"{s} {n}" for s, n in k.groupby("site_raw").lesion_id.nunique().items()))
        multi = (t.groupby("lesion_id").target.nunique() > 1).sum()
        w(f"  lesions with more than one class among their images: {multi}")
        for (d, c), n in t.groupby(["diagnosis", "target"], dropna=False).size().items():
            rows.append({"dataset": ds, "diagnosis": d, "class": "EXCLUDED" if pd.isna(c) else CLASSES[int(c)], "images": n})
    os.makedirs("results", exist_ok=True)
    open(os.path.join("results", "External_inspect.txt"), "w", encoding="utf-8").write(buf.getvalue())
    pd.DataFrame(rows).sort_values(["dataset", "class", "images"], ascending=[True, True, False]).to_csv(
        os.path.join("results", "External_label_map.csv"), index=False)
    print("\nwrote results/External_inspect.txt and results/External_label_map.csv")


def build():
    from PIL import Image
    from prepare_fedisic import resize_and_cc

    fed = fedisic_images()
    parts = []
    for ds in DATASETS:
        t, _, _, _ = build_table(ds)
        n0 = t.lesion_id.nunique()
        t = t.dropna(subset=["target"]).copy()
        t["target"] = t.target.astype(int)
        # a lesion whose images disagree on the class is excluded
        bad = t.groupby("lesion_id").target.nunique()
        t = t[~t.lesion_id.isin(bad[bad > 1].index)]
        # overlap rule (i): earlier ISIC identifier that is a Fed-ISIC2019 image
        hit = t.prior_isic.astype(str).map(lambda s: any(x.strip() in fed for x in s.split(";") if x.strip()))
        drop_les = set(t.loc[hit, "lesion_id"])
        t = t[~t.lesion_id.isin(drop_les)]
        # sites
        if ds == "milk10k" and t.site_raw.nunique() > 1:
            n_site = t.groupby("site_raw").lesion_id.nunique()
            big = set(n_site[n_site >= MIN_SITE_LESIONS].index)
            t["site"] = t.site_raw.map(lambda s: f"milk10k_{re.sub(r'[^a-z0-9]+', '_', s.lower())[:30]}" if s in big
                                       else "milk10k_other")
        else:
            t["site"] = ds
        idx = image_index(ds)
        if "src" in t.columns:   # Derm7pt: the exact dermoscopic file from meta.csv, never a clinical image of the same name
            idx = {n.lower(): s for n, s in zip(t.name, t.src)}
        missing = [n for n in t.name if n.lower() not in idx or not os.path.exists(idx[n.lower()])]
        assert not missing, f"{ds}: {len(missing)} images not found, e.g. {missing[:3]}"
        out_dir = os.path.join(ROOT, "preprocessed", ds)
        os.makedirs(out_dir, exist_ok=True)
        for k, n in enumerate(t.name):
            dst = os.path.join(out_dir, n + ".jpg")
            if not os.path.exists(dst):
                resize_and_cc(Image.open(idx[n.lower()]).convert("RGB")).save(dst)
            if (k + 1) % 500 == 0:
                print(f"  {ds}: {k + 1}/{len(t)} images preprocessed")
        t["image"] = ds + "/" + t.name
        t["dataset"] = ds
        print(f"{ds}: {n0} lesions with a dermoscopic image; kept {t.lesion_id.nunique()} lesions, {len(t)} images; "
              f"excluded for earlier Fed-ISIC2019 image: {len(drop_les)} lesions")
        parts.append(t)
    df = pd.concat(parts, ignore_index=True)
    sites = sorted(df.site.unique())
    df["center"] = df.site.map({s: i for i, s in enumerate(sites)})
    df["fold"] = "test"
    df["lesion_id"] = df.dataset + ":" + df.lesion_id.astype(str)
    df["patient_id"] = df.dataset + ":" + df.patient_id.astype(str)
    cols = ["image", "dataset", "site", "patient_id", "lesion_id", "diagnosis", "target", "center", "fold", "prior_isic"]
    os.makedirs("splits", exist_ok=True)
    df[cols].to_csv(os.path.join("splits", "external.csv"), index=False)
    print(f"saved splits/external.csv: {len(df)} images, {df.lesion_id.nunique()} lesions, sites {sites}")
    print(df.groupby(["site", "target"]).lesion_id.nunique().unstack(fill_value=0).rename(columns=dict(enumerate(CLASSES))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="labels and metadata only; no image is opened")
    a = ap.parse_args()
    inspect() if a.inspect else build()
