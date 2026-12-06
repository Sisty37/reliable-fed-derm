"""
E10 (protocol v0.13, Section 5d): predictions on the external dermoscopy sites. No training and no tuning:
the lesion-grouped FedAvg models of E5 (seeds 0-4), trained on the six Fed-ISIC2019 centers, are applied
unchanged to every image in splits/external.csv (made by prepare_external.py).

  model A  EfficientNet-B0 FedAvg (runs/resplit_lesion_seed<s>_val/fedavg_r9_s<s>/model.pt), FLamby test
           transform, eval mode (client 0's BatchNorm statistics, the model evaluated throughout).
  model B  PanDerm-Base CLS embedding of the same 200 x 200 view resized to 224, centred with the federated
           training mean of the same Fed-ISIC2019 split, then the FedAvg linear head.

Outputs: embeddings/panderm_external.npz (plain view, fp16; also used by external_overlap.py) and
runs/external/<run>/preds.npz (image, target, center = site index, site, lesion, patient, logits over 8 classes).

Usage (from the repo folder):  python scripts/external_predict.py
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedderm.data import IsicDataset, make_loader  # noqa: E402
from fedderm.model import Baseline  # noqa: E402
from extract_embeddings import load_panderm  # noqa: E402
from padufes_predict import isic_train_mean  # noqa: E402

SPLIT = os.path.join("splits", "external.csv")
IMG_DIR = os.path.join("data", "external", "preprocessed")


def save(run, df, logits):
    d = os.path.join("runs", "external", run)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "preds.npz"), image=df.image.to_numpy().astype(str),
                        target=df.target.to_numpy(), center=df.center.to_numpy(), site=df.site.to_numpy().astype(str),
                        patient=df.patient_id.to_numpy().astype(str), lesion=df.lesion_id.to_numpy().astype(str),
                        logits=logits.astype(np.float32))
    print(f"saved runs/external/{run}/preds.npz ({len(df)} images)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--panderm-code", default=os.path.join("..", "ext", "PanDerm"))
    ap.add_argument("--panderm-ckpt", default=os.path.join("..", "models", "panderm", "panderm_bb_data6_checkpoint-499.pth"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = IsicDataset(SPLIT, IMG_DIR, "test")
    df = ds.df
    print(f"{len(df)} external images, device {device}")

    for s in a.seeds:                                                   # model A
        model = Baseline(pretrained=False)
        model.load_state_dict(torch.load(os.path.join("runs", f"resplit_lesion_seed{s}_val", f"fedavg_r9_s{s}", "model.pt"),
                                         map_location="cpu"))
        model = model.to(device).eval()
        out = []
        with torch.no_grad():
            for x, _ in make_loader(ds, False, 64, a.workers, 0):
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    out.append(model(x.to(device)).float().cpu().numpy())
        save(f"fedavg_r9_s{s}", df, np.concatenate(out))

    emb_path = os.path.join("embeddings", "panderm_external.npz")       # model B
    if not os.path.exists(emb_path):
        enc, _ = load_panderm(a.panderm_code, a.panderm_ckpt, device)
        feats = []
        with torch.no_grad():
            for x, _ in make_loader(ds, False, 32, a.workers, 0):
                x = F.interpolate(x.to(device), size=(224, 224), mode="bilinear", align_corners=False)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    feats.append(enc(x).float().cpu().numpy())
        plain = np.concatenate(feats).astype(np.float16)
        assert np.isfinite(plain).all()
        np.savez(emb_path, image=df.image.to_numpy().astype(str), plain=plain)
        print(f"saved {emb_path}: {plain.shape}")
        del enc
    z = np.load(emb_path)
    assert (z["image"].astype(str) == df.image.to_numpy().astype(str)).all(), "embedding order differs; delete the file and rerun"
    ext = z["plain"].astype(np.float32)
    zi = np.load(os.path.join("embeddings", "panderm.npz"))
    isic = {"image": zi["image"], "aug": zi["aug"]}
    for s in a.seeds:
        mu = isic_train_mean(s, isic)
        head = nn.Linear(ext.shape[1], 8)
        head.load_state_dict(torch.load(os.path.join("runs", f"resplit_lesion_seed{s}_val", f"pandermfrozen_fedavg_r9_s{s}",
                                                     "model.pt"), map_location="cpu"))
        with torch.no_grad():
            logits = head(torch.from_numpy(ext - mu)).numpy()
        save(f"pandermfrozen_fedavg_r9_s{s}", df, logits)


if __name__ == "__main__":
    main()
