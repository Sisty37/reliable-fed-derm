r"""
Two evaluations asked for in the pre-submission review (30 December 2026). No training: existing checkpoints only.

  1. BatchNorm: model A FedAvg (9 rounds) with EACH CLIENT'S OWN running statistics (bn_buffers.pt) instead of the
     copy of client 0. Image-level and lesion-grouped splits, seeds 0-4. Writes preds_ownbn.npz next to preds.npz.
     Then: Eq. 1 inflation with the same lesion bootstrap as Gate 2, with and without client 0.
  2. Training fit: balanced accuracy on the TRAINING images (plain test view) of the image-level models, and the gap
     to the new-lesion test images: a direct measure of how closely each model fits its training lesions.
     Model A: fedavg_r9, fedavgft_r9, fedbn_r9, fedper_r9, pooled_e20, local_e20; frozen encoders: linear and
     two-layer heads (needs embeddings\effb0.npz and embeddings\panderm.npz).

Usage (from the repo folder, on the PC with the images and checkpoints):
  python scripts\eval_bn_and_train_fit.py            # everything (GPU recommended)
  python scripts\eval_bn_and_train_fit.py --only bn  # only part 1
Output: results/BN_and_train_fit.json. Missing checkpoints are listed and skipped; finished runs are not repeated.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate2 as G  # noqa: E402
from fedderm.data import NUM_CLIENTS, IsicDataset, make_loader  # noqa: E402
from fedderm.evaluate import predict  # noqa: E402
from fedderm.model import Baseline  # noqa: E402

IMG = os.path.join("data", "fedisic", "ISIC_2019_Training_Input_preprocessed")
MISSING = []


def cpu(path):
    if not os.path.exists(path):
        MISSING.append(path)
        return None
    return torch.load(path, map_location="cpu")


def split_csv(kind, s):
    return os.path.join("splits", "e1", f"resplit_{kind}_seed{s}_val.csv")


def run_dir(kind, s, tag):
    return os.path.join("runs", f"resplit_{kind}_seed{s}_val", f"{tag}_s{s}")


def predict_fold(states, kind, s, fold, device, workers):
    """states: one state dict per client. Returns image, center, target, logits."""
    im, ce, ys, lg = [], [], [], []
    for c in range(NUM_CLIENTS):
        m = Baseline(pretrained=False)
        m.load_state_dict(states[c])
        ds = IsicDataset(split_csv(kind, s), IMG, fold, center=c, train_aug=False)
        logits, y = predict(m.to(device), make_loader(ds, False, 64, workers, 0), device, True)
        im += list(ds.df.image)
        ce += [c] * len(ds)
        ys.append(y)
        lg.append(logits)
    return np.array(im), np.array(ce), np.concatenate(ys), np.concatenate(lg)


def model_a_states(kind, s, tag, own_bn=False):
    d = run_dir(kind, s, tag)
    per = os.path.join(d, "models_per_center.pt")
    if os.path.exists(per):
        return cpu(per)
    sd = cpu(os.path.join(d, "model.pt"))
    if sd is None:
        return None
    if not own_bn:
        return [sd] * NUM_CLIENTS
    bn = cpu(os.path.join(d, "bn_buffers.pt"))
    if bn is None:
        return None
    assert len(bn) == NUM_CLIENTS
    return [{**sd, **bn[c]} for c in range(NUM_CLIENTS)]


def frame(kind, s, im, ce, y, lg):
    sp = pd.read_csv(split_csv(kind, s))
    df = pd.DataFrame({"image": im.astype(str), "center": ce, "target": y, "pred": lg.argmax(1)})
    df = df.merge(sp[["image", "lesion_id"]], on="image", how="left")
    df["new"] = ~df.lesion_id.isin(set(sp.loc[sp.fold == "train", "lesion_id"]))
    df["correct"] = (df.pred == df.target).astype(float)
    return df


def part_bn(device, workers):
    out = {}
    for kind in ("image", "lesion"):
        frames = []
        for s in range(5):
            d = run_dir(kind, s, "fedavg_r9")
            f = os.path.join(d, "preds_ownbn.npz")
            if not os.path.exists(f):
                st = model_a_states(kind, s, "fedavg_r9", own_bn=True)
                if st is None:
                    continue
                im, ce, y, lg = predict_fold(st, kind, s, "test", device, workers)
                np.savez_compressed(f, image=im, center=ce, target=y, logits=lg)
                old = np.load(os.path.join(d, "preds.npz"))
                assert (old["image"].astype(str) == im.astype(str)).all()
                m = ce == 0                                   # client 0's copy is the model evaluated so far
                diff = np.abs(old["logits"][m] - lg[m]).max()
                print(f"  {f}: client 0 logits differ from the stored ones by at most {diff:.3f} (should be near 0)")
            z = np.load(f)
            frames.append((s, frame(kind, s, z["image"], z["center"], z["target"], z["logits"])))
        if not frames:
            continue
        out[f"{kind}_seeds"] = [s for s, _ in frames]
        out[f"{kind}_pooled_ba"] = [G.plain_ba(df) for _, df in frames]
        out[f"{kind}_per_client_ba"] = [[G.plain_ba(df[df.center == c]) for c in range(6)] for _, df in frames]
        if kind == "image":
            prim = [x for x in frames if x[0] < 3]
            for name, sub in (("seeds0-2", prim), ("seeds0-4", frames)):
                for lab, keep in (("all_clients", lambda q: q), ("without_client_0", lambda q: q[q.center != 0])):
                    r = G.inflation([(s, keep(df)) for s, df in sub], 2000, seed=12345)
                    out[f"inflation_{name}_{lab}"] = {"inflation": r["inflation"], "ci95": r["ci95"],
                                                      "per_seed": [q["inflation"] for q in r["per_seed"]]}
                    print(f"own BatchNorm, {name}, {lab}: inflation {100 * r['inflation']:.1f} "
                          f"[{100 * r['ci95'][0]:.1f}, {100 * r['ci95'][1]:.1f}]")
    return out


def head(sd):
    if "weight" in sd:
        m = nn.Linear(sd["weight"].shape[1], sd["weight"].shape[0])
    else:
        m = nn.Sequential(nn.Linear(sd["0.weight"].shape[1], sd["0.weight"].shape[0]), nn.ReLU(),
                          nn.Linear(sd["2.weight"].shape[1], sd["2.weight"].shape[0]))
    m.load_state_dict(sd)
    return m.eval()


def summarise(kind, s, train, test):
    """Balanced accuracy on training images and on new-lesion test images over the classes of Eq. 1."""
    cls = G.kept_classes(test)
    _, new, _ = G.terms(test, np.ones(len(test)), cls)
    tr = float(np.mean([train.correct[train.target == k].mean() for k in cls]))
    return {"seed": s, "train_ba": tr, "new_lesion_ba": new, "gap": tr - new,
            "train_ba_per_client": [G.plain_ba(train[train.center == c]) for c in range(6)]}


def part_fit(device, workers):
    out = {}
    for tag in ("fedavg_r9", "fedavgft_r9", "fedbn_r9", "fedper_r9", "pooled_e20", "local_e20"):
        rows = []
        for s in range(3):
            cache = os.path.join(run_dir("image", s, tag), "preds_train.npz")
            if not os.path.exists(cache):
                st = model_a_states("image", s, tag)
                if st is None:
                    continue
                im, ce, y, lg = predict_fold(st, "image", s, "train", device, workers)
                np.savez_compressed(cache, image=im, center=ce, target=y, logits=lg)
            z = np.load(cache)
            tr = frame("image", s, z["image"], z["center"], z["target"], z["logits"])
            te = G.load_run(run_dir("image", s, tag), split_csv("image", s))
            rows.append(summarise("image", s, tr, te))
        if rows:
            out[f"A/{tag}"] = rows
            print(f"A {tag}: train BA {np.mean([r['train_ba'] for r in rows]):.3f}, gap to new lesions "
                  f"{100 * np.mean([r['gap'] for r in rows]):.1f} points", flush=True)
    for enc, name in (("effb0", "A-frozen"), ("panderm", "B")):
        path = os.path.join("embeddings", f"{enc}.npz")
        if not os.path.exists(path):
            MISSING.append(path)
            continue
        from train_linear import federated_standardize, load_split
        for tag in ("fedavg_r9", "pooled_e20", "local_e20", "fedavgmlp_r9", "fedper_r9", "pooledmlp_e20", "localmlp_e20"):
            rows = []
            for s in range(3):
                d = run_dir("image", s, f"{enc}frozen_{tag}")
                if not os.path.isdir(d):
                    continue
                per = os.path.join(d, "models_per_center.pt")
                st = cpu(per) if os.path.exists(per) else cpu(os.path.join(d, "model.pt"))
                if st is None:
                    continue
                st = st if isinstance(st, list) else [st] * NUM_CLIENTS
                df, plain, aug = load_split(split_csv("image", s), path)
                plain, _ = federated_standardize(df, plain, aug, mode="center")
                part = df[df.fold == "train"]
                lg = np.zeros((len(part), 8), np.float32)
                cen = part.center.to_numpy()
                x = plain[part.row.astype(int).to_numpy()]
                with torch.no_grad():
                    for c in range(NUM_CLIENTS):
                        lg[cen == c] = head(st[c])(torch.from_numpy(x[cen == c])).numpy()
                tr = frame("image", s, part.image.to_numpy(), cen, part.target.to_numpy(), lg)
                rows.append(summarise("image", s, tr, G.load_run(d, split_csv("image", s))))
            if rows:
                out[f"{name}/{tag}"] = rows
                print(f"{name} {tag}: train BA {np.mean([r['train_ba'] for r in rows]):.3f}, gap to new lesions "
                      f"{100 * np.mean([r['gap'] for r in rows]):.1f} points", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["bn", "fit"], default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device)
    f = os.path.join("results", "BN_and_train_fit.json")
    res = json.load(open(f)) if os.path.exists(f) else {}
    if a.only != "fit":
        res["own_batchnorm"] = part_bn(device, a.workers)
        json.dump(res, open(f, "w"), indent=1)
    if a.only != "bn":
        res["train_fit"] = part_fit(device, a.workers)
    json.dump(res, open(f, "w"), indent=1)
    if MISSING:
        print("missing files (skipped):\n  " + "\n  ".join(sorted(set(MISSING))))
    print(f"saved {f}")


if __name__ == "__main__":
    main()
