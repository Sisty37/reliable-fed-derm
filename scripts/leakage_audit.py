"""
Leakage audit for any image dataset that is split into training and test images.

Input: a CSV with one row per image and columns for the fold (train / test / other), the group that must not be shared
between folds (patient or lesion), and, optionally, the client or site. Output: per client, the number of test images
and the share whose group also has images in the training fold of the same client or of any client.

Example (reproduces the "Official" leakage rates of the dataset table in the paper):
  python scripts/leakage_audit.py splits/split_official.csv --group lesion_id --client center --fold fold
Needs only pandas. Exit code 1 if any test image leaks, so it can be used as an automatic check.
"""
import argparse
import sys

import pandas as pd


def audit(df, group, fold, client=None, train="train", test="test"):
    """Return a DataFrame with one row per client and a row 'all'."""
    if df[group].isna().any():
        raise ValueError(f"{int(df[group].isna().sum())} rows have no value in '{group}'; leakage cannot be excluded for them")
    c = df[client] if client else pd.Series("all images", index=df.index)
    tr, te = df[fold] == train, df[fold] == test
    if not tr.any() or not te.any():
        raise ValueError(f"no rows with {fold} = '{train}' or no rows with {fold} = '{test}'")
    any_client = df[group].isin(set(df.loc[tr, group]))
    pairs = set(zip(c[tr], df.loc[tr, group]))
    same = pd.Series([p in pairs for p in zip(c, df[group])], index=df.index)
    rows = []
    for k in sorted(c[te].unique()) + ["all"]:
        m = te if k == "all" else te & (c == k)
        rows.append({"client": k, "test_images": int(m.sum()), "leaked_images": int((m & any_client).sum()),
                     "leakage_percent": round(100 * any_client[m].mean(), 1),
                     "same_client_percent": round(100 * same[m].mean(), 1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--group", required=True, help="column with the patient or lesion identifier")
    ap.add_argument("--client", default=None, help="column with the client or site")
    ap.add_argument("--fold", default="fold")
    ap.add_argument("--train", default="train")
    ap.add_argument("--test", default="test")
    a = ap.parse_args()
    r = audit(pd.read_csv(a.csv), a.group, a.fold, a.client, a.train, a.test)
    print(r.to_string(index=False))
    sys.exit(int(r.leaked_images.iloc[-1] > 0))
