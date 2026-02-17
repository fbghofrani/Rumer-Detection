import os
import re
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_text_basic(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def coerce_binary_label(series: pd.Series) -> pd.Series:
    """
    Robust conversion to {0,1}:
    - handles 0/1 numeric
    - handles strings like '0','1','true','false','rumor','non-rumor'
    - returns float series with NaN for unknown (to be dropped)
    """
    s = series.copy()

    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.5:
        return num

    ss = s.astype(str).str.strip().str.lower()

    mapping = {
        "1": 1, "true": 1, "t": 1, "yes": 1, "y": 1,
        "rumor": 1, "rumour": 1, "fake": 1,
        "0": 0, "false": 0, "f": 0, "no": 0, "n": 0,
        "non-rumor": 0, "nonrumor": 0, "non rumor": 0,
        "non-rumour": 0, "nonrumour": 0, "non rumour": 0,
        "real": 0
    }

    out = ss.map(mapping)
    return out.astype("float")


def split_70_20_10(df: pd.DataFrame, label_col: str, seed: int = 42):
    """
    10% test (untouched)
    remaining 90% -> 70% train, 20% val (of total)
    """
    if df.empty:
        raise ValueError("DataFrame is empty; cannot split.")

    vc = df[label_col].value_counts()
    if len(vc) < 2:
        raise ValueError(f"Need at least 2 classes in {label_col} for stratified split. Got: {vc.to_dict()}")

    trainval, test = train_test_split(
        df,
        test_size=0.10,
        stratify=df[label_col],
        random_state=seed
    )

    val_ratio_in_trainval = 0.20 / 0.90 
    train, val = train_test_split(
        trainval,
        test_size=val_ratio_in_trainval,
        stratify=trainval[label_col],
        random_state=seed
    )

    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def summarize(df: pd.DataFrame, name: str):
    total = len(df)
    c1 = int((df["label"] == 1).sum())
    c0 = int((df["label"] == 0).sum())
    print(f"\n[{name}]")
    print(f"Rows: {total}")
    print(f"Rumor (1): {c1}")
    print(f"Non-rumor (0): {c0}")
    if total > 0:
        print(f"Rumor ratio: {c1/total:.3f}")


def save_splits(df: pd.DataFrame, out_dir: str, prefix: str, seed: int):
    train, val, test = split_70_20_10(df, "label", seed=seed)

    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, f"{prefix}_train.csv")
    val_path   = os.path.join(out_dir, f"{prefix}_val.csv")
    test_path  = os.path.join(out_dir, f"{prefix}_test.csv")

    train.to_csv(train_path, index=False, encoding="utf-8")
    val.to_csv(val_path, index=False, encoding="utf-8")
    test.to_csv(test_path, index=False, encoding="utf-8")

    print(f"\nSaved:")
    print(f"  {train_path} ({len(train)})")
    print(f"  {val_path}   ({len(val)})")
    print(f"  {test_path}  ({len(test)})")


def load_dataset_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "text" not in df.columns or "is_rumor" not in df.columns:
        raise ValueError(f"{path} must contain columns: text, is_rumor")

    before = len(df)

    df = df.dropna(subset=["text", "is_rumor"]).copy()

    out = pd.DataFrame()
    out["text"] = df["text"].map(clean_text_basic)

    out["label"] = coerce_binary_label(df["is_rumor"])

    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)

    out = out[out["text"].str.len() > 0].copy()
    out = out[out["label"].isin([0, 1])].copy()

    if "topic" in df.columns:
        out["topic"] = df["topic"].fillna("").astype(str)
    else:
        out["topic"] = ""

    after = len(out)
    print(f"\n[dataset.csv] dropped {before - after} rows (missing/invalid text or label).")

    return out.reset_index(drop=True)


def load_twitter16_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    if "content" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{path} must contain columns: content, label")

    before = len(df)

    df = df[df["label"] != "unverified"].copy()

    def map_label(x):
        if x in ["TRUE", "FALSE"]:
            return 1
        if x == "non-rumor":
            return 0
        return None

    out = pd.DataFrame()
    out["text"] = df["content"].map(clean_text_basic)
    out["label"] = df["label"].map(map_label)

    out = out.dropna(subset=["label"]).copy()
    out["label"] = out["label"].astype(int)

    out = out[out["text"].str.len() > 0].copy()
    out["topic"] = "" 

    after = len(out)
    print(f"\n[twitter16] dropped {before - after} rows (unverified/invalid label or empty text).")

    return out.reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_csv", default="data/dataset.csv")
    ap.add_argument("--twitter16_csv", default="data/twitter16_dataset.csv")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--make_combined", action="store_true",
                    help="If set, outputs combined dataset splits too.")
    args = ap.parse_args()

    root = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(root, args.dataset_csv)
    twitter16_path = os.path.join(root, args.twitter16_csv)
    out_dir = os.path.join(root, args.out_dir)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    if not os.path.exists(twitter16_path):
        raise FileNotFoundError(f"Twitter16 file not found: {twitter16_path}")

    ds = load_dataset_csv(dataset_path)
    summarize(ds, "dataset.csv (standardized)")
    save_splits(ds, out_dir, "dataset", seed=args.seed)

    tw16 = load_twitter16_csv(twitter16_path)
    summarize(tw16, "twitter16 (standardized)")
    save_splits(tw16, out_dir, "twitter16", seed=args.seed)

    if args.make_combined:
        comb = pd.concat([ds, tw16], ignore_index=True)
        summarize(comb, "combined (dataset + twitter16)")
        save_splits(comb, out_dir, "combined", seed=args.seed)


if __name__ == "__main__":
    main()
