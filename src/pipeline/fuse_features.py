import argparse
from pathlib import Path
import numpy as np
import pandas as pd


EXPERIMENT_SOURCES = {
    "M1": ("roberta", "tcn"),
    "M2": ("roberta", "tabllm"),
    "M3": ("tcn", "tabllm"),
    "M4": ("roberta", "tcn", "tabllm"),
}


def load_table(path_str: str) -> pd.DataFrame:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"Missing input table: {path}")
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def prefix_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if "row_id" not in df.columns:
        raise ValueError(f"Table for '{prefix}' must include 'row_id'")
    out = df.copy()
    out["row_id"] = out["row_id"].astype("int64")
    rename_map = {
        col: f"{prefix}_{col}"
        for col in out.columns
        if col not in {"row_id", "label"}
    }
    out = out.rename(columns=rename_map)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse M1-M4 modality features aligned by row_id.")
    parser.add_argument("--experiment", required=True, choices=["M1", "M2", "M3", "M4"])
    parser.add_argument("--roberta", help="Parquet/CSV with row_id and RoBERTa features")
    parser.add_argument("--tcn", help="Parquet/CSV with row_id and TCN features")
    parser.add_argument("--tabllm", help="Parquet/CSV with row_id and TabLLM features")
    parser.add_argument("--split-csv", required=True, help="Shared split CSV to enforce row alignment")
    parser.add_argument("--out", required=True, help="Output Parquet/CSV path")
    args = parser.parse_args()

    sources = {
        "roberta": args.roberta,
        "tcn": args.tcn,
        "tabllm": args.tabllm,
    }
    required_mods = EXPERIMENT_SOURCES[args.experiment]

    split_df = pd.read_csv(args.split_csv)[["row_id", "split", "label"]].copy()
    split_df["row_id"] = split_df["row_id"].astype("int64")

    fused = split_df.copy()
    for mod in required_mods:
        src_path = sources.get(mod)
        if not src_path:
            raise ValueError(f"Experiment {args.experiment} requires --{mod}")
        mod_df = prefix_features(load_table(src_path), mod)
        if "label" in mod_df.columns:
            mod_df = mod_df.drop(columns=["label"])
        fused = fused.merge(mod_df, on="row_id", how="inner")

    if len(fused) != len(split_df):
        raise ValueError(f"Row alignment mismatch after fusion: {len(fused)} vs {len(split_df)}")

    feat_cols = [c for c in fused.columns if c not in {"row_id", "split", "label"}]
    for col in feat_cols:
        fused[col] = pd.to_numeric(fused[col], errors="raise").astype(np.float32)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        fused.to_parquet(out_path, index=False)
    else:
        fused.to_csv(out_path, index=False)

    print(f"Fused {args.experiment} ({len(feat_cols)} features, {len(fused)} rows) -> {out_path}")


if __name__ == "__main__":
    main()
