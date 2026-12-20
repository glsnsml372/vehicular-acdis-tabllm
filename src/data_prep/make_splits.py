import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedShuffleSplit


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_no_leakage(df: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    overlap = set(train_idx).intersection(set(test_idx))
    if overlap:
        raise ValueError(f"Train/test index overlap detected: {len(overlap)} rows")

    for col in ("session_id", "vehicle_id"):
        if col in df.columns:
            train_groups = set(df.iloc[train_idx][col].dropna().unique())
            test_groups = set(df.iloc[test_idx][col].dropna().unique())
            shared = train_groups.intersection(test_groups)
            if shared:
                raise ValueError(f"Group leakage detected on '{col}': {len(shared)} shared IDs")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create shared 80/20 stratified repeats with row_id.")
    parser.add_argument("--input", required=True, help="Path to preprocessed CSV/Parquet with label column")
    parser.add_argument("--config", default="configs/config.yaml", help="Config YAML path")
    parser.add_argument("--label-col", default="label", help="Target label column name")
    parser.add_argument("--time-col", default="timestamp", help="Optional timestamp column for ordering")
    parser.add_argument("--pilot-size", type=int, default=0, help="Optional stratified pilot subset size (0=full)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = cfg["project"]["seeds"]
    test_size = float(cfg["split"]["test_ratio"])

    in_path = Path(args.input)
    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path)

    if "row_id" not in df.columns:
        df = df.reset_index(drop=True)
        df.insert(0, "row_id", np.arange(len(df), dtype=np.int64))

    sort_cols = [c for c in ("vehicle_id", "session_id", args.time_col, "row_id") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    if args.pilot_size > 0 and args.pilot_size < len(df):
        sss_pilot = StratifiedShuffleSplit(n_splits=1, train_size=args.pilot_size, random_state=seeds[0])
        pilot_idx, _ = next(sss_pilot.split(df, df[args.label_col]))
        df = df.iloc[np.sort(pilot_idx)].reset_index(drop=True)

    out_dir = Path("data/splits")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"pilot_{len(df)}" if args.pilot_size > 0 else "full"

    manifest = {
        "source_file": str(in_path),
        "n_rows": int(len(df)),
        "label_col": args.label_col,
        "sort_cols": sort_cols,
        "seeds": seeds,
        "test_ratio": test_size,
        "splits": [],
    }

    y = df[args.label_col].to_numpy()
    row_ids = df["row_id"].to_numpy()

    for repeat_id, seed in enumerate(seeds, start=1):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(sss.split(df, y))
        validate_no_leakage(df, train_idx, test_idx)

        split_df = pd.DataFrame(
            {
                "row_id": np.concatenate([row_ids[train_idx], row_ids[test_idx]]),
                "split": ["train"] * len(train_idx) + ["test"] * len(test_idx),
                "label": np.concatenate([y[train_idx], y[test_idx]]),
            }
        )
        split_file = out_dir / f"{tag}_repeat{repeat_id}_seed{seed}.csv"
        split_df.to_csv(split_file, index=False)
        manifest["splits"].append({"repeat": repeat_id, "seed": seed, "file": str(split_file)})

    manifest_path = out_dir / f"{tag}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(seeds)} splits to {out_dir} ({manifest_path.name})")


if __name__ == "__main__":
    main()
