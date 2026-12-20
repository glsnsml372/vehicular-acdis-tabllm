import argparse
from pathlib import Path
import pandas as pd


def row_to_text(row: pd.Series, feature_cols: list[str], template: str = "kv") -> str:
    parts = []
    for col in feature_cols:
        val = row[col]
        if pd.isna(val):
            continue
        if isinstance(val, float):
            val_str = f"{val:.4f}"
        else:
            val_str = str(val)
        if template == "natural":
            parts.append(f"the {col.replace('_', ' ')} is {val_str}")
        else:
            parts.append(f"{col}: {val_str}")
    sep = ", " if template == "natural" else "; "
    return sep.join(parts) + "."


def main() -> None:
    parser = argparse.ArgumentParser(description="Serialize tabular vehicular logs to text for TabLLM.")
    parser.add_argument("--input", required=True, help="Input CSV/Parquet containing row_id, label, and features")
    parser.add_argument("--out", default="data/processed/serialized_tabular.parquet", help="Output Parquet/CSV path")
    parser.add_argument("--label-col", default="label", help="Target label column to exclude from prompt text")
    parser.add_argument("--template", choices=["kv", "natural"], default="kv", help="Serialization style")
    parser.add_argument("--max-chars", type=int, default=1024, help="Safety cap for low-VRAM tokenization")
    args = parser.parse_args()

    in_path = Path(args.input)
    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path)

    if "row_id" not in df.columns:
        raise ValueError("Input must contain 'row_id' for strict M1-M4 alignment")

    exclude_cols = {"row_id", args.label_col, "vehicle_id", "session_id", "timestamp"}
    feat_cols = [c for c in df.columns if c not in exclude_cols]

    if not feat_cols:
        raise ValueError("No feature columns left to serialize after excluding metadata/label columns")

    texts = [row_to_text(row, feat_cols, template=args.template)[: args.max_chars] for _, row in df.iterrows()]

    out_df = pd.DataFrame({"row_id": df["row_id"].astype("int64"), "text": texts})
    if args.label_col in df.columns:
        out_df[args.label_col] = df[args.label_col]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".parquet":
        out_df.to_parquet(out_path, index=False)
    else:
        out_df.to_csv(out_path, index=False)

    print(f"Serialized {len(out_df)} rows ({len(feat_cols)} features) -> {out_path}")


if __name__ == "__main__":
    main()
