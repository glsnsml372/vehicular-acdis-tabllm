import argparse
import json
from pathlib import Path
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate M1-M4 repeat metrics into comparison tables.")
    parser.add_argument("--metrics-dir", default="results/metrics", help="Directory with per-seed JSON files")
    parser.add_argument("--out-dir", default="results/tables", help="Output directory for CSV/Markdown tables")
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    records = []
    for path in sorted(metrics_dir.glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))

    if not records:
        raise FileNotFoundError(f"No metric JSON files found in {metrics_dir}")

    df = pd.DataFrame(records)
    metric_cols = [
        c
        for c in ("precision", "recall", "f1", "macro_f1", "fpr", "auc", "inference_time_ms_per_sample")
        if c in df.columns
    ]

    summary = df.groupby("experiment")[metric_cols].agg(["mean", "std"]).round(4)
    summary.columns = [f"{col}_{stat}" for col, stat in summary.columns]
    summary = summary.reset_index()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "m1_m4_summary.csv"
    md_path = out_dir / "m1_m4_summary.md"

    summary.to_csv(csv_path, index=False)
    md_path.write_text(summary.to_markdown(index=False), encoding="utf-8")
    print(f"Saved summary tables -> {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
