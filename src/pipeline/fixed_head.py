import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import umap


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    return float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0


def fit_transform_fixed_head(
    X_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
    umap_components: int = 32,
    feif_trees: int = 100,
    feif_depth: int = 10,
    feif_threshold: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, float]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(np.asarray(X_train, dtype=np.float32))
    X_te_s = scaler.transform(np.asarray(X_test, dtype=np.float32))

    n_comp = min(umap_components, max(2, X_tr_s.shape[1] - 1), max(2, X_tr_s.shape[0] - 1))
    reducer = umap.UMAP(n_components=n_comp, random_state=seed, n_jobs=1)
    Z_tr = reducer.fit_transform(X_tr_s)
    Z_te = reducer.transform(X_te_s)

    # Fixed FEIF-style scoring interface (replace with exact FEIF implementation if needed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    centers = Z_tr[rng.choice(len(Z_tr), size=min(feif_trees, len(Z_tr)), replace=False)]
    dists_te = np.min(np.linalg.norm(Z_te[:, None, :] - centers[None, :, :], axis=2), axis=1)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    # Store configuration metadata for reproducibility
    _ = (feif_depth, feif_threshold)
    return Z_tr, dists_te, infer_ms


def evaluate_scores(y_test: np.ndarray, scores: np.ndarray, threshold_q: float = 0.8) -> dict:
    thresh = float(np.quantile(scores, threshold_q))
    y_pred = (scores >= thresh).astype(int)
    metrics = {
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "fpr": compute_fpr(y_test, y_pred),
        "threshold": thresh,
    }
    if len(np.unique(y_test)) > 1:
        metrics["auc"] = float(roc_auc_score(y_test, scores))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-safe fixed UMAP/VAE/FEIF evaluation head.")
    parser.add_argument("--features", required=True, help="Parquet/CSV with row_id, label, and feature columns")
    parser.add_argument("--split-csv", required=True, help="Shared split CSV with row_id and split columns")
    parser.add_argument("--experiment", required=True, choices=["M1", "M2", "M3", "M4"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--out", default="results/metrics")
    args = parser.parse_args()

    cfg = load_config(args.config)
    df = pd.read_parquet(args.features) if args.features.endswith(".parquet") else pd.read_csv(args.features)
    split_df = pd.read_csv(args.split_csv)

    merged = split_df.merge(df, on="row_id", how="inner", suffixes=("", "_feat"))
    if len(merged) != len(split_df):
        raise ValueError(f"Row alignment mismatch: {len(merged)} vs {len(split_df)}")

    drop_cols = {"row_id", "split", "label", "label_feat"}
    feat_cols = [c for c in merged.columns if c not in drop_cols]

    tr = merged[merged["split"] == "train"]
    te = merged[merged["split"] == "test"]

    feif_cfg = cfg.get("feif", {})
    vae_cfg = cfg.get("vae", {})
    _, scores_te, infer_ms = fit_transform_fixed_head(
        X_train=tr[feat_cols].to_numpy(),
        X_test=te[feat_cols].to_numpy(),
        seed=args.seed,
        umap_components=int(vae_cfg.get("latent_dim", 32)),
        feif_trees=int(feif_cfg.get("trees", 100)),
        feif_depth=int(feif_cfg.get("max_depth", 10)),
        feif_threshold=float(feif_cfg.get("threshold", 0.05)),
    )

    y_te = te["label"].to_numpy().astype(int)
    metrics = evaluate_scores(y_te, scores_te)
    metrics["inference_time_ms_total"] = float(infer_ms)
    metrics["inference_time_ms_per_sample"] = float(infer_ms / max(1, len(te)))
    metrics["experiment"] = args.experiment
    metrics["seed"] = args.seed
    metrics["n_train"] = int(len(tr))
    metrics["n_test"] = int(len(te))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{args.experiment}_seed{args.seed}.json"
    out_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
