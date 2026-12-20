import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def save_memmap_cache(
    out_dir: Path,
    name: str,
    row_ids: np.ndarray,
    embeddings: np.ndarray,
    dtype: str = "float16",
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    row_ids = np.asarray(row_ids, dtype=np.int64)
    emb = np.asarray(embeddings, dtype=np.float16 if dtype == "float16" else np.float32)

    if len(row_ids) != emb.shape[0]:
        raise ValueError(f"Alignment mismatch: {len(row_ids)} row_ids vs {emb.shape[0]} embeddings")
    if len(np.unique(row_ids)) != len(row_ids):
        raise ValueError("Duplicate row_id values detected in embedding cache")

    data_path = out_dir / f"{name}.dat"
    ids_path = out_dir / f"{name}_row_ids.npy"
    meta_path = out_dir / f"{name}_meta.json"

    mm = np.memmap(data_path, mode="w+", dtype=emb.dtype, shape=emb.shape)
    mm[:] = emb
    mm.flush()
    del mm

    np.save(ids_path, row_ids)

    meta = {
        "name": name,
        "shape": list(emb.shape),
        "dtype": str(emb.dtype),
        "data_file": str(data_path),
        "row_ids_file": str(ids_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_memmap_cache(meta_path: Path) -> tuple[np.ndarray, np.memmap]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    row_ids = np.load(meta["row_ids_file"])
    shape = tuple(meta["shape"])
    mm = np.memmap(meta["data_file"], mode="r", dtype=np.dtype(meta["dtype"]), shape=shape)
    return row_ids, mm


def main() -> None:
    parser = argparse.ArgumentParser(description="Build aligned float16 memmap embedding caches.")
    parser.add_argument("--input", required=True, help="CSV/Parquet containing row_id and embedding columns")
    parser.add_argument("--out-dir", default="data/cache/embeddings", help="Cache output directory")
    parser.add_argument("--name", required=True, help="Cache prefix, e.g. tabllm_pilot_10k")
    parser.add_argument("--prefix", default="emb_", help="Embedding column prefix")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    args = parser.parse_args()

    in_path = Path(args.input)
    df = pd.read_parquet(in_path) if in_path.suffix == ".parquet" else pd.read_csv(in_path)

    if "row_id" not in df.columns:
        raise ValueError("Input must contain 'row_id' for M1-M4 alignment")

    emb_cols = [c for c in df.columns if c.startswith(args.prefix)]
    if not emb_cols:
        raise ValueError(f"No embedding columns found with prefix '{args.prefix}'")

    meta = save_memmap_cache(
        out_dir=Path(args.out_dir),
        name=args.name,
        row_ids=df["row_id"].to_numpy(),
        embeddings=df[emb_cols].to_numpy(),
        dtype=args.dtype,
    )
    print(f"Cached {meta['name']} -> shape={meta['shape']} dtype={meta['dtype']}")


if __name__ == "__main__":
    main()
