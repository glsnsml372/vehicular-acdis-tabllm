param(
    [string]$InputData = "data/raw/sample_vehicular.parquet",
    [int]$PilotSize = 2000,
    [string]$ConfigPath = "configs/config.yaml"
)

$ErrorActionPreference = "Stop"

Write-Host "[1/5] Generating stratified 80/20 pilot splits..."
python src/data_prep/make_splits.py --input $InputData --config $ConfigPath --pilot-size $PilotSize

Write-Host "[2/5] Serializing tabular rows for TabLLM..."
python src/serialization/serialize_tabular.py --input $InputData --out data/processed/pilot_serialized.parquet --template kv

Write-Host "[3/5] Verifying memmap cache module import..."
python -c "import src.embeddings.cache_embeddings as ce; print('cache_embeddings OK:', ce.__name__)"

Write-Host "[4/5] Running fixed-head smoke checks (M1-M4, seed 42)..."
$pilotSplit = Get-ChildItem data/splits -Filter "pilot_*_repeat1_*.csv" | Select-Object -First 1
if (-not $pilotSplit) {
    throw "No pilot split CSV found in data/splits"
}

foreach ($exp in @("M1", "M2", "M3", "M4")) {
    python src/pipeline/fixed_head.py `
        --features $InputData `
        --split-csv $pilotSplit.FullName `
        --experiment $exp `
        --seed 42 `
        --config $ConfigPath `
        --out results/metrics/pilot
}

Write-Host "[5/5] Aggregating pilot metrics..."
python src/eval/summarize_results.py --metrics-dir results/metrics/pilot --out-dir results/tables/pilot
