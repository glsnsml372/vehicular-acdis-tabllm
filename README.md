<<<<<<< HEAD
# Multi-Feature Fusion for Anomaly Detection in Vehicular Networks (RoBERTa + TCN + TabLLM)

Reproduction of the A-CIDS baseline (Frimpong et al., 2025) and a triple-fusion extension (**RoBERTa + TCN + TabLLM**) for vehicular fog computing networks.

## Reference Paper
- Frimpong et al. (2025). *An adaptive collaborative intrusion detection system for vehicular fog computing networks*. Engineering Applications of Artificial Intelligence, Vol. 158, Article 111563. DOI: `10.1016/j.engappai.2025.111563`

## Experiments
- **M1 (Baseline):** RoBERTa + TCN (A-CIDS reproduction)
- **M2:** RoBERTa + TabLLM
- **M3:** TCN + TabLLM
- **M4 (Proposed):** RoBERTa + TCN + TabLLM (triple fusion)

## Team & Responsibilities
- **Gülşen İsmailoğlu:** Literature review (A-CIDS, RoBERTa, TCN), original 80/20 split protocol & session/vehicle ordering (`src/data_prep/`), M1 reproduction (`src/models/roberta_tcn/`), fixed UMAP/VAE/FEIF integration & M3 experiment, three-level comparison tables (paper vs. M1 vs. M2–M4), IEEE paper (*Introduction, Related Work, Experimental Setup, References*).
- **Gülsüm Aydın:** Literature review (TabLLM & triple fusion), tabular serialization (`src/serialization/`), TabLLM intermediate embedding extraction (`src/models/tabllm/`), M2 & M4 experiments, evaluation metrics (Precision, Recall, F1-score, Macro-F1, FPR, inference time) & cost analysis, IEEE paper (*Proposed Method, Results and Discussion, architecture diagram*).

## Compute & Reproducibility Strategy
- **Offline embedding cache:** Extract TabLLM intermediate embeddings once with aligned `row_id` keys and store them as `float16`/memmap artifacts so M2–M4 reuse cached representations across epochs.
- **Pilot-first validation:** Verify serialization, alignment, and pipeline end-to-end on a stratified subset before full-scale runs; use smaller batch sizes, `max_length` caps, and `fp16`/checkpointing on RTX 3050 + i5.
- **Leakage guard:** Fit scaling, UMAP, VAE, and feature selection strictly on `train` splits; never use `test` for tuning or selection.
- **Fixed components:** Keep UMAP, VAE (`latent_dim=32`), and FEIF (`100` trees, `max_depth=10`, `threshold=0.05`) fixed across M1–M4.

## Setup
```bash
git clone [https://github.com/glsnsml372/vehicular-acdis-tabllm.git](https://github.com/glsnsml372/vehicular-acdis-tabllm.git)
cd vehicular-acdis-tabllm
python -m venv venv
.\venv\Scripts\Activate.ps1
=======
# vehicular-acdis-tabllm
>>>>>>> fc5d6dbd3ccdcc4053fa7c49a4836acdd3b5ac2a
