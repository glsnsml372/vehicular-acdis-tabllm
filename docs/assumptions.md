# Protocol & Assumptions

- **Train/Test Split:** 80/20 stratified hold-out repeated across configured seeds, sharing identical `row_id` (`int64`) splits across M1-M4.
- **Leakage Control:** Scalers, UMAP, VAE, and feature selection must be fit strictly on `train` rows; `label` is excluded from serialized text.
- **RoBERTa Text Fields:** Document the exact vehicular/telemetry text columns selected once raw VeReMi_Extension / ToN-IoT schemas are inspected.
- **TabLLM Representation:** Extract intermediate hidden states (specify layer and pooling strategy in experiment logs) rather than classification logits.
- **Scale / Deviations:** If full VeReMi_Extension (~3.15M rows) or ToN-IoT (~2.69M rows) cannot run under local compute/RAM limits, record the exact stratified subset and justification in Experimental Setup.
