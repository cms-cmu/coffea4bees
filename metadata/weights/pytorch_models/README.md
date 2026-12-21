# PyTorch Models

Trained PyTorch model checkpoints (`.pkl`), training logs, and evaluation manifests used by `coffea4bees` classifiers. The `2023/` and `2024_HHUL/` subdirectories contain historical pre-CoReNet checkpoints retained for reference.

## Subdirectories

- [`2023/`](2023/): Models used in HIG-21-011 (`FvT_HCR+attention`, `SvB_HCR`, `SvB_MA_HCR+attention`, `SvB_MA_VHH/`) trained with C++ code and pre-UL (LO) $HH$ samples.
- [`2024_HHUL/`](2024_HHUL/): `SvB_HCR` and `SvB_MA_HCR+attention` models trained in Python with HIG-21-011 conditions and UL (NLO) $HH$ samples.
- [`2024_HHUL_all_kl/`](2024_HHUL_all_kl/): `SvB_ggF_all_kl` k-fold checkpoints (`result.json`, `states.pkl`) trained across all $\kappa_\lambda$ samples.
- [`FeynNet/`](FeynNet/): FeynNet classifier checkpoints (`Run3/`).
