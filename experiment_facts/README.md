# Experiment Facts - UniHPG

This directory contains verified experimental facts for the UniHPG paper.
Each document lists only facts without interpretation or conclusions.

## Document Index

| Document | Content | Status |
|----------|---------|--------|
| [01_model_architecture.md](01_model_architecture.md) | Model structure, scoring, training | Verified |
| [02_dataset.md](02_dataset.md) | Dataset statistics, splits | Verified |
| [03_main_results.md](03_main_results.md) | Primary evaluation results | Verified |
| [04_hyperparameter_sweep.md](04_hyperparameter_sweep.md) | Systematic hyperparameter tuning | Verified |
| [05_baselines.md](05_baselines.md) | Baseline methods and comparisons | Verified |
| [06_coverage_stratification.md](06_coverage_stratification.md) | Performance by sequence coverage | Verified |

## Tables (CSV)

| File | Content |
|------|---------|
| [tables/main_results.csv](tables/main_results.csv) | Main results Fmax/AUPRC/Smin |
| [tables/hyperparameter_sweep.csv](tables/hyperparameter_sweep.csv) | All sweep configurations |
| [tables/coverage_stratification.csv](tables/coverage_stratification.csv) | Performance by coverage stratum |

## How to Use

- Each fact has a **source** indicating where it comes from
- Facts marked **[VERIFIED]** have been independently checked
- Facts marked **[PENDING]** await verification
- Numbers are taken directly from evaluation outputs, not manually entered

## Sources

- Evaluation scripts: `evalute/evaluate_fmax_bce_HGAT.py`
- Training scripts: `train/train_bce.py`, `train/run_bce_ddp.sh`
- Bootstrap CI: `scripts/bootstrap_ci_eval.py`
- Output directories: `outputs/eval_runs/`
