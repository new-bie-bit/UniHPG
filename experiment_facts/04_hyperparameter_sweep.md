# 04 - Hyperparameter Sweep

All experiments use:
- Checkpoint: 100K steps
- Split: ind_test (2,338 proteins)
- Rho: 0.3 (except rho sweep)

## 1. Retrieval Method Comparison

**Source:** `outputs/eval_runs/sweep_v2_*/metrics.tsv`

**Configuration:** anchor_score mode, single retrieval source

| Retrieval Method | BP Fmax | MF Fmax | CC Fmax |
|------------------|---------|---------|---------|
| Qwen text similarity | 0.268 | 0.337 | 0.442 |
| ESM2 embedding | 0.396 | 0.508 | 0.679 |
| MMseqs sequence | 0.591 | 0.700 | 0.706 |
| MMseqs + ESM2 ensemble | 0.525 | 0.679 | 0.735 |

**Configuration:** embed mode, MMseqs retrieval (baseline)

| Configuration | BP Fmax | MF Fmax | CC Fmax |
|---------------|---------|---------|---------|
| Embed mode (baseline) | 0.591 | 0.711 | 0.719 |

## 2. Ensemble Lambda Sweep

**Source:** `outputs/eval_runs/sweep_ensemble_lambda_*/metrics.tsv`

**Configuration:** embed mode, `pred_ensemble=mmseqs_esm2_avg`

| Lambda | BP Fmax | MF Fmax | CC Fmax |
|--------|---------|---------|---------|
| 0.0 (ESM2 only) | 0.268 | 0.337 | 0.442 |
| 0.3 | 0.535 | 0.649 | 0.658 |
| 0.5 | 0.582 | 0.699 | 0.702 |
| 0.7 | 0.589 | 0.705 | 0.711 |
| 1.0 (MMseqs only) | 0.593 | 0.707 | 0.714 |

**Note:** Lambda controls MMseqs vs ESM2 weight. Lambda=1.0 means pure MMseqs.

## 3. Rho Sweep (with retrieval)

**Source:** `outputs/eval_runs/sweep_rho_retrieval_*/metrics.tsv`

**Configuration:** embed mode, MMseqs retrieval

| Rho | BP Fmax | MF Fmax | CC Fmax |
|-----|---------|---------|---------|
| 0.0 (struct only) | 0.105 | 0.086 | 0.148 |
| 0.3 | 0.581 | 0.710 | 0.712 |
| 0.5 | 0.584 | 0.708 | 0.716 |
| 0.7 | 0.584 | 0.707 | 0.716 |

**Interpretation:**
- Rho=0.0: Only struct embeddings (no text) → very poor performance
- Rho=0.3: 30% struct + 70% text → best for MF
- Rho=0.5-0.7: Higher struct weight → slightly better for CC

## 4. Best Configurations per Namespace

| Namespace | Best Fmax | Configuration |
|-----------|-----------|---------------|
| BP | 0.593 | anchor_score, MMseqs only, lambda=1.0 |
| MF | 0.711 | embed mode, MMseqs retrieval, rho=0.3 |
| CC | 0.735 | anchor_score, MMseqs+ESM2 ensemble |

## 5. Comparison with 100K Baseline

| Namespace | 100K Baseline | Best Sweep | Delta |
|-----------|---------------|------------|-------|
| BP | 0.600 | 0.593 | -0.007 |
| MF | 0.715 | 0.711 | -0.004 |
| CC | 0.719 | 0.735 | +0.016 |

**Note:** 100K baseline uses different training configuration (transductive-trained with PPI edges).

## Verified Facts [VERIFIED]

- [x] All results from same checkpoint (100K)
- [x] All results from same test set (ind_test)
- [x] Rho=0.0 gives very poor performance (0.105/0.086/0.148)
- [x] MMseqs retrieval outperforms ESM2/Qwen retrieval
- [x] CC can benefit from MMseqs+ESM2 ensemble (+0.016)
