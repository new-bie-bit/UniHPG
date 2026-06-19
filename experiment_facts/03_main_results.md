# 03 - Main Results

## Primary Results

**Configuration:**
- Checkpoint: 100K steps (`outputs/train_runs/baseline/checkpoints_step99999_100k_best`)
- Mode: `embed` (text-struct fusion)
- Retrieval: MMseqs (for struct_hat computation)
- Rho: 0.3
- Hierarchy post-processing: max

**Source:** `outputs/eval_runs/inductive_mmseqs_100k/metrics.tsv`

### UniHPG Results

| Namespace | Fmax | Threshold | AUPRC | N Proteins | N GO Terms |
|-----------|------|-----------|-------|------------|------------|
| BP | 0.600 | 0.49 | 0.554 | 1,800 | 21,312 |
| MF | 0.715 | 0.52 | 0.724 | 1,275 | 7,038 |
| CC | 0.719 | 0.52 | 0.746 | 1,479 | 2,903 |

## Baseline Results

**Source:** `paper/sections/experiments.tex:83-90`

### ESM2+MLP

| Namespace | Fmax | AUPRC |
|-----------|------|-------|
| BP | 0.309 | 0.234 |
| MF | 0.305 | 0.221 |
| CC | 0.515 | 0.479 |

### MMseqs Label Transfer

| Namespace | Fmax |
|-----------|------|
| BP | 0.449 |
| MF | 0.528 |
| CC | 0.562 |

### DeepGO-SE (reproduced)

| Namespace | Fmax | AUPRC | Smin |
|-----------|------|-------|------|
| BP | 0.382 | 0.350 | 11.01 |
| MF | 0.542 | 0.432 | 4.70 |
| CC | 0.595 | 0.523 | 4.21 |

### Published Results (for reference)

| Method | BP Fmax | MF Fmax | CC Fmax | Source |
|--------|---------|---------|---------|--------|
| DeepGO | 0.464 | 0.578 | 0.590 | Published |
| DeepGOPlus | 0.494 | 0.626 | 0.613 | Published |
| ProteInfer | 0.537 | 0.646 | 0.628 | Published |

**Note:** Published results use different evaluation protocols; direct comparison is approximate.

## Performance Gains

### UniHPG vs ESM2+MLP

| Namespace | Delta Fmax | Delta AUPRC |
|-----------|------------|-------------|
| BP | +0.291 | +0.320 |
| MF | +0.410 | +0.503 |
| CC | +0.204 | +0.267 |

### UniHPG vs MMseqs Transfer

| Namespace | Delta Fmax |
|-----------|------------|
| BP | +0.151 |
| MF | +0.187 |
| CC | +0.157 |

### UniHPG vs DeepGO-SE

| Namespace | Delta Fmax | Delta AUPRC |
|-----------|------------|-------------|
| BP | +0.218 | +0.204 |
| MF | +0.173 | +0.292 |
| CC | +0.124 | +0.223 |

## Evaluation Configuration

**Source:** `evalute/run_eval_paper.sh`, `evalute/evaluate_fmax_bce_HGAT.py`

| Parameter | Value | Description |
|-----------|-------|-------------|
| `--split_key` | `ind_test` | Inductive test split |
| `--inductive_pred_mode` | `embed` | Text-struct fusion mode |
| `--hierarchy_post_mode` | `max` | Max-pooling hierarchy enforcement |
| `--fusion_w_retrieval` | `0.0` | No retrieval score fusion |
| `--fusion_w_propagation` | `0.0` | No PPI propagation |
| `--rho` | `0.3` | Text-struct fusion weight |

## Verified Facts [VERIFIED]

- [x] UniHPG Fmax: BP=0.600, MF=0.715, CC=0.719
- [x] ESM2+MLP Fmax: BP=0.309, MF=0.305, CC=0.515
- [x] MMseqs Fmax: BP=0.449, MF=0.528, CC=0.562
- [x] DeepGO-SE Fmax: BP=0.382, MF=0.542, CC=0.595
- [x] All results from same test set (ind_test, 2338 proteins)
