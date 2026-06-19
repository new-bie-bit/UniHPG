# Hyperparameter Sweep Final Report

## Executive Summary

We conducted systematic hyperparameter tuning across three dimensions:
1. Retrieval weight combinations
2. Ensemble lambda values
3. Rho (text-struct fusion ratio)

**Key Finding:** The current baseline configuration (embed mode, MMseqs retrieval, rho=0.3) is near-optimal. Minor improvements possible for CC namespace (+0.016 Fmax).

## Detailed Results

### 1. Retrieval Weight Combinations

| Configuration | BP | MF | CC | Notes |
|--------------|----|----|-----|-------|
| **Baseline embed (MMseqs)** | **0.591** | **0.711** | **0.719** | Current best |
| Anchor score (MMseqs) | 0.591 | 0.700 | 0.706 | Similar to embed |
| Anchor score (ESM2) | 0.396 | 0.508 | 0.679 | Weaker |
| Anchor score (Qwen) | 0.268 | 0.337 | 0.442 | Weakest |
| Anchor score (MMseqs+ESM2) | 0.525 | 0.679 | **0.735** | Best CC |
| Embed fusion (w=0.3) | 0.591 | 0.711 | 0.719 | No improvement |

**Interpretation:**
- Embed mode with MMseqs retrieval is optimal for BP/MF
- MMseqs+ESM2 ensemble achieves best CC (0.735, +0.016 over baseline)
- Qwen text similarity retrieval is weakest (only 0.268/0.337/0.442)
- Embed fusion (fusion_w_retrieval=0.3) provides no improvement

### 2. Ensemble Lambda Sweep

| Lambda | BP | MF | CC |
|--------|----|----|-----|
| 0.0 (ESM2 only) | 0.268 | 0.337 | 0.442 |
| 0.3 | 0.535 | 0.649 | 0.658 |
| 0.5 | 0.582 | 0.699 | 0.702 |
| 0.7 | 0.589 | 0.705 | 0.711 |
| **1.0 (MMseqs only)** | **0.593** | **0.707** | **0.714** |

**Interpretation:**
- MMseqs retrieval is more effective than ESM2 retrieval
- Lambda=1.0 (pure MMseqs) performs best
- ESM2 retrieval alone is weak (0.268/0.337/0.442)

### 3. Rho with Retrieval Enabled

| Rho | BP | MF | CC |
|-----|----|----|-----|
| 0.0 (struct only) | 0.105 | 0.086 | 0.148 |
| **0.3** | **0.581** | **0.710** | 0.712 |
| 0.5 | 0.584 | 0.708 | **0.716** |
| 0.7 | 0.584 | 0.707 | 0.716 |

**Interpretation:**
- Text embedding is the dominant performance driver (rho=0.0 gives only 0.105/0.086/0.148)
- Rho=0.3 is optimal for MF
- Rho=0.5-0.7 slightly better for CC (+0.004)
- Default rho=0.3 is reasonable

## Best Configurations

| Namespace | Best Fmax | Configuration |
|-----------|-----------|---------------|
| BP | 0.593 | Anchor score, MMseqs only, lambda=1.0 |
| MF | 0.711 | Embed mode, MMseqs retrieval, rho=0.3 |
| CC | 0.735 | Anchor score, MMseqs+ESM2 ensemble |

## Comparison with 100K Checkpoint

| Namespace | 100K Checkpoint | Best Sweep | Delta |
|-----------|-----------------|------------|-------|
| BP | 0.600 | 0.593 | -0.007 |
| MF | 0.715 | 0.711 | -0.004 |
| CC | 0.719 | 0.735 | +0.016 |

**Note:** 100K checkpoint uses different training configuration (transductive-trained with PPI edges).

## Recommendations

1. **Keep current baseline** (embed mode, MMseqs retrieval, rho=0.3) for BP/MF
2. **Consider per-namespace optimization** for CC improvement (+0.016 Fmax)
3. **MMseqs retrieval** is more effective than ESM2 or Qwen retrieval
4. **Text embedding** is the dominant performance driver

## Bootstrap CI Status

Running bootstrap CI on best configuration (embed mode, MMseqs retrieval, rho=0.3):
- Point estimates: BP 0.581, MF 0.710, CC 0.712
- Bootstrap CI will provide 95% confidence intervals

## Next Steps

1. Complete bootstrap CI analysis
2. Update paper with hyperparameter analysis
3. Consider per-namespace optimization in paper
4. Run statistical significance tests between configurations
