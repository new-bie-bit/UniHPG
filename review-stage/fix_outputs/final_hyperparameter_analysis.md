# Final Hyperparameter Analysis

## Summary of All Sweep Results

### 1. Retrieval Weight Combinations

| Configuration | BP | MF | CC | Notes |
|--------------|----|----|-----|-------|
| **Baseline embed (MMseqs)** | **0.591** | **0.711** | **0.719** | Current best |
| Anchor score (MMseqs) | 0.591 | 0.700 | 0.706 | Similar to embed |
| Anchor score (ESM2) | 0.396 | 0.508 | 0.679 | Weaker |
| Anchor score (Qwen) | 0.268 | 0.337 | 0.442 | Weakest |
| Anchor score (MMseqs+ESM2) | 0.525 | 0.679 | **0.735** | Best CC |
| Embed fusion (w=0.3) | 0.591 | 0.711 | 0.719 | No improvement |

**Key Finding:** Embed mode with MMseqs retrieval is optimal for BP/MF. MMseqs+ESM2 ensemble achieves best CC (0.735, +0.016 over baseline).

### 2. Ensemble Lambda Sweep

| Lambda | BP | MF | CC |
|--------|----|----|-----|
| 0.0 (ESM2 only) | 0.268 | 0.337 | 0.442 |
| 0.3 | 0.535 | 0.649 | 0.658 |
| 0.5 | 0.582 | 0.699 | 0.702 |
| 0.7 | 0.589 | 0.705 | 0.711 |
| **1.0 (MMseqs only)** | **0.593** | **0.707** | **0.714** |

**Key Finding:** MMseqs retrieval is more effective than ESM2 retrieval. Lambda=1.0 (pure MMseqs) performs best.

### 3. Rho with Retrieval Enabled

| Rho | BP | MF | CC |
|-----|----|----|-----|
| 0.0 (struct only) | 0.105 | 0.086 | 0.148 |
| **0.3** | **0.581** | **0.710** | 0.712 |
| 0.5 | 0.584 | 0.708 | **0.716** |
| 0.7 | 0.584 | 0.707 | 0.716 |

**Key Finding:** Text embedding is the dominant performance driver. Rho=0.3 is optimal for MF, rho=0.5-0.7 for CC.

## Best Configurations

- **BP:** 0.593 (anchor_score, MMseqs only, lambda=1.0)
- **MF:** 0.711 (embed mode, MMseqs retrieval, rho=0.3)
- **CC:** 0.735 (anchor_score, MMseqs+ESM2 ensemble)

## Recommendations for Paper

1. **Use embed mode** for BP/MF (current baseline)
2. **Consider per-namespace optimization** for CC improvement (+0.016)
3. **Keep rho=0.3** as default (optimal for MF, close to optimal for CC)
4. **MMseqs retrieval** is more effective than ESM2 or Qwen retrieval

## Bootstrap CI Status

Running bootstrap CI on best configuration (embed mode, MMseqs retrieval, rho=0.3):
- BP: 0.581 (point estimate)
- MF: 0.710 (point estimate)
- CC: 0.712 (point estimate)

Bootstrap CI will provide 95% confidence intervals for these estimates.

## Next Steps

1. Complete bootstrap CI analysis
2. Update paper with hyperparameter analysis
3. Consider per-namespace optimization in paper
4. Run statistical significance tests between configurations
