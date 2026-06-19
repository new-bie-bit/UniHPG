# Hyperparameter Sweep Summary

## 1. Retrieval Weight Combinations (v2)

| Configuration | BP | MF | CC |
|--------------|----|----|-----|
| **Baseline embed (MMseqs)** | **0.591** | **0.711** | **0.719** |
| Anchor score (MMseqs) | 0.591 | 0.700 | 0.706 |
| Anchor score (ESM2) | 0.396 | 0.508 | 0.679 |
| Anchor score (Qwen) | 0.268 | 0.337 | 0.442 |
| Anchor score (MMseqs+ESM2) | 0.525 | 0.679 | **0.735** |
| Embed fusion (w=0.3) | 0.591 | 0.711 | 0.719 |

**Key Finding:** Embed mode with MMseqs retrieval (for struct_hat) is optimal for BP/MF. MMseqs+ESM2 ensemble achieves best CC (0.735).

## 2. Ensemble Lambda Sweep

| Lambda | BP | MF | CC |
|--------|----|----|-----|
| 0.0 (ESM2 only) | 0.268 | 0.337 | 0.442 |
| 0.3 | 0.535 | 0.649 | 0.658 |
| 0.5 | 0.582 | 0.699 | 0.702 |
| 0.7 | 0.589 | 0.705 | 0.711 |
| **1.0 (MMseqs only)** | **0.593** | **0.707** | **0.714** |

**Key Finding:** MMseqs retrieval is more effective than ESM2 retrieval. Lambda=1.0 (pure MMseqs) performs best.

## 3. Rho with Retrieval Enabled

| Rho | BP | MF | CC |
|-----|----|----|-----|
| 0.0 (struct only) | 0.105 | 0.086 | 0.148 |
| **0.3** | **0.581** | **0.710** | 0.712 |
| 0.5 | 0.584 | 0.708 | **0.716** |
| 0.7 | 0.584 | 0.707 | 0.716 |

**Key Finding:** Text embedding is the dominant performance driver. Rho=0.3 is optimal for MF, rho=0.5-0.7 for CC.

## 4. Best Configurations

- **BP:** 0.593 (anchor_score, MMseqs only, lambda=1.0)
- **MF:** 0.711 (embed mode, MMseqs retrieval, rho=0.3)
- **CC:** 0.735 (anchor_score, MMseqs+ESM2 ensemble)

## 5. Recommendations

1. **Use embed mode** for BP/MF (current baseline)
2. **Consider MMseqs+ESM2 ensemble** for CC improvement (+0.016)
3. **Keep rho=0.3** as default (optimal for MF, close to optimal for CC)
4. **MMseqs retrieval** is more effective than ESM2 or Qwen retrieval

## 6. Next Steps

1. Run bootstrap CI on best configurations
2. Update paper with hyperparameter analysis
3. Consider per-namespace optimization (different configs for BP/MF/CC)
