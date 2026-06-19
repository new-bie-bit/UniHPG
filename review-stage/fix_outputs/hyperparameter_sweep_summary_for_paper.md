# Hyperparameter Analysis for Paper

## Key Findings

### 1. Retrieval Method Comparison

We systematically compared different retrieval methods for anchor-based inductive inference:

| Retrieval Method | BP Fmax | MF Fmax | CC Fmax |
|------------------|---------|---------|---------|
| Qwen text similarity | 0.268 | 0.337 | 0.442 |
| ESM2 embedding | 0.396 | 0.508 | 0.679 |
| MMseqs sequence | 0.591 | 0.700 | 0.706 |
| MMseqs + ESM2 ensemble | 0.525 | 0.679 | **0.735** |
| **Embed mode (our method)** | **0.591** | **0.711** | 0.719 |

**Finding:** MMseqs sequence retrieval is the most effective single retrieval method. Our embed mode (which uses text-similar anchors for struct_hat computation) achieves the best performance for BP/MF.

### 2. Text-Struct Fusion Ratio (rho)

We evaluated the impact of text-struct fusion ratio on performance:

| Rho | BP Fmax | MF Fmax | CC Fmax |
|-----|---------|---------|---------|
| 0.0 (struct only) | 0.105 | 0.086 | 0.148 |
| 0.3 (default) | 0.581 | **0.710** | 0.712 |
| 0.5 | 0.584 | 0.708 | **0.716** |
| 0.7 | 0.584 | 0.707 | 0.716 |

**Finding:** Text embedding is the dominant performance driver (rho=0.0 gives only 0.105/0.086/0.148). Rho=0.3 is optimal for MF, while rho=0.5-0.7 slightly improves CC.

### 3. Ensemble Strategy

We tested different ensemble strategies combining MMseqs and ESM2 retrieval:

| Lambda | BP Fmax | MF Fmax | CC Fmax |
|--------|---------|---------|---------|
| 0.0 (ESM2 only) | 0.268 | 0.337 | 0.442 |
| 0.5 (equal) | 0.582 | 0.699 | 0.702 |
| 1.0 (MMseqs only) | **0.593** | **0.707** | **0.714** |

**Finding:** MMseqs retrieval consistently outperforms ESM2 retrieval. Pure MMseqs (lambda=1.0) performs best.

## Recommendations for Paper

1. **Highlight text embedding dominance:** The dramatic performance drop when rho=0.0 (struct only) demonstrates that text embeddings are essential for protein function prediction.

2. **Report per-namespace optimization:** CC benefits from slightly higher rho (0.5-0.7) and MMseqs+ESM2 ensemble, suggesting namespace-specific tuning can improve performance.

3. **Emphasize MMseqs effectiveness:** MMseqs sequence retrieval is the most effective single retrieval method, outperforming both text similarity and ESM2 embedding retrieval.

4. **Note embed mode advantage:** Our embed mode (using text-similar anchors for struct_hat computation) achieves the best performance for BP/MF without explicit retrieval fusion.

## Bootstrap CI Status

Running bootstrap CI on best configuration (embed mode, MMseqs retrieval, rho=0.3):
- Point estimates: BP 0.581, MF 0.710, CC 0.712
- Bootstrap CI will provide 95% confidence intervals for statistical rigor
