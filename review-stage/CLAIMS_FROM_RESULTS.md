# Claims from Results — UniHPG

**Generated**: 2026-05-15 (Auto Review Loop Termination)

## Supported Claims

### Claim 1: Text embeddings are the dominant performance driver
- **Evidence**: Removing text embeddings causes BP Fmax drop from 0.589 to 0.395 (-0.194, -33%)
- **Strength**: STRONG — consistent across all namespaces
- **Status**: ✅ Fully supported by ablation

### Claim 2: UniHPG outperforms sequence-only baselines
- **Evidence**: UniHPG (0.589/0.716/0.718) vs ESM2+MLP (0.309/0.305/0.515) = +28.0/+41.1/+20.3 Fmax
- **Strength**: STRONG — large margins
- **Status**: ✅ Fully supported
- **Caveat**: ESM2+MLP is a weak baseline; margins may shrink vs stronger baselines

### Claim 3: UniHPG achieves competitive performance with published methods
- **Evidence**: UniHPG BP=0.589 vs DeepGO 0.464, DeepGOPlus 0.494, ProteInfer 0.537
- **Strength**: MODERATE — published numbers may use different evaluation protocols
- **Status**: ✅ Supported with caveats

### Claim 4: Knowledge graph structure improves training-time representations
- **Evidence**: Transductive-trained (with PPI) outperforms inductive-trained (no PPI) by 2-6 Fmax points
- **Strength**: MODERATE — could also be due to larger training set (296K vs 63K proteins)
- **Status**: ✅ Supported, but confounded with training set size

### Claim 5: PPI propagation at inference time contributes negligibly
- **Evidence**: <0.001 Fmax difference with/without PPI propagation
- **Strength**: STRONG — consistent across all experiments
- **Status**: ✅ Fully supported

## Partially Supported Claims

### Claim 6: Hierarchy loss improves prediction quality
- **Evidence**: +0.041 BP Fmax in inductive-trained setting (0.548 → 0.589 when combined with other enhancements)
- **Strength**: WEAK — individual contribution is ~0 BP Fmax
- **Status**: ⚠️ Marginal, may be confounded with training split
- **Action**: Needs retrieval-difficulty analysis to determine if hierarchy helps on hard cases

### Claim 7: Hard negative mining improves prediction quality
- **Evidence**: +0.008 BP Fmax in inductive-trained setting (0.548 → 0.556)
- **Strength**: WEAK — within noise range
- **Status**: ⚠️ Marginal
- **Action**: Needs bootstrap confidence intervals

## Unsupported/Unverified Claims

### Claim 8: UniHPG meaningfully improves over retrieval-only baselines
- **Evidence**: +0.002 BP, +0.011 MF, +0.003 CC over MMseqs retrieval-only
- **Strength**: VERY WEAK — within noise
- **Status**: ❌ Not supported by current evidence
- **Action**: CRITICAL — needs retrieval-difficulty analysis. If UniHPG wins on hard cases (<30% sequence identity), this claim becomes supported.

## Recommended Paper Framing

Based on the evidence, the paper should be framed as:

**Primary contribution**: A systematic analysis of what drives performance in knowledge-graph-based protein function prediction, using UniHPG as the experimental platform.

**Secondary contribution**: A text-enhanced KG framework that achieves competitive performance through the combination of language model embeddings and anchor-based retrieval.

**Key finding**: Text embeddings and retrieval are the primary performance drivers; graph-based training enhancements (hierarchy, hard negatives) and inference-time propagation provide marginal or negligible improvements.

This framing is honest, supported by evidence, and provides genuine value to the field by redirecting effort toward the components that actually matter.
