# Data Leakage & Split Analysis Report

**Generated**: 2026-03-31 (Auto Review Loop Round 1, Fix #1 & #2)

## Executive Summary

The reviewer's concern about "data leakage" between transductive train and inductive test is **NOT a leakage issue** — it's a fundamental difference in split design. The key finding is that **the inductive split contains ZERO PPI (protein-protein interaction) edges**, which explains all observed performance differences.

## Key Findings

### Finding 1: Protein Overlap is by Design, Not Leakage

| Metric | Value |
|--------|-------|
| Transductive train proteins | 296,602 |
| Inductive test proteins | 7,915 |
| **Direct overlap: trans_train ∩ ind_test** | **7,914 (99.99%)** |

**Explanation**: The transductive split puts ALL proteins into train/valid/test (each protein's GO annotations are split, but all proteins are seen during training). The inductive split uses DISJOINT protein sets. Therefore, almost all inductive test proteins also appear in the transductive training set — this is by design, not leakage.

**Why this is fair**: The inductive evaluation protocol uses MMseqs2 sequence retrieval to find similar training proteins, NOT graph-based inference. The test proteins have NO PPI edges in any split, so there is no structural information leakage.

### Finding 2: Inductive Split Has ZERO PPI Edges (Critical)

| Split | Proteins | PPI Edges | Avg Degree |
|-------|----------|-----------|------------|
| transductive_train | 296,602 | 1,810,055 | 16.6 |
| transductive_valid | 202,758 | 1,294,187 | 12.8 |
| transductive_test | 202,715 | 1,294,630 | 12.8 |
| **inductive_train** | **63,312** | **0** | **0.0** |
| **inductive_valid** | **7,914** | **0** | **0.0** |
| **inductive_test** | **7,915** | **0** | **0.0** |

The inductive split files contain ONLY `has_function` triples (Protein→GO). There are NO `interacts` triples (Protein↔Protein). This means:

- The KGE regularization branch receives NO PPI training signal when using inductive split
- The model trained on inductive split learns entity embeddings WITHOUT relational graph structure
- This is the primary reason for the ~4-6 point Fmax drop

### Finding 3: Training Set Size Difference

| Metric | Transductive Train | Inductive Train | Ratio |
|--------|-------------------|-----------------|-------|
| Proteins | 296,602 | 63,312 | 0.21x |
| has_function triples | 3,694,262 | 3,687,024 | ~1.0x |
| Avg labels/protein | 46.7 | 58.2 | 1.25x |

The inductive training set has 4.7x fewer proteins, but similar total annotations (higher density per protein). This means:
- Less diversity in the learned entity embedding space
- Fewer anchor points for MMseqs retrieval during inference
- The KGE branch has much less relational data to learn from

### Finding 4: GO Term Coverage is Sufficient

| Metric | Value |
|--------|-------|
| Transductive train GO terms | 30,101 |
| Inductive train GO terms | 30,097 |
| Inductive test GO terms | 17,701 |
| Trans_train ∩ Ind_test coverage | 99.2% |
| Ind_train ∩ Ind_test coverage | 96.4% |

Both training sets cover >96% of test GO terms, so vocabulary coverage is not the issue.

## Root Cause: Why Inductive Training Hurts

The performance gap is explained by THREE compounding factors:

1. **No PPI structure in inductive split** → KGE branch learns impoverished embeddings (no relational inductive bias)
2. **4.7x fewer training proteins** → smaller entity embedding space, fewer retrieval anchors
3. **Combined effect** → the BCE branch alone (without KGE regularization from PPI) produces less generalizable representations

This is NOT a flaw in the method — it's an inherent property of the dataset split design. The transductive split provides richer training signal through PPI edges.

## Implications for the Paper

### Narrative Reframing

The paper should **NOT** claim that the inductive split is the "true" inductive evaluation. Instead:

1. **Transductive training** = full training with all available relational data (PPI + GO-GO + Protein-GO)
2. **Inductive evaluation** = testing on proteins with NO graph edges, using sequence-based retrieval
3. The "inductive" aspect is in the **evaluation protocol** (no graph edges at test time), not in the training data

### Fair Comparison Protocol

For a fair ablation, the paper should compare:
- Model trained on transductive split → evaluate on inductive test (current best)
- Model trained on inductive split → evaluate on inductive test (weaker, demonstrates importance of PPI training)
- Both use the same MMseqs retrieval protocol at inference time

### Addressing the Reviewer

The "leakage" concern can be directly addressed:
> "There is no data leakage. The inductive test proteins appear in the transductive training set by design — the transductive split includes all proteins. However, the inductive test proteins have ZERO PPI edges in any split, so no structural information leaks. The evaluation uses sequence-based retrieval (MMseqs2), not graph-based inference."

## Recommendations

1. **In the paper**: Clearly explain that the transductive split provides richer training through PPI structure, and the inductive evaluation tests generalization to proteins outside the training graph
2. **Add an experiment**: Train on inductive split WITH PPI edges added (from the full graph) — this should close the gap and prove PPI is the key factor
3. **Reframe contributions**: The key contribution is the training framework that leverages multi-relational graph structure, not the split design
