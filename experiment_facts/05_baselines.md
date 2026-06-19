# 05 - Baselines

## Baseline Methods

**Source:** `paper/sections/experiments.tex:14-18`

### ESM2+MLP

- **Description:** Frozen ESM2-650M embeddings + 2-layer MLP
- **Information:** Sequence only
- **Script:** `scripts/esm_mlp_baseline.py`
- **Results:** See 03_main_results.md

### MMseqs Label Transfer

- **Description:** Direct annotation copying from top sequence hit
- **Information:** Sequence only
- **Implementation:** `mmseqs/` module
- **Results:** See 03_main_results.md

### DeepGO-SE

- **Description:** ESM2 embeddings with semantic entailment reasoning over GO axioms
- **Information:** Sequence + GO text + GO hierarchy
- **Source:** Reproduced on our data using authors' released code
- **Results:** See 03_main_results.md

### Published Methods (for reference)

| Method | Information Used | Source |
|--------|------------------|--------|
| DeepGO | Sequence + GO hierarchy | Published |
| DeepGOPlus | Sequence + GO hierarchy | Published |
| ProteInfer | Sequence only | Published |

**Note:** Published results use different evaluation protocols.

## Information Available to Each Method

**Source:** `paper/sections/experiments.tex:46-61`

| Method | Sequence | GO Text | GO Hierarchy | PPI |
|--------|----------|---------|--------------|-----|
| ESM2+MLP | ✓ | - | - | - |
| MMseqs transfer | ✓ | - | - | - |
| DeepGO* | ✓ | - | ✓ | - |
| DeepGOPlus* | ✓ | - | ✓ | - |
| ProteInfer* | ✓ | - | - | - |
| DeepGO-SE | ✓ | ✓ | ✓ | - |
| UniHPG | ✓ | ✓ | ✓ | ✓ |

## Fairness Considerations

**Source:** `paper/sections/experiments.tex:6-10`

1. **Train/test separation:** Test proteins fully disjoint from training
2. **No test edges:** No test protein-GO edges appear during training
3. **Anchor retrieval:** Uses only training-set annotations
4. **PPI propagation:** Does not access test labels
5. **Text embeddings:** For test proteins, descriptions generated using only protein ID and organism name (no GO annotations)

## Verified Facts [VERIFIED]

- [x] ESM2+MLP uses frozen ESM2-650M embeddings
- [x] MMseqs transfer copies annotations from top sequence hit
- [x] DeepGO-SE reproduced on our data
- [x] All baselines evaluated on same test set (ind_test)
- [x] UniHPG uses more information (GO text, hierarchy, PPI)
