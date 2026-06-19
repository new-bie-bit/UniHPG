# Baseline Fairness Table

| Method | Input Features | Uses Homology DB | Uses Text/PLM | Uses KG/GO Structure | Coverage | Trained on Same Split | Eval Script | Notes |
|--------|---------------|------------------|---------------|----------------------|----------|----------------------|-------------|-------|
| **UniHPG** | Text embeddings (Qwen3-VL) + KG embeddings | No (MMseqs for retrieval only) | Yes (frozen Qwen3-VL 4096-dim) | Yes (DistMult on Protein-GO KG) | 100% (2338/2338) | Yes (transductive train, inductive test) | Same (evaluate_fmax_bce_HGAT.py) | Our method |
| **DeepGO-SE** | Sequence (ESM-2 embeddings) | No | Yes (ESM-2, not text) | No | 100% (2338/2338) | Yes (same ind_test) | Separate (parse_deepgo_se_results.py) | Reproduced from published model |
| **MMseqs** | Sequence (amino acid) | Yes (training set as DB) | No | No | 100% (2338/2338) | Yes (same ind_test) | Same (evaluate_fmax_bce_HGAT.py, anchor_score mode) | Sequence similarity label transfer |
| **DIAMOND** | Sequence (amino acid) | Yes (training set as DB) | No | No | **76-80%** (BP: 1366/1800, MF: 1019/1275, CC: 1123/1479) | Yes (same ind_test) | Separate (diamond_metrics.json) | Only predicts for proteins with homologs |

## Key Fairness Considerations

### 1. Coverage Difference
- DIAMOND only covers 76-80% of test proteins (those with sequence homologs in training set)
- UniHPG, DeepGO-SE, and MMseqs cover 100%
- **Fair comparison requires reporting both full-set and matched-subset metrics**

### 2. Input Feature Differences
- UniHPG uses **text descriptions** (Qwen3-VL) — function-aware embeddings
- DeepGO-SE uses **ESM-2 sequence embeddings** — structure-aware but not text
- MMseqs/DIAMOND use **raw sequence** — no learned representations
- **Not a controlled comparison of architectures alone**

### 3. Training Data
- All methods trained/operated on the same SwissProt-derived dataset
- GO annotations from the same ontology version
- PPI data from STRING (UniHPG only)

### 4. Evaluation Protocol
- UniHPG and MMseqs evaluated with same script (evaluate_fmax_bce_HGAT.py)
- DeepGO-SE evaluated with separate script (parse_deepgo_se_results.py)
- DIAMOND evaluated with separate script (diamond generation)
- **Fmax computation may differ (macro vs micro, threshold sweep granularity)**

## Recommendations for Paper

1. **Report DIAMOND on full test set** (assigning 0 to uncovered proteins) alongside matched-subset results
2. **Add a column to main results table** showing n_matched for each method
3. **Explicitly state Fmax variant** in Methods section
4. **Add this fairness table** as supplementary material
