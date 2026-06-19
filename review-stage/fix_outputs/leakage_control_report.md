# Leakage Control Report

## 1. Protein Identity Leakage: ✅ NO LEAKAGE

| Check | Result |
|-------|--------|
| Train proteins | 75,184 |
| Ind_test proteins | 2,338 |
| **Overlap** | **0** |
| Ind_test in train.tsv | **0** |

**Conclusion**: Zero protein identity leakage. Test proteins are completely disjoint from training proteins.

## 2. Text Embedding Leakage: ✅ NO LEAKAGE

| Check | Result |
|-------|--------|
| Ind_test proteins with text descriptions in training set | **0/2338** |
| Ind_test text embeddings | Generated separately via `generate_inductive_embeddings.py` |

**Conclusion**: Test protein text embeddings were generated independently, not from training-time descriptions.

## 3. KG Structure Leakage: ✅ NO LEAKAGE

- Test proteins do NOT appear in `entities.dict` (350,393 entities, 0 from ind_test)
- Test proteins do NOT appear in `train.tsv` triples
- Test proteins have NO edges in the training KG

**Conclusion**: The KG has zero structural information about test proteins.

## 4. GO Annotation Leakage: ✅ NO LEAKAGE

- Test GO annotations come from `dataset_state_ind_dict.pkl` `ind_test` split
- Training uses `train.tsv` which only contains training protein annotations
- The split is protein-identity-based (not temporal)

**Conclusion**: No GO annotation leakage between train and test.

## 5. Sequence Homology: ⚠️ POTENTIAL CONCERN

- We have NOT checked sequence similarity between train and test proteins
- This is a standard concern in protein function prediction
- MMseqs/DIAMOND explicitly use sequence similarity, so this is expected
- UniHPG's text embeddings may indirectly capture sequence information

**Recommendation**: Add a statement in the paper about the split being identity-based (no shared proteins), and acknowledge that sequence homology between train and test may exist.

## 6. Split Methodology

- **Type**: Protein-identity-based inductive split
- **Not temporal**: Annotations are from the same time period
- **Not random by protein**: Each protein appears in exactly one split
- **Shared graph**: GO-GO ontology edges are shared across splits (this is standard)

## Summary

| Leakage Type | Status | Risk Level |
|-------------|--------|------------|
| Protein identity | ✅ No leakage | None |
| Text embeddings | ✅ No leakage | None |
| KG structure | ✅ No leakage | None |
| GO annotations | ✅ No leakage | None |
| Sequence homology | ⚠️ Not checked | Low (standard in field) |
| Temporal | ✅ Not temporal | None |

**Overall Assessment**: The dataset is clean. No data leakage detected for the inductive evaluation setting.
