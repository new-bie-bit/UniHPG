# Complexity Analysis — LLaGO (LLaDR-based BCE+KGE)

## Model Statistics

| Metric | Value |
|--------|-------|
| Total parameters | 717.6M |
| Trainable (entity_embedding_init + relation_embedding) | ~710M |
| Frozen (entity_text_embeddings_buffer) | ~7.6M |
| Checkpoint size | 5.4 GB |
| Entity space | 350,393 entities |
| Relation space | 9 relations |
| GO terms | 31,253 (BP: 21,312 / MF: 7,038 / CC: 2,903) |
| Training proteins | 296,602 (transductive split) |

## Training Time (2× A100 80GB, DDP, 100K steps)

| Model | Config | Wall Time | Steps/sec |
|-------|--------|-----------|-----------|
| Baseline | BCE + KGE reg, no hierarchy/hardneg | 11.9h | ~2.3 |
| Full model | BCE + KGE reg + hierarchy (0.1) + hardneg (0.05) | 16.0h | ~1.7 |
| Overhead | hierarchy + hardneg | +4.1h (+35%) | -26% |

## Inference Time (single A100, inductive_mmseqs profile)

| Stage | Time |
|-------|------|
| Model loading + embedding computation | ~10s |
| MMseqs retrieval (3 namespaces) | ~90s |
| Score computation + hierarchy post-processing | ~20s |
| **Total (3 namespaces)** | **~2 min** |

## Comparison with Baselines

| Method | Input | Train Time | Inference | Params |
|--------|-------|-----------|-----------|--------|
| MMseqs2 only (our retrieval) | Sequence | 0 (offline DB) | ~90s | 0 |
| Our baseline (BCE+KGE) | Seq + KG | 11.9h | ~2 min | 718M |
| Our full model | Seq + KG + hier + hardneg | 16.0h | ~2 min | 718M |

## Key Insight

The hierarchy loss and hard negative loss add 35% training overhead but do not increase inference cost — both are training-only regularizers. The dominant inference cost is MMseqs2 sequence search (~90s), not model forward pass (~20s).
