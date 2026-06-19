# 01 - Model Architecture

## Scoring Function

- **Model:** DistMult (source: `train/model_common.py:15`)
- **Scoring:** `score = <head, relation, tail>` (bilinear form)

## Entity Embedding

**Formula:** `entity_emb = rho * entity_embedding_init + (1 - rho) * entity_text_embeddings_buffer`

**Source:** `train/model_common.py:152`

**Components:**
- `entity_embedding_init`: Trainable parameters, optionally initialized from struct embeddings (ESM-C)
- `entity_text_embeddings_buffer`: Frozen, from Qwen VL embedding model
- `rho`: Fusion weight (default=0.6 in model, 0.3 in evaluation)

## Training Loss

**Total loss formula:**
```
total_loss = loss_bce 
           + lambda_reg * loss_reg 
           + lambda_hier * loss_hier 
           + lambda_hard_neg * loss_hard_neg
           + lambda_align * loss_head_text_align
```

**Source:** `train/model_common.py:393-398`

### Loss Components

| Component | Formula | Default Weight | Source |
|-----------|---------|----------------|--------|
| `loss_bce` | `BCEWithLogitsLoss(logits, labels) / n_labels` | 1.0 | `model_common.py:331` |
| `loss_reg` | KGE negative sampling loss (DistMult) | `lambda_reg=0.1` | `model_common.py:384-388` |
| `loss_hier` | `ReLU(child_score - parent_score + margin).mean()` | `lambda_hier=0.0` | `model_common.py:343` |
| `loss_hard_neg` | `softplus(topk_neg_logits).mean()` | `lambda_hard_neg=0.0` | `model_common.py:367` |
| `loss_head_text_align` | `1 - cosine_sim(fused, text).mean()` | `lambda_head_text_align=0.0` | `model_common.py:326` |

### Hierarchy Loss Details

- **Input:** GO child-parent pairs from `go_child_ids`, `go_parent_ids`
- **Constraint:** `sigmoid(child_score) <= sigmoid(parent_score) + margin`
- **Source:** `model_common.py:337-343`

### Hard Negative Loss Details

- **Candidate selection:** GO entities only (`go_entity_mask`)
- **Mode:** `global` or `namespace` (controlled by `hard_neg_mode`)
- **Top-k:** Select top-k negative logits (default=64)
- **Source:** `model_common.py:348-367`

## Inductive Inference Pipeline

**Source:** `evalute/evaluate_fmax_bce_HGAT.py`

### Steps:

1. **Anchor Retrieval**
   - Find nearest training proteins via text similarity, MMseqs, ESM2, or ensemble
   - Source: `evaluate_fmax_bce_HGAT.py:130-210`

2. **PPI Propagation** (optional)
   - Spread labels from anchors through PPI graph
   - Controlled by `fusion_w_propagation`
   - Source: `evaluate_fmax_bce_HGAT.py:2240-2290`

3. **Hierarchy Post-processing**
   - Enforce parent-child consistency via max-pooling
   - Controlled by `hierarchy_post_mode` (max, none)
   - Source: `evaluate_fmax_bce_HGAT.py`

4. **Score Fusion**
   - Combine model scores, retrieval scores, propagated scores
   - Controlled by `fusion_w_retrieval`, `fusion_w_propagation`
   - Source: `evaluate_fmax_bce_HGAT.py:186-198`

### Prediction Modes

| Mode | Description | When Anchors Missing |
|------|-------------|---------------------|
| `embed` | Compute `rho * struct_hat + (1-rho) * text`, then score | Use text-only |
| `anchor_score` | Aggregate GO probs from anchors | Score text directly |

**Source:** `evaluate_fmax_bce_HGAT.py:2117-2204`

## Key Hyperparameters

| Parameter | Default (train) | Default (eval) | Description |
|-----------|-----------------|----------------|-------------|
| `rho` | 0.6 | 0.3 | Text-struct fusion weight |
| `lambda_reg` | 0.1 | - | KGE regularization weight |
| `lambda_hier` | 0.0 | - | Hierarchy loss weight |
| `lambda_hard_neg` | 0.0 | - | Hard negative loss weight |
| `hard_neg_topk` | 64 | - | Top-k for hard negatives |
| `pos_weight` | varies | - | Positive class weight for BCE |

**Source:** `train/train_bce.py:49-54`, `evalute/evaluate_fmax_bce_HGAT.py:435,493`

## Verified Facts [VERIFIED]

- [x] Entity embedding formula matches code
- [x] Loss components match code
- [x] Inductive inference pipeline matches code
- [x] Default hyperparameters match code
