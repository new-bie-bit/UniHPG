# Method Draft

## 4.1 Problem Formulation

Given a knowledge graph $G = (E, R, T)$ where $E$ is the entity set (proteins + GO terms), $R$ is the relation set, and $T \subseteq E \times R \times E$ is the triple set, we aim to learn a scoring function $f: E \times R \times E \rightarrow \mathbb{R}$ that predicts missing links.

For protein function prediction, we focus on the relation $r_{GO}$ (protein has_function GO term) and predict scores for all GO terms given a protein.

## 4.2 UniHPG Architecture

### 4.2.1 Entity Representation Fusion

UniHPG combines two sources of entity information:

$$\text{entity\_emb} = \rho \times \text{entity\_embedding\_init} + (1 - \rho) \times \text{entity\_text\_embeddings\_buffer}$$

where:
- $\text{entity\_embedding\_init}$: trainable embeddings, optionally initialized from structural features
- $\text{entity\_text\_embeddings\_buffer}$: frozen embeddings from Qwen3-VL
- $\rho$: fusion weight (default 0.6)

### 4.2.2 DistMult Scoring

We adopt DistMult as the scoring function:

$$\text{score}(h, r, t) = \text{entity\_emb}[h] \cdot \text{relation\_emb}[r] \cdot \text{entity\_emb}[t]$$

For protein-GO prediction, we compute scores for all GO terms:

$$\text{logits} = \text{head\_vec} \cdot \text{relation\_emb}[r_{GO}] \cdot \text{entity\_emb}^T$$

where $\text{head\_vec}$ is the protein's fused representation.

### 4.2.3 Training Objectives

The total loss combines multiple objectives:

$$\mathcal{L} = \mathcal{L}_{BCE} + \lambda_{reg} \mathcal{L}_{reg} + \lambda_{hier} \mathcal{L}_{hier} + \lambda_{hard\_neg} \mathcal{L}_{hard\_neg}$$

where:
- $\mathcal{L}_{BCE}$: Binary cross-entropy loss for multi-label classification (pos_weight=100)
- $\mathcal{L}_{reg}$: KGE regularization loss for non-GO triples (PPI, GO-GO)
- $\mathcal{L}_{hier}$: GO hierarchy consistency loss
- $\mathcal{L}_{hard\_neg}$: Hard negative sampling loss

## 4.3 Inductive Inference Pipeline

For unseen proteins, we employ a multi-stage inference pipeline:

### Step 1: Anchor Retrieval
Find similar training proteins through:
- Text similarity (cosine similarity of text embeddings)
- Sequence alignment (MMseqs2)

### Step 2: PPI Propagation
Spread labels from anchors through the protein-protein interaction graph using neighborhood aggregation.

### Step 3: Hierarchy Post-processing
Enforce parent-child consistency in GO predictions using max-pooling along the ontology hierarchy.

### Step 4: Score Fusion
Combine multiple score sources:

$$\text{final\_score} = w_{model} \cdot \text{model\_score} + w_{retrieval} \cdot \text{retrieval\_score} + w_{propagation} \cdot \text{propagation\_score}$$

## 4.4 Implementation Details

- **Model**: DistMult, hidden_dim=1024
- **Text Embeddings**: Qwen3-VL-Embedding-8B, dim=4096
- **Training**: 100K steps, batch_size=512, lr=1e-4
- **Evaluation**: inductive_mmseqs mode with retrieval
- **Hardware**: 2x A100 GPUs (DDP)
