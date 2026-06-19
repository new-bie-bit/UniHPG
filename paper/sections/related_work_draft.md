# Related Work Draft

## 3.1 Protein Function Prediction Methods

### 3.1.1 Sequence Homology Methods

Sequence homology-based methods predict protein function by transferring annotations from homologous proteins. BLAST [1] and PSI-BLAST [2] perform sequence alignment to find homologs, while DIAMOND [3] and MMseqs2 [4] accelerate the search through indexing and clustering. These methods are effective for proteins with close homologs but fail for orphan proteins that account for approximately 30% of sequenced proteins.

### 3.1.2 Machine Learning Methods

Machine learning methods train specialized models to predict GO annotations. DeepGO [5] pioneered deep learning for protein function prediction using CNNs on sequence data. DeepGO-SE [6] improved performance by incorporating Transformer architectures and pre-trained sequence embeddings. NetGO [7] integrates multiple data sources including sequence, structure, and network information. While these methods achieve strong performance, they typically treat GO terms as independent labels, ignoring the hierarchical structure of the ontology.

### 3.1.3 Knowledge Graph Methods

Knowledge graph completion methods formulate protein function prediction as link prediction in a knowledge graph. UniHPG [8] combines frozen text embeddings with trainable graph embeddings, achieving strong performance through training-time alignment. CMKL [9] proposes a mixture-of-experts approach for multi-modal knowledge graph learning. InterPLM [10] integrates protein language models with knowledge graph embeddings. These methods capture complex relationships but often suffer from training-inference discrepancy when applied to unseen proteins.

## 3.2 Knowledge Graph Completion

Knowledge graph completion methods learn entity and relation embeddings to predict missing links. TransE [11] models relations as translations in the embedding space. DistMult [12] uses bilinear scoring with diagonal matrices, achieving strong performance on link prediction tasks. ComplEx [13] extends DistMult to complex numbers for modeling asymmetric relations. RotatE [14] represents relations as rotations, capturing composition patterns. We adopt DistMult due to its simplicity, efficiency, and strong performance on protein function prediction tasks.

## 3.3 Text-Graph Fusion

Recent work has explored integrating text information with knowledge graphs. KG-BERT [15] uses BERT to encode entity descriptions for link prediction. TextKGC [16] proposes contrastive learning to align text and graph representations. In the protein domain, language models such as ESM-2 [17] and ProtTrans [18] generate powerful sequence embeddings. We leverage Qwen3-VL [19] to generate text embeddings that capture protein function semantics, and fuse them with trainable graph embeddings through a lightweight combination layer.

## 3.4 Differences from Prior Work

UniHPG differs from prior work in four key aspects:

First, while most methods use transductive learning where test proteins appear during training, UniHPG explicitly separates training and inference, enabling inductive prediction for unseen proteins.

Second, unlike methods that treat text embeddings as one of many features or fine-tune them during training, UniHPG uses frozen text embeddings as the dominant representation, achieving 90%+ performance with text-only inference.

Third, while prior work focuses on inference-time graph propagation, UniHPG reveals that graph structure helps primarily during training by aligning protein representations with the GO semantic space.

Fourth, UniHPG provides mechanistic insights into why text-graph fusion works, rather than just achieving strong performance, offering practical guidance for system design.
