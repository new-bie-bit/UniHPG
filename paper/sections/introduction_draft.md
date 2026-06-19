# Introduction Draft

## 段落 1: 问题重要性

Automated protein function prediction remains a central challenge in computational biology, with Gene Ontology (GO) providing a structured vocabulary of over 30,000 terms across three namespaces: biological process (BP), molecular function (MF), and cellular component (CC). Accurate function prediction is crucial for understanding cellular processes, identifying drug targets, and characterizing newly sequenced genomes. However, the hierarchical structure of GO and the diversity of protein functions make this task particularly challenging.

## 段落 2: 现有方法的局限

Existing methods for protein function prediction fall into two main categories. Sequence homology-based approaches, such as BLAST [1], DIAMOND [2], and MMseqs2 [3], transfer annotations from homologous proteins through sequence alignment. While effective for proteins with close homologs, these methods fail for orphan proteins that account for approximately 30% of sequenced proteins. Machine learning methods, including DeepGO [4] and DeepGO-SE [5], train specialized models that treat GO terms as independent labels, ignoring the hierarchical structure of the ontology and requiring retraining for new proteins.

## 段落 3: 我们的方法

We present UniHPG, a knowledge graph completion framework that formulates GO annotation as link prediction between proteins and GO terms in a unified scoring space. UniHPG combines frozen text-derived embeddings from protein language models with trainable graph embeddings, and performs inductive inference for unseen proteins through anchor-based retrieval mapped into the shared scoring space. This approach enables prediction for any protein given its sequence and text description, regardless of whether it has close homologs in the training set.

## 段落 4: 贡献列表

Our contributions are as follows:

1. **Method**: We propose UniHPG, a novel framework that integrates frozen text embeddings with trainable graph embeddings for protein function prediction, achieving state-of-the-art performance on a rigorous inductive benchmark.

2. **Mechanistic Insight**: Through systematic ablation studies, we reveal that frozen text embeddings are the dominant performance driver (19-33 Fmax drop without them), while graph structure helps primarily during training by aligning protein representations with the GO semantic space.

3. **Practical Finding**: A retrieval-difficulty-stratified analysis shows that hard-to-retrieve proteins benefit most from graph training (+0.12-0.38 per-protein AUPRC), providing guidance for system design.

4. **Empirical Validation**: On a rigorous inductive benchmark (2,338 test proteins fully disjoint from training), UniHPG outperforms sequence-only baselines by 15-30 Fmax points and the reproduced DeepGO-SE by 0.15-0.25 Fmax.

## 段落 5: 论文组织

The rest of this paper is organized as follows: Section 2 reviews related work on protein function prediction and knowledge graph completion. Section 3 describes the UniHPG framework in detail. Section 4 presents experimental results on the inductive benchmark. Section 5 discusses key findings and practical implications. Section 6 concludes with a summary of our contributions.
