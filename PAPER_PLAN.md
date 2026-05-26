# Paper Plan: UniHPG

## Title
UniHPG: Unified Hierarchy-aware Protein–GO Prediction with Anchor-based Inductive Grounding

## Venue
ACL (review style, matches existing `\usepackage[review]{acl}`)

## Structure (existing, 956 lines)

| Section | Lines | Content |
|---------|-------|---------|
| Abstract | 118 | Problem + method + key findings |
| Introduction | 121-137 | Motivation + 3 contributions |
| Related Work | 139-152 | 4 paragraphs |
| Method | 154-502 | 7 subsections: Overview, Problem Formulation, KG Encoder, Protein-GO Scoring, Hierarchy Training, Anchor Retrieval, PPI Propagation, Inductive Prediction |
| Experiments | 504-870 | Datasets, Baselines, Metrics, Main Results, Inductive Generalization, Ablation, Retrieval Analysis, Retrieval Difficulty, Text Embeddings, KG Alignment, Statistical Significance, Hierarchy Correction |
| Discussion | 872-907 | 5 subsections + Practical Recommendations |
| Conclusion | 909-914 | 3 key findings |
| Limitations | 916-928 | Baseline gaps, dependency issues |
| Ethics | 930-936 | Standard ethics statement |

## Figures (2 auto)
1. **Figure 1** (`fig:framework`): TikZ architecture diagram — 3 panels (Training, Retrieval, Inductive Prediction) — inline in paper
2. **Figure 2** (`fig:kg_alignment`): `review-stage/kg_alignment_similarity_dist.png` — cosine similarity distributions

## Tables (7)
1. `tab:dataset_stats` — Dataset statistics
2. `tab:main_results` — Main results (3 namespaces)
3. `tab:inductive_results` — Inductive prediction comparison
4. `tab:ablation` — Ablation study
5. `tab:retrieval_analysis` — Retrieval source comparison
6. `tab:retrieval_difficulty` — Retrieval-difficulty stratified analysis
7. `tab:hierarchy_correction` — Hierarchy correction effect

## Key Data Files
- `review-stage/bootstrap_ci_main_results.json` — Bootstrap CIs
- `review-stage/bootstrap_ci_results.json` — Per-stratum CIs
- `review-stage/kg_alignment_results.json` — KG alignment stats
- `review-stage/kg_alignment_similarity_dist.png` — Figure 2

## Pipeline Adaptation
Paper already exists as complete LaTeX (`Overleaf_paper.md`). Pipeline:
1. Copy to `paper/main.tex` with proper section structure
2. Extract figures/tables
3. Compile with ACL style
4. Improvement loop
