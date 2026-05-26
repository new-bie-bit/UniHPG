# UniHPG - ACL Rolling Review May 2026 投稿总结

## 论文信息

| 字段 | 内容 |
|------|------|
| Title | UniHPG: Unified Hierarchy-aware Protein-GO Prediction with Anchor-based Inductive Grounding |
| Author | Chuangchuang Weng |
| Affiliation | Beijing Institute of Technology |
| Email | 3220242924@bit.edu.cn |
| Paper Type | Long (8页 + 参考文献) |
| Research Area | Clinical and Biomedical Applications |
| Preferred Venue | EMNLP 2026 |

## Keywords

protein function prediction, Gene Ontology, knowledge graph embedding, inductive learning, multi-label classification, biological knowledge graph

## TL;DR

UniHPG predicts protein GO functions by learning a text-enhanced knowledge graph embedding that unifies transductive and inductive inference through anchor-based retrieval and calibrated scoring.

## Contribution Types

- NLP engineering experiment
- Model analysis & interpretability

## 论文评分历程

| Round | Score | 关键改进 |
|-------|-------|----------|
| 1 | 4.0 | 初始版本 |
| 2 | 5.0 | 基础改进 |
| 3 | 6.5 | 结构优化 |
| 4 | 5.5 | 回调调整 |
| 5 | 6.5 | 进一步改进 |
| 6 | 7.0 | 实用建议 + Wilcoxon 检验 |
| 7 | 7.5 | MMseqs 一致性修复 + KG alignment 分析 |
| 8 | 8.0 | UMAP 可视化 + Conclusion 收紧 |

## 论文结构

- 3 Figures: 架构图(TikZ) + KG alignment 分布 + UMAP 对比
- 7 Tables: 数据集统计、主实验、inductive、ablation、retrieval analysis、retrieval-difficulty、hierarchy correction
- Statistical tests: Bootstrap CIs + Wilcoxon (all p < 1e-88)
- Practical Recommendations: 5 条可操作建议

## Responsible NLP Checklist 回答摘要

| 编号 | 问题 | 答案 |
|------|------|------|
| A1 | Limitations Section | 有 |
| A2 | Potential Risks | Yes - 错误注释可能误导下游分析 |
| B | Scientific Artifacts | Yes - GO, UniProt, ESM2, Qwen, MMseqs2 |
| B4 | Personal Identifying Info | N/A |
| B6 | Data Statistics | Yes - Table 1 |
| C | Computational Experiments | Yes |
| C2 | Hyperparameters | No - 未系统搜索 |
| C3 | Descriptive Statistics | Yes - Bootstrap CIs + Wilcoxon |
| D | Human Subjects | No |
| D1-D4 | Human Subjects 细节 | N/A |
| E | AI Assistants | Yes - Claude 辅助编码和写作 |
| E1 | AI Use Disclosed | No - 论文中未声明 |

## 文件位置

- 论文源码: `paper/` (main.tex + sections/)
- 打包 zip: `LLaGO_paper.zip`
- Overleaf: 已同步上传
- 代码: `train/`, `evalute/`, `scripts/`
- 数据: `data/ProteinGO_Real/`
