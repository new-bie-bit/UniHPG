# Protein-GO 论文改造计划

## Summary

目标：基于当前已经改造成 `Protein-GO` 多标签预测的 `LLaDR` 代码，进一步形成一篇可投稿的“图内 + 图外统一”的功能预测论文。

本计划选择的主线是：

- 任务定位：同时覆盖图内预测和图外归纳预测。
- 论文风格：偏生信任务，但方法叙事尽量靠近 AI 表示学习/检索增强推理。
- 方法核心：统一训练与推理，而不是把“BCE 训练”和“MMseqs 检索推理”写成两套割裂系统。
- 主要增强点：`PPI` 图传播、`GO` 层级约束、困难负样本。
- 工程约束：中等改动，尽量复用现有目录和数据资产，不做大规模重写。

建议将论文方法定义为一个统一框架，暂定故事线如下：

1. 训练阶段学习 `protein -> GO` 的多模态表示与多标签判别能力。
2. 推理阶段对图外蛋白先做 anchor retrieval，再利用 `PPI` 结构与 `GO` 层级做约束传播。
3. 图内与图外共享同一套语义空间、同一套 GO 判别头、同一套层级一致性约束。

一句话方法定位：

> 一个面向 Protein-GO 预测的统一多模态框架：训练时做层级约束的多标签 KG 学习，推理时做检索增强的局部图传播，从而同时提升 transductive 与 inductive 性能。

## Current State Analysis

基于仓库只读检查，当前代码已经具备论文原型，而不是“只把损失换成 BCE”。

### 目录与职责

- `train/train_bce.py`
  - 当前主训练入口。
  - 已将 `Protein-GO` 三元组拆成 `BCE` 主任务。
  - 同时保留其余三元组作为 `KGE regularization` 分支。
  - 已支持结构初始化向量加载。

- `train/model_common.py`
  - `LLaDR` 主模型定义。
  - 当前实体表示已经是 `entity_embedding_init` 与 `entity_text_embeddings_buffer` 的线性融合。
  - `train_step_bce()` 已实现对全实体空间的多标签 `BCEWithLogitsLoss`。
  - 已保留 `DistMult/TransE/ComplEx/RotatE/HAKE` 等基础评分函数。

- `train/dataloader.py`
  - `TrainDatasetBCE` 已将一个 protein 的所有 GO 标签组织成多热向量。
  - `TrainDataset` 仍承担原 KG 负采样正则分支。

- `evalute/evaluate_fmax_bce_HGAT.py`
  - 已不只是普通 test 打分，而是一个较完整的 HGAT-style 归纳推理框架。
  - 已具备 `anchor retrieval -> PPI propagation -> GO prediction` 的推理链路。
  - 已支持 `MMseqs / ESM / ESMC / ESM2 / MEME / Qwen rerank` 等多路检索分数融合。
  - 已输出 `Fmax` 与 `AUPRC`。

- `scripts/build_protein_go_dataset_1.py`
  - 当前统一构建三类图边：`Protein-GO`、`GO-GO`、`Protein-Protein`。
  - 已将本体结构和 PPI 都纳入统一 KG。

- `scripts/prepare_custom_data_2.py`
  - 当前按 relation 分层切分 `train/valid/test`。
  - 更像面向图内任务的切分，不足以支撑强归纳论文叙事。

### 当前已形成的论文资产

- 数据资产
  - `data/ProteinGO_Real/` 已具备训练三元组、实体关系字典、文本嵌入、结构嵌入。
- 表示资产
  - 文本侧：`entity_text_embeddings_swissprot_exp.npy`
  - 结构侧：`entity_struct_embeddings.npy` 与 `entity_struct_mask.npy`
- 评测资产
  - 已有图外检索推理脚本，且明确支持 `ind_test` 风格评测。
- 用户已跑出的结果
  - 图内 `BP/MF/CC` 的 `Fmax` 大约在 `0.90` 左右。
  - 图外使用 `MMseqs` 检索时 `Fmax` 大约在 `0.75` 左右。

### 当前系统的主要短板

1. 训练目标与推理目标割裂
   - 训练主目标是全实体多标签 `BCE`。
   - 图外推理主要依赖外部检索和传播。
   - 论文审稿时容易被质疑为“训练一个模型，推理时另起一套 heuristic”。

2. GO 层级信息在训练中利用不足
   - 当前数据中有 `GO-GO` 边，但 `BCE` 主任务没有显式层级一致性约束。
   - 对 `Fmax` 友好但对生物语义一致性不够充分。

3. 负样本设计仍较弱
   - 当前 `BCE` 分支对所有 GO 做统一多标签学习，但没有突出“难负样本”。
   - 对相近 GO、同 namespace 内近邻 GO、同祖先分支 GO 的区分能力可能不足。

4. 数据切分与实验叙事还不够“论文化”
   - 当前 `train/valid/test` 更像工程划分。
   - 若要冲更强投稿，需要清晰区分：
     - transductive split
     - inductive split
     - 可选的 cross-namespace / cold-start 强泛化设定

5. 方法名和贡献点尚未收束
   - 现在仓库里有训练增强、检索增强、图传播增强多个亮点，但论文必须收束成 2-3 个核心贡献。

## Proposed Changes

下面的改造按“最小可发表闭环”设计，目标不是把所有能改的都改完，而是形成一个完整、可解释、可消融、可复现的方法。

### 一、主方法重构：统一训练与推理

#### 目标方法

定义一个统一框架，建议内部工作名先定为：

- `UniHPG`
  - Unified Hierarchy-aware Protein-GO prediction

名称后续可改，但方法结构建议固定：

1. `Multimodal Entity Fusion`
   - 融合 text / structure / trainable KG embedding。
2. `Hierarchy-aware Multi-label Training`
   - 在 `BCE` 基础上加入 GO 层级一致性约束。
3. `Retrieval-augmented Inductive Inference`
   - 对图外蛋白通过 anchor retrieval + PPI propagation + shared GO head 完成预测。

#### 需要修改的文件

- `train/model_common.py`
  - 加入层级约束损失：
    - 对每个 `child GO -> ancestor GO`，约束 `score(child) <= score(parent)`。
    - 形式可选为 margin 或 soft consistency penalty。
  - 加入困难负样本机制：
    - 针对每个 protein，仅从同 namespace 的非标注 GO 中抽取 top-hard negatives。
    - hard negatives 来源优先级：
      - 与正标签共享祖先的 GO
      - 文本语义接近的 GO
      - 当前模型高分但未标注的 GO
  - 把图内和图外预测统一到同一个 `protein-query -> GO logits` 接口，避免训练/推理完全分离。
  - 保留当前 `DistMult` 为首选 base scorer，不建议本轮切到更复杂 backbone。

- `train/dataloader.py`
  - 为 `TrainDatasetBCE` 增加 namespace-aware label indexing 或 hard negative candidate 支持。
  - 支持可选返回：
    - 正标签 mask
    - 候选 hard negative mask
    - namespace id

- `train/train_bce.py`
  - 新增训练参数：
    - `--lambda_hier`
    - `--lambda_hard_neg`
    - `--hard_neg_topk`
    - `--hard_neg_mode`
    - `--go_ancestor_path`
    - `--namespace_split_mode`
  - 训练日志中分开记录：
    - `loss_bce`
    - `loss_reg`
    - `loss_hier`
    - `loss_hard_neg`
  - 增加验证集评测入口，至少在训练期间输出每个 namespace 的 `Fmax/AUPRC`。

#### 为什么这样改

- 这是最关键的论文点。
- 它把当前“BCE 训练”和“图外 heuristic 检索”合成一个统一方法，而不是两个松散模块。
- 对审稿人来说，更容易形成明确贡献：
  - 多模态表示
  - 层级约束学习
  - 检索增强归纳推理

### 二、图外推理重构：把现有评测脚本收束成方法模块

#### 需要修改的文件

- `evalute/evaluate_fmax_bce_HGAT.py`
  - 明确拆分成三个阶段：
    1. anchor retrieval
    2. anchor structural propagation
    3. GO scoring fusion
  - 统一输出三类分数：
    - model score
    - retrieval score
    - propagated score
  - 新增与训练阶段共享的层级后处理：
    - ancestor closure
    - hierarchical max pooling 或 monotonic correction
  - 将图外最终预测改为“共享 GO 头 + retrieval prior”的融合，而不是完全依赖检索分数。
  - 统一 ablation 开关，至少支持：
    - `w/o PPI propagation`
    - `w/o hierarchy`
    - `w/o hard negatives`
    - `w/o retrieval rerank`
    - `text only`
    - `text + struct`

#### 为什么这样改

- 当前评测脚本功能很强，但论文表达上过于“脚本堆积”。
- 必须把它整理成清晰的方法图，才能写成方法章节和消融章节。
- 统一后的结构更容易导出图表和补充材料。

### 三、数据与标签资产补齐：显式生成 GO 层级监督文件

#### 需要修改的文件

- `scripts/build_protein_go_dataset_1.py`
  - 在构建 `GO-GO` 三元组时，同时导出：
    - `go_parent_pairs.json`
    - `go_ancestor_closure.json`
    - `go_namespace_map.json`
  - 这些文件后续由训练与评测共享。

- `scripts/prepare_custom_data_2.py`
  - 新增更适合论文的切分策略：
    - `transductive`: 维持当前图内划分
    - `inductive`: 保证测试蛋白不在训练 protein 集合中
    - 可选 `inductive_hard`: 与训练蛋白序列同源性更低
  - 输出 split 统计：
    - 蛋白数
    - annotation 数
    - 每个 namespace 标签密度
    - OOV 比例

#### 为什么这样改

- 论文要讲清楚任务设置，不能只给一个 `train/valid/test.tsv`。
- 归纳实验最怕被质疑“测试蛋白其实在图里见过”。
- 显式导出层级文件后，训练损失和后处理都能严格复现。

### 四、结果导向的最小新增实验

#### 主要实验矩阵

本轮只做能支撑论文主张的实验，不做泛泛扫参。

1. 主结果
   - 图内：`BP/MF/CC` 上报告 `Fmax`、`AUPRC`
   - 图外：`BP/MF/CC` 上报告 `Fmax`、`AUPRC`

2. 消融实验
   - baseline：当前 `BCE + KGE reg`
   - `+ PPI propagation`
   - `+ hierarchy loss`
   - `+ hard negatives`
   - `+ unified retrieval fusion`
   - full model

3. 检索消融
   - `MMseqs only`
   - `ESM only`
   - `MMseqs + text`
   - `MMseqs + text + PPI`

4. 误差分析
   - 长尾 GO term
   - 不同 namespace
   - 新蛋白冷启动程度
   - 有无结构嵌入

5. 可解释性
   - dump top anchors
   - 展示 PPI propagation 前后预测变化
   - 展示 hierarchy correction 前后父子 GO 一致性变化

#### 建议验收阈值

- 图内性能不低于当前最好结果。
- 图外性能相对当前 `MMseqs` 版本有稳定提升，哪怕是 `1-3` 个百分点也足够写论文。
- full model 在至少两个 namespace 上优于当前最强 baseline。
- hierarchy 约束带来一致性提升，哪怕绝对性能提升有限，也可作为生物语义贡献点。

### 五、论文叙事设计

#### 论文标题方向

可围绕以下模板收束：

- Unified Multimodal and Hierarchy-aware Protein Function Prediction with Retrieval-Augmented Inductive Inference
- Retrieval-Augmented Hierarchical Protein-GO Prediction via Unified Multimodal Graph Learning

#### 贡献点建议固定为 3 条

1. 提出一个统一图内与图外的 Protein-GO 预测框架。
2. 设计层级约束与困难负样本学习，增强 GO 语义一致性与细粒度区分能力。
3. 设计基于 anchor retrieval 与 PPI propagation 的归纳推理模块，在 cold-start 蛋白上提升性能。

#### 不建议作为主贡献的内容

- “把原始 LLaDR 改成 BCE”
- “把 dataset 改成 Protein-GO”
- “加了几个检索源”

这些都可以写进 implementation，但不适合当核心 novelty。

## File-Level Execution Plan

执行时按下面顺序推进，避免一开始同时改训练、评测、数据，导致系统失控。

### Phase A: 固化任务设定与标签资产

1. 修改 `scripts/build_protein_go_dataset_1.py`
   - 导出 GO 父子关系与祖先闭包。
2. 修改 `scripts/prepare_custom_data_2.py`
   - 增加 transductive / inductive 双切分模式。
3. 确认 `relation_id`、namespace 统计和 split 统计输出。

交付物：

- 可复用的 GO 层级 json
- 明确的图内/图外 split 文件

### Phase B: 重构训练目标

1. 修改 `train/model_common.py`
   - 加 hierarchy loss
   - 加 hard negative loss
   - 统一 protein query scoring 接口
2. 修改 `train/dataloader.py`
   - 支持 hard negative 候选或 namespace mask
3. 修改 `train/train_bce.py`
   - 接入新超参数和验证逻辑

交付物：

- 新训练日志
- full model checkpoint
- baseline 与增强版 checkpoint

### Phase C: 重构归纳推理

1. 修改 `evalute/evaluate_fmax_bce_HGAT.py`
   - 清理接口
   - 增加统一融合打分
   - 增加 hierarchy-aware 后处理
2. 输出更干净的预测结果与 anchor dump

交付物：

- transductive / inductive 两套结果表
- 可解释案例文件

### Phase D: 论文实验矩阵与成稿支持

1. 组织结果表
2. 跑消融
3. 产出案例分析
4. 汇总图表

交付物：

- 主结果表
- 消融表
- 案例图
- 论文方法图素材

## Assumptions & Decisions

### 已锁定的决策

- 基础任务是 `Protein-GO` 多标签预测。
- 同时做图内与图外。
- 论文优先保证故事完整，而不是做最大规模模型重构。
- 当前最合适的创新路径是“统一训练与推理”。
- 优先保留 `DistMult` 作为第一版主骨干，降低变量数。
- 强制把 `GO hierarchy` 和 `PPI propagation` 纳入主方法，而不是只做附加实验。
- 困难负样本作为训练增强点，而不是额外独立模型。

### 关键假设

- 当前 `entities.dict / relations.dict / train.tsv / valid.tsv / test.tsv` 可继续复用。
- `relation_id=8` 对应 `Protein -> GO` 主关系，执行前仍需以实际 `relations.dict` 最终确认。
- `entity_text_embeddings_swissprot_exp.npy` 与 `entity_struct_embeddings.npy` 的实体顺序与 `entities.dict` 一致。
- 图外评测所需的 `dataset_state_dict.pkl` 与 namespace 映射仍然可用。

### 当前不纳入第一轮计划的内容

- 重新预训练大型蛋白语言模型
- 端到端联合训练 Qwen / ESM 编码器
- 大规模新增外部数据库监督

这些工作量大、变量多，不适合作为当前最短投稿路径。

## Verification Steps

计划执行时，验证必须覆盖“代码正确性 + 指标正确性 + 论文可写性”三层。

### 代码正确性

1. 检查训练入口能否正常加载：
   - `train/train_bce.py`
   - `train/model_common.py`
   - `train/dataloader.py`
2. 检查层级文件读写一致：
   - `go_parent_pairs.json`
   - `go_ancestor_closure.json`
   - `go_namespace_map.json`
3. 检查评测脚本在无某一路检索源时能正常降级运行。

### 指标正确性

1. 先复现实验 baseline：
   - 当前 `BCE + reg`
   - 当前 `MMseqs inductive`
2. 再逐个加入：
   - hierarchy
   - hard negatives
   - PPI propagation
   - unified fusion
3. 每次只改一个变量，记录：
   - `BP/MF/CC`
   - `Fmax`
   - `AUPRC`
   - transductive / inductive

### 论文可写性

1. full model 是否能收敛成 3 个清晰模块。
2. 每个模块是否都有对应消融。
3. 是否能提供至少 2 个直观案例支持方法解释。
4. 图内和图外是否能共享一张统一方法图。

## 最后建议

如果目标是“尽快形成一篇能投的稿子”，最优先的不是继续盲目加模块，而是按下面顺序执行：

1. 先把 split 与层级监督做规范。
2. 再把 hierarchy loss 接进训练。
3. 再把图外推理改成与训练同头的统一融合。
4. 最后再补 hard negative 和更多检索源消融。

原因很简单：

- split 不规范，论文站不住；
- 层级约束不显式，方法贡献不够硬；
- 训练推理不统一，审稿人很容易质疑；
- 检索源太多但没有主线，容易显得像工程堆叠。

这份计划完成后，执行阶段应优先从 `scripts/build_protein_go_dataset_1.py`、`scripts/prepare_custom_data_2.py`、`train/model_common.py` 三个文件开始。
