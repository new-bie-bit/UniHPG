# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a research project for Protein-GO function prediction, adapting the UniHPG (Language model-enhanced Logical-graph Discovery and Reasoning) knowledge graph framework into a multi-label protein function prediction system. The project covers both **transductive** (graph-in) and **inductive** (graph-out) evaluation, targeting an EMNLP submission.

The core task: given a protein, predict its Gene Ontology (GO) annotations across three namespaces — biological_process (BP), molecular_function (MF), and cellular_component (CC).

## Commands

### Training (DDP, multi-GPU)

```bash
# Baseline (transductive, BCE only, no hierarchy/hardneg)
bash train/run_bce_ddp.sh baseline

# Full model (inductive split, hierarchy + hard negatives)
bash train/run_bce_ddp.sh full

# Ablation variants
bash train/run_bce_ddp.sh ablation_hier          # w/o hierarchy loss
bash train/run_bce_ddp.sh ablation_hardneg        # w/o hard negatives
bash train/run_bce_ddp.sh ablation_transductive_full  # full enhancements but transductive split
```

Key env vars for training: `CUDA_VISIBLE_DEVICES`, `NPROC_PER_NODE`, `SAVE_PATH`, `MAX_STEPS`, `LAMBDA_HIER`, `LAMBDA_HARD_NEG`, `HARD_NEG_TOPK`.

Use `WANDB_MODE=offline` if wandb network is unreliable.

### Evaluation

```bash
# Inductive with MMseqs retrieval (primary out-of-graph eval)
bash evalute/run_eval_paper.sh inductive_mmseqs

# Inductive with full PPI propagation
bash evalute/run_eval_paper.sh inductive_full

# Transductive (graph-in) eval
bash evalute/run_eval_paper.sh transductive_embed
```

Override checkpoint and output: `CKPT_DIR=... RUN_TAG=... bash evalute/run_eval_paper.sh <profile>`

### MMseqs2 Search (offline sequence retrieval)

```bash
python -m mmseqs.build_db --db_root <mmseqs_dir> --target_fasta <fasta>
python -m mmseqs.cached_search --db_root <mmseqs_dir> --target_fasta <train.fa> --query_fasta <test.fa> --threads 16
```

### Data Pipeline (numbered scripts, run in order)

```bash
python scripts/build_protein_go_dataset_1.py     # Step 1: build KG triples (Protein-GO, GO-GO, Protein-Protein)
python scripts/prepare_custom_data_2.py           # Step 2: split train/valid/test (transductive + inductive)
python scripts/generate_entity_struct_embeddings_esmc_ddp_3.py  # Step 3: ESM-C struct embeddings (DDP)
python scripts/merge_entity_struct_parts_3.py     # Step 3b: merge DDP shards
python scripts/generate_protein_descriptions_GO_4.py  # Step 4: LLM protein descriptions
python scripts/generate_embeddings_GO_4.py        # Step 4b: text embeddings via Qwen
python scripts/build_esm_embeddings_4.py          # Step 4c: ESM2 sequence embeddings
```

## Architecture

### Dual-branch Training

`train/train_bce.py` runs two data streams simultaneously:
1. **BCE branch** (`TrainDatasetBCE`): multi-label classification over the full entity space. Each protein gets a multi-hot label vector across all GO entities. Trained with `BCEWithLogitsLoss` + optional hierarchy loss + optional hard negative loss.
2. **KGE regularization branch** (`TrainDataset`): standard knowledge graph embedding with negative sampling (DistMult/TransE/etc.) over non-Protein-GO triples (PPI, GO-GO ontology edges).

The total loss = `loss_bce + lambda_reg * loss_reg + lambda_hier * loss_hier + lambda_hard_neg * loss_hard_neg`.

### Entity Representation

`UniHPG.get_entity_embedding()` in `train/model_common.py` fuses two sources:
```
entity_emb = rho * entity_embedding_init + (1 - rho) * entity_text_embeddings_buffer
```
- `entity_embedding_init`: trainable, optionally initialized from struct embeddings (ESM-C/ESM2)
- `entity_text_embeddings_buffer`: frozen, from Qwen VL embedding model (concatenated name + description embeddings)

### Inductive Inference Pipeline

`evalute/evaluate_fmax_bce_HGAT.py` implements a multi-stage out-of-graph inference:
1. **Anchor retrieval**: find nearest training proteins via text similarity, MMseqs, ESM, ESMC, or MEME
2. **PPI propagation**: spread labels from anchors through protein-protein interaction graph
3. **GO hierarchy post-processing**: enforce parent-child consistency via max-pooling or monotonic correction
4. **Score fusion**: combine model scores, retrieval scores, and propagated scores with configurable weights

### Key Data Files in `data/ProteinGO_Real/`

- `train.tsv`, `valid.tsv`, `test.tsv`: transductive splits
- `inductive_train.tsv`, `inductive_valid.tsv`, `inductive_test.tsv`: inductive splits (test proteins unseen in training)
- `entities.dict`, `relations.dict`: entity/relation ID mappings
- `entity_text_embeddings_swissprot_exp.npy`: frozen text embeddings
- `entity_struct_embeddings.npy`, `entity_struct_mask.npy`: structure-based init embeddings
- `go_parent_pairs.json`, `go_ancestor_closure.json`, `go_namespace_map.json`: GO hierarchy files
- `raw_triples.txt`: full KG triples (Protein-GO, GO-GO, Protein-Protein)

### Training Profiles (in `run_bce_ddp.sh`)

| Profile | Split | hierarchy | hard_neg | Train file |
|---------|-------|-----------|----------|------------|
| baseline | transductive | off | off | train.tsv |
| full | inductive | on (0.1) | on (0.05, topk=64, namespace) | inductive_train.tsv |
| ablation_hier | inductive | off | on | inductive_train.tsv |
| ablation_hardneg | inductive | on | off | inductive_train.tsv |
| ablation_transductive_full | transductive | on | on | train.tsv |

### Key Experimental Finding

The `inductive` training split hurts final inductive test metrics. The current best out-of-graph result uses `ablation_transductive_full` (transductive split + all enhancements) evaluated with `inductive_mmseqs`. The training split is the critical variable, not the individual loss components.

## Environment

- Python 3.11, PyTorch with DDP (NCCL backend)
- Default: 2x A100 GPUs, `NPROC_PER_NODE=2`
- `relation_id=8` corresponds to `Protein -> has_function -> GO`
- WandB project name: `LLaGO`
- Pre-trained LLM models stored in `LLMmodel/` (Qwen3-VL-8B-Instruct, Qwen3-VL-Embedding-8B)
<!-- ARIS:BEGIN -->
## ARIS Skill Scope
ARIS skills installed in this project: 75 entries.
Manifest: `.aris/installed-skills.txt` (lists every skill ARIS installed and its upstream target).
For ARIS workflows, prefer the project-local skills under `.claude/skills/` over global skills.
Do not modify or delete files inside any skill that is a symlink (symlinks point into `/home/dataset-assist-0/datafile/wengcchuang/Paper/LLAGO_BioInfomatics/Auto-claude-code-research-in-sleep`).
Update with: `bash /home/dataset-assist-0/datafile/wengcchuang/Paper/LLAGO_BioInfomatics/Auto-claude-code-research-in-sleep/tools/install_aris.sh`  (re-runnable; reconciles new/removed skills).
<!-- ARIS:END -->
