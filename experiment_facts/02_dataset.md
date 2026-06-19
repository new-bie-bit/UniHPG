# 02 - Dataset

## Dataset Source

- **Base dataset:** SwissProt 2022-04
- **Source file:** `data/origin/swissprot_2022_04.pkl`

## Splits

### Transductive Split

| Split | File | Description |
|-------|------|-------------|
| Train | `data/ProteinGO_Real/train.tsv` | Standard train split |
| Valid | `data/ProteinGO_Real/valid.tsv` | Validation split |
| Test | `data/ProteinGO_Real/test.tsv` | Test split (graph-in) |

### Inductive Split

| Split | File | Description |
|-------|------|-------------|
| Train | `data/ProteinGO_Real/inductive_train.tsv` | Inductive train split |
| Valid | `data/ProteinGO_Real/inductive_valid.tsv` | Inductive validation |
| Test | `data/ProteinGO_Real/inductive_test.tsv` | Inductive test (graph-out) |

**Key property:** In inductive split, test proteins are **fully disjoint** from training proteins.

## Dataset Statistics

**Source:** `outputs/eval_runs/inductive_mmseqs_100k/metrics.tsv`, `paper/sections/experiments.tex`

### Inductive Split Statistics

| Statistic | Value | Source |
|-----------|-------|--------|
| Train proteins | 63,312 | `experiments.tex:32` |
| Train PPI edges | 0 | `experiments.tex:33` |
| Train Protein-GO pairs | 3,687,024 | `experiments.tex:34` |
| Test proteins | 2,338 (BP:1800, MF:1275, CC:1479) | `metrics.tsv` |

### Transductive Split Statistics

| Statistic | Value | Source |
|-----------|-------|--------|
| Train proteins | 296,602 | `experiments.tex:32` |
| Train PPI edges | 1,810,055 | `experiments.tex:33` |
| Train Protein-GO pairs | 3,694,262 | `experiments.tex:34` |
| Test proteins | 3,005-3,030 | `experiments.tex:35` |

### GO Terms per Namespace

| Namespace | GO Terms | Source |
|-----------|----------|--------|
| Biological Process (BP) | 21,312 | `metrics.tsv` |
| Molecular Function (MF) | 7,038 | `metrics.tsv` |
| Cellular Component (CC) | 2,903 | `metrics.tsv` |

## Data Files

### KG Triples

- **File:** `data/ProteinGO_Real/raw_triples.txt`
- **Content:** Protein-GO, GO-GO, Protein-Protein triples

### GO Hierarchy

| File | Content |
|------|---------|
| `data/ProteinGO_Real/go_parent_pairs.json` | GO child-parent pairs |
| `data/ProteinGO_Real/go_ancestor_closure.json` | GO ancestor closure |
| `data/ProteinGO_Real/go_namespace_map.json` | GO term → namespace mapping |

### Entity/Relation Mappings

| File | Content |
|------|---------|
| `data/ProteinGO_Real/entities.dict` | Entity ID mapping |
| `data/ProteinGO_Real/relations.dict` | Relation ID mapping |

### Embeddings

| File | Content | Dimension |
|------|---------|-----------|
| `data/ProteinGO_Real/entity_text_embeddings_swissprot_exp.npy` | Frozen text embeddings (Qwen) | 4096 |
| `data/ProteinGO_Real/entity_struct_embeddings.npy` | Structure embeddings (ESM-C) | varies |
| `data/ProteinGO_Real/entity_struct_mask.npy` | Mask for struct embeddings | boolean |
| `data/ProteinGO_Real/esm_embeddings_train.pt` | ESM2 embeddings (train) | 1280 |
| `data/ProteinGO_Real/esm_embeddings_ind_test.pt` | ESM2 embeddings (ind_test) | 1280 |
| `data/ProteinGO_Real/ind_test_protein_embeddings.npy` | Qwen text embeddings (ind_test) | 4096 |

### Namespace Terms

- **File:** `data/origin/namespace_terms.pkl`
- **Content:** List of GO terms per namespace (BP, MF, CC)
- **Note:** Annotations are integer indices into this list, not GO ID strings

## Verified Facts [VERIFIED]

- [x] Inductive test proteins are disjoint from training
- [x] GO terms count: BP=21,312, MF=7,038, CC=2,903
- [x] Test proteins: 2,338 total (BP:1800, MF:1275, CC:1479)
- [x] Annotations are integer indices into namespace_terms.pkl
