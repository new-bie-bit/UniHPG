#!/bin/bash
set -euo pipefail

NUM_GPUS=${NUM_GPUS:-4}
export MASTER_PORT="${MASTER_PORT:-29501}"

# 性能/稳定性
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Using ${NUM_GPUS} GPUs for embedding generation..."

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && git rev-parse --show-toplevel)"
DRY_RUN="${DRY_RUN:-0}"
DEBUG_ONLY="${DEBUG_ONLY:-0}"
DEBUG_SAMPLES="${DEBUG_SAMPLES:-5}"

DATA_DIR="${PROJECT_ROOT}/data/ProteinGO_Real"
ENTITIES_FILE="${DATA_DIR}/entities.dict"
TRIPLES_DIR="${DATA_DIR}"
PROTEIN_DESC_FILE="${DATA_DIR}/protein_descriptions_swissprot_exp.json"
OBO_FILE="${PROJECT_ROOT}/data/origin/go-basic.obo"
EMBEDDING_OUT_FILE="${DATA_DIR}/entity_text_embeddings_swissprot_exp.npy"

DATASET_STATE_PKL="${PROJECT_ROOT}/data/origin/dataset_state_dict.pkl"
NAMESPACE_TERMS_PKL="${PROJECT_ROOT}/data/origin/namespace_terms.pkl"

GEN_DESC_MODEL="${GEN_DESC_MODEL:-${PROJECT_ROOT}/LLMmodel/Qwen3-VL-8B-Instruct}"
EMBED_MODEL="${EMBED_MODEL:-${PROJECT_ROOT}/LLMmodel/Qwen3-VL-Embedding-8B}"

echo "[path] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[path] DATA_DIR=${DATA_DIR}"
echo "[path] ENTITIES_FILE=${ENTITIES_FILE}"
echo "[path] OBO_FILE=${OBO_FILE}"
echo "[path] DATASET_STATE_PKL=${DATASET_STATE_PKL}"
echo "[path] NAMESPACE_TERMS_PKL=${NAMESPACE_TERMS_PKL}"
echo "[path] PROTEIN_DESC_FILE=${PROTEIN_DESC_FILE}"
echo "[path] EMBEDDING_OUT_FILE=${EMBEDDING_OUT_FILE}"
echo "[path] GEN_DESC_MODEL=${GEN_DESC_MODEL}"
echo "[path] EMBED_MODEL=${EMBED_MODEL}"

for p in "$ENTITIES_FILE" "$OBO_FILE" "$DATASET_STATE_PKL" "$NAMESPACE_TERMS_PKL"; do
  if [[ ! -f "$p" ]]; then
    echo "Missing required file: $p" >&2
    exit 1
  fi
done

if [[ "$DRY_RUN" == "1" ]]; then
  python "$PROJECT_ROOT/scripts/generate_protein_descriptions_GO_4.py" --help >/dev/null
  python "$PROJECT_ROOT/scripts/merge_json_parts_3.py" --help >/dev/null
  python "$PROJECT_ROOT/scripts/generate_embeddings_GO_4.py" --help >/dev/null
  echo "DRY_RUN=1 finished."
  exit 0
fi

# 1) Generate descriptions (DDP) - IMPORTANT: call _GO.py
torchrun --master_port="${MASTER_PORT}" --nproc_per_node="${NUM_GPUS}" \
  "${PROJECT_ROOT}/scripts/generate_protein_descriptions_GO_4.py" \
  --model_path "${GEN_DESC_MODEL}" \
  --go_source swissprot_exp \
  --entities_file "${ENTITIES_FILE}" \
  --triples_dir "${TRIPLES_DIR}" \
  --output_file "${PROTEIN_DESC_FILE}" \
  --dataset_state_dict_pkl "${DATASET_STATE_PKL}" \
  --namespace_terms_pkl "${NAMESPACE_TERMS_PKL}" \
  --use_gt_go \
  --use_ppi_prompt \
  --dtype bfloat16 \
  --attn_implementation auto \
  --batch_size 32 \
  --max_new_tokens 256 \
  --save_every 400 \
  $([[ "$DEBUG_ONLY" == "1" ]] && echo "--debug_only --debug_samples ${DEBUG_SAMPLES}")

# 2) Merge jsonl parts -> final json
python "${PROJECT_ROOT}/scripts/merge_json_parts_3.py" \
  --output_file "${PROTEIN_DESC_FILE}" \
  --world_size "${NUM_GPUS}" \
  --delete_parts

# 3) Generate embeddings (DDP)
torchrun --master_port="$((MASTER_PORT+1))" --nproc_per_node="${NUM_GPUS}" \
  "${PROJECT_ROOT}/scripts/generate_embeddings_GO_4.py" \
  --model_path "${EMBED_MODEL}" \
  --entities_file "${ENTITIES_FILE}" \
  --obo_file "${OBO_FILE}" \
  --protein_desc_file "${PROTEIN_DESC_FILE}" \
  --output_file "${EMBEDDING_OUT_FILE}" \
  --batch_size 16 \
  $([[ "$DEBUG_ONLY" == "1" ]] && echo "--debug_only")
