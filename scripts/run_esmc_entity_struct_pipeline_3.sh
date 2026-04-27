#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && git rev-parse --show-toplevel)"

DATA_PATH="${DATA_PATH:-$PROJECT_ROOT/data}"
DATASET="${DATASET:-ProteinGO_Real}"
VARIANT="${VARIANT:-600m}"
MODEL_DIR="${MODEL_DIR:-$PROJECT_ROOT/Premodel/EvolutionaryScale/esmc-600m-2024-12}"
TARGET_DIM="${TARGET_DIM:-1024}"
NPROC_PER_NODE="${NPROC_PER_NODE:-${WORLD_SIZE:-1}}"
OUTPUT_JSON="${OUTPUT_JSON:-$DATA_PATH/$DATASET/protein_descriptions.json}"

torchrun --nproc_per_node "$NPROC_PER_NODE" "$PROJECT_ROOT/scripts/generate_entity_struct_embeddings_esmc_ddp_3.py" \
  --data_path "$DATA_PATH" \
  --dataset "$DATASET" \
  --model_dir "$MODEL_DIR" \
  --variant "$VARIANT"

python "$PROJECT_ROOT/scripts/merge_entity_struct_parts_3.py" \
  --data_path "$DATA_PATH" \
  --dataset "$DATASET" \
  --parts_dir "$DATA_PATH/$DATASET/esmc_parts_$VARIANT" \
  --target_dim "$TARGET_DIM"

if [[ "${DELETE_JSON_PARTS:-0}" == "1" ]]; then
  python "$PROJECT_ROOT/scripts/merge_json_parts_3.py" \
    --output_file "$OUTPUT_JSON" \
    --world_size "$NPROC_PER_NODE" \
    --delete_parts
else
  python "$PROJECT_ROOT/scripts/merge_json_parts_3.py" \
    --output_file "$OUTPUT_JSON" \
    --world_size "$NPROC_PER_NODE"
fi
