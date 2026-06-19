#!/bin/bash
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
DATASET="${DATASET:-ProteinGO_Real}"
DATASET_DIR="${DATA_ROOT}/${DATASET}"

# 适配双卡 A100，默认每卡一个进程。
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29601}"

PROFILE="${1:-baseline}"
if [[ $# -gt 0 ]]; then
  shift
fi
RUN_NAME="${RUN_NAME:-${PROFILE}}"
SAVE_ROOT="${SAVE_ROOT:-${REPO_ROOT}/outputs/train_runs}"
SAVE_PATH="${SAVE_PATH:-${SAVE_ROOT}/${RUN_NAME}}"

COMMON_ARGS=(
  --data_path "${DATA_ROOT}"
  --dataset "${DATASET}"
  --model "${MODEL:-DistMult}"
  --hidden_dim "${HIDDEN_DIM:-1024}"
  --entity_struct_embeddings_path "${ENTITY_STRUCT_EMB_PATH:-${DATASET_DIR}/entity_struct_embeddings.npy}"
  --entity_struct_mask_path "${ENTITY_STRUCT_MASK_PATH:-${DATASET_DIR}/entity_struct_mask.npy}"
  --pos_weight "${POS_WEIGHT:-100}"
  --lambda_reg "${LAMBDA_REG:-0.1}"
  --batch_size "${BATCH_SIZE:-512}"
  --learning_rate "${LEARNING_RATE:-1e-4}"
  --max_steps "${MAX_STEPS:-100000}"
  --log_steps "${LOG_STEPS:-100}"
  --valid_steps "${VALID_STEPS:-10000}"
  --save_checkpoint_steps "${SAVE_CHECKPOINT_STEPS:-10000}"
  --save_path "${SAVE_PATH}"
  --do_valid
)

# 支持从checkpoint继续训练
if [[ -n "${INIT_CHECKPOINT:-}" ]]; then
  COMMON_ARGS+=(--init_checkpoint "${INIT_CHECKPOINT}")
  echo "Resuming from checkpoint: ${INIT_CHECKPOINT}"
fi

PROFILE_ARGS=()
case "${PROFILE}" in
  baseline)
    PROFILE_ARGS=(
      --namespace_split_mode transductive
      --train_file_name train.tsv
      --valid_file_name valid.tsv
      --lambda_hier 0.0
      --lambda_hard_neg 0.0
    )
    ;;
  full)
    PROFILE_ARGS=(
      --namespace_split_mode inductive
      --train_file_name inductive_train.tsv
      --valid_file_name inductive_valid.tsv
      --lambda_hier "${LAMBDA_HIER:-0.1}"
      --hier_margin "${HIER_MARGIN:-0.0}"
      --lambda_hard_neg "${LAMBDA_HARD_NEG:-0.05}"
      --hard_neg_topk "${HARD_NEG_TOPK:-64}"
      --hard_neg_mode "${HARD_NEG_MODE:-namespace}"
    )
    ;;
  ablation_hier)
    PROFILE_ARGS=(
      --namespace_split_mode inductive
      --train_file_name inductive_train.tsv
      --valid_file_name inductive_valid.tsv
      --lambda_hier 0.0
      --lambda_hard_neg "${LAMBDA_HARD_NEG:-0.05}"
      --hard_neg_topk "${HARD_NEG_TOPK:-64}"
      --hard_neg_mode "${HARD_NEG_MODE:-namespace}"
    )
    ;;
  ablation_hardneg)
    PROFILE_ARGS=(
      --namespace_split_mode inductive
      --train_file_name inductive_train.tsv
      --valid_file_name inductive_valid.tsv
      --lambda_hier "${LAMBDA_HIER:-0.1}"
      --hier_margin "${HIER_MARGIN:-0.0}"
      --lambda_hard_neg 0.0
    )
    ;;
  ablation_transductive_full)
    PROFILE_ARGS=(
      --namespace_split_mode transductive
      --train_file_name train.tsv
      --valid_file_name valid.tsv
      --lambda_hier "${LAMBDA_HIER:-0.1}"
      --hier_margin "${HIER_MARGIN:-0.0}"
      --lambda_hard_neg "${LAMBDA_HARD_NEG:-0.05}"
      --hard_neg_topk "${HARD_NEG_TOPK:-64}"
      --hard_neg_mode "${HARD_NEG_MODE:-namespace}"
    )
    ;;
  ablation_transductive_full_textdrop)
    PROFILE_ARGS=(
      --namespace_split_mode transductive
      --train_file_name train.tsv
      --valid_file_name valid.tsv
      --lambda_hier "${LAMBDA_HIER:-0.1}"
      --hier_margin "${HIER_MARGIN:-0.0}"
      --lambda_hard_neg "${LAMBDA_HARD_NEG:-0.05}"
      --hard_neg_topk "${HARD_NEG_TOPK:-64}"
      --hard_neg_mode "${HARD_NEG_MODE:-namespace}"
      --head_text_only_dropout "${HEAD_TEXT_ONLY_DROPOUT:-0.1}"
    )
    ;;
  ablation_transductive_full_textalign)
    PROFILE_ARGS=(
      --namespace_split_mode transductive
      --train_file_name train.tsv
      --valid_file_name valid.tsv
      --lambda_hier "${LAMBDA_HIER:-0.1}"
      --hier_margin "${HIER_MARGIN:-0.0}"
      --lambda_hard_neg "${LAMBDA_HARD_NEG:-0.05}"
      --hard_neg_topk "${HARD_NEG_TOPK:-64}"
      --hard_neg_mode "${HARD_NEG_MODE:-namespace}"
      --lambda_head_text_align "${LAMBDA_HEAD_TEXT_ALIGN:-0.1}"
    )
    ;;
  *)
    echo "Unknown profile: ${PROFILE}"
    echo "Available profiles: baseline | full | ablation_hier | ablation_hardneg | ablation_transductive_full | ablation_transductive_full_textdrop | ablation_transductive_full_textalign"
    exit 1
    ;;
esac

mkdir -p "${SAVE_PATH}"

echo "Running profile=${PROFILE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "NPROC_PER_NODE=${NPROC_PER_NODE}"
echo "SAVE_PATH=${SAVE_PATH}"

cd "${REPO_ROOT}"
python -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  train/train_bce.py \
  "${COMMON_ARGS[@]}" \
  "${PROFILE_ARGS[@]}" \
  "$@"
