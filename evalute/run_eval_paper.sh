#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

PROFILE="${1:-inductive_mmseqs}"
if [[ $# -gt 0 ]]; then
  shift
fi

DATASET_DIR="${DATASET_DIR:-${REPO_ROOT}/data/ProteinGO_Real}"
ORIGIN_DIR="${ORIGIN_DIR:-${REPO_ROOT}/data/origin}"
TRANS_DATASET_PKL="${TRANS_DATASET_PKL:-${ORIGIN_DIR}/dataset_state_dict.pkl}"
IND_DATASET_PKL="${IND_DATASET_PKL:-${ORIGIN_DIR}/dataset_state_ind_dict.pkl}"
CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/outputs/train_runs/full}"
RUN_TAG="${RUN_TAG:-${PROFILE}}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/eval_runs}"
OUT_DIR="${OUT_ROOT}/${RUN_TAG}"
DATASET_PKL="${DATASET_PKL:-}"

COMMON_ARGS=(
  --data_path "${DATASET_DIR}"
  --init_checkpoint "${CKPT_DIR}"
  --namespace_pkl "${ORIGIN_DIR}/namespace_terms.pkl"
  --go_ancestor_path "${DATASET_DIR}/go_ancestor_closure.json"
  --metrics_output_tsv "${OUT_DIR}/metrics.tsv"
  --metrics_output_jsonl "${OUT_DIR}/metrics.jsonl"
  --pred_output_dir "${OUT_DIR}/predictions"
  --run_tag "${RUN_TAG}"
)

PROFILE_ARGS=()
case "${PROFILE}" in
  inductive_mmseqs)
    if [[ -z "${DATASET_PKL}" ]]; then
      DATASET_PKL="${IND_DATASET_PKL}"
    fi
    PROFILE_ARGS=(
      --split_key ind_test
      --retrieval_use_mmseqs
      --hierarchy_post_mode max
      --fusion_w_propagation 0.0
      --inductive_pred_mode anchor_score
    )
    ;;
  inductive_full)
    if [[ -z "${DATASET_PKL}" ]]; then
      DATASET_PKL="${IND_DATASET_PKL}"
    fi
    PROFILE_ARGS=(
      --split_key ind_test
      --retrieval_use_mmseqs
      --hierarchy_post_mode max
      --fusion_w_propagation "${FUSION_W_PROPAGATION:-0.2}"
      --inductive_pred_mode anchor_score
      --dump_anchors_tsv "${OUT_DIR}/anchors.tsv"
    )
    ;;
  transductive_embed)
    if [[ -z "${DATASET_PKL}" ]]; then
      DATASET_PKL="${TRANS_DATASET_PKL}"
    fi
    PROFILE_ARGS=(
      --split_key test
      --hierarchy_post_mode max
      --fusion_w_propagation 0.0
      --inductive_pred_mode embed
    )
    ;;
  *)
    echo "Unknown profile: ${PROFILE}"
    echo "Available profiles: inductive_mmseqs | inductive_full | transductive_embed"
    exit 1
    ;;
esac

mkdir -p "${OUT_DIR}"

cd "${REPO_ROOT}"
python evalute/evaluate_fmax_bce_HGAT.py \
  --dataset_pkl "${DATASET_PKL}" \
  "${COMMON_ARGS[@]}" \
  "${PROFILE_ARGS[@]}" \
  "$@"
