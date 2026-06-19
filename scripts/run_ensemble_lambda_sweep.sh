#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

DATASET_DIR="${REPO_ROOT}/data/ProteinGO_Real"
ORIGIN_DIR="${REPO_ROOT}/data/origin"
IND_DATASET_PKL="${ORIGIN_DIR}/dataset_state_ind_dict.pkl"
CKPT_DIR="${REPO_ROOT}/outputs/train_runs/baseline"
OUT_ROOT="${REPO_ROOT}/outputs/eval_runs"

COMMON_ARGS=(
  --data_path "${DATASET_DIR}"
  --init_checkpoint "${CKPT_DIR}"
  --namespace_pkl "${ORIGIN_DIR}/namespace_terms.pkl"
  --go_ancestor_path "${DATASET_DIR}/go_ancestor_closure.json"
  --dataset_pkl "${IND_DATASET_PKL}"
  --split_key ind_test
  --hierarchy_post_mode max
  --inductive_embeddings_npy "${DATASET_DIR}/ind_test_protein_embeddings.npy"
  --inductive_index_json "${DATASET_DIR}/ind_test_protein_embeddings_index.json"
)

# Test different pred_ensemble_lambda values
for LAMBDA in 0.0 0.3 0.5 0.7 1.0; do
  echo "=== Test: pred_ensemble_lambda=${LAMBDA} ==="
  RUN_TAG="sweep_ensemble_lambda_${LAMBDA}"
  OUT_DIR="${OUT_ROOT}/${RUN_TAG}"
  mkdir -p "${OUT_DIR}"
  python evalute/evaluate_fmax_bce_HGAT.py \
    "${COMMON_ARGS[@]}" \
    --metrics_output_tsv "${OUT_DIR}/metrics.tsv" \
    --metrics_output_jsonl "${OUT_DIR}/metrics.jsonl" \
    --pred_output_dir "${OUT_DIR}/predictions" \
    --run_tag "${RUN_TAG}" \
    --inductive_pred_mode embed \
    --retrieval_use_mmseqs \
    --fusion_w_retrieval 0.0 \
    --fusion_w_propagation 0.0 \
    --rho 0.3 \
    --pred_ensemble mmseqs_esm2_avg \
    --pred_ensemble_lambda "${LAMBDA}" \
    2>&1 | tee "${OUT_DIR}/eval.log" &
done

wait
echo "=== All ensemble lambda sweep tests completed ==="
