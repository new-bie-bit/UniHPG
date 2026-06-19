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

# Test 1: Baseline embed mode (current best - requires retrieval for struct_hat)
echo "=== Test 1: Baseline embed mode (MMseqs retrieval) ==="
RUN_TAG="sweep_v2_baseline_embed"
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
  2>&1 | tee "${OUT_DIR}/eval.log" &

# Test 2: Anchor score mode with MMseqs only
echo "=== Test 2: Anchor score mode with MMseqs only ==="
RUN_TAG="sweep_v2_anchor_mmseqs"
OUT_DIR="${OUT_ROOT}/${RUN_TAG}"
mkdir -p "${OUT_DIR}"
python evalute/evaluate_fmax_bce_HGAT.py \
  "${COMMON_ARGS[@]}" \
  --metrics_output_tsv "${OUT_DIR}/metrics.tsv" \
  --metrics_output_jsonl "${OUT_DIR}/metrics.jsonl" \
  --pred_output_dir "${OUT_DIR}/predictions" \
  --run_tag "${RUN_TAG}" \
  --inductive_pred_mode anchor_score \
  --retrieval_use_mmseqs \
  --retrieval_w_mmseqs 1.0 \
  --retrieval_w_esm2 0.0 \
  --retrieval_w_qwen 0.0 \
  --retrieval_w_meme 0.0 \
  --retrieval_w_meme_pred 0.0 \
  --fusion_w_retrieval 0.5 \
  --fusion_w_propagation 0.0 \
  --rho 0.3 \
  2>&1 | tee "${OUT_DIR}/eval.log" &

# Test 3: Anchor score mode with ESM2 only
echo "=== Test 3: Anchor score mode with ESM2 only ==="
RUN_TAG="sweep_v2_anchor_esm2"
OUT_DIR="${OUT_ROOT}/${RUN_TAG}"
mkdir -p "${OUT_DIR}"
python evalute/evaluate_fmax_bce_HGAT.py \
  "${COMMON_ARGS[@]}" \
  --metrics_output_tsv "${OUT_DIR}/metrics.tsv" \
  --metrics_output_jsonl "${OUT_DIR}/metrics.jsonl" \
  --pred_output_dir "${OUT_DIR}/predictions" \
  --run_tag "${RUN_TAG}" \
  --inductive_pred_mode anchor_score \
  --retrieval_w_mmseqs 0.0 \
  --retrieval_w_esm2 1.0 \
  --retrieval_w_qwen 0.0 \
  --retrieval_w_meme 0.0 \
  --retrieval_w_meme_pred 0.0 \
  --fusion_w_retrieval 0.5 \
  --fusion_w_propagation 0.0 \
  --rho 0.3 \
  --retrieval_use_esm2 \
  --retrieval_esm2_train_pt "${DATASET_DIR}/esm_embeddings_train.pt" \
  --retrieval_esm2_query_pt "${DATASET_DIR}/esm_embeddings_ind_test.pt" \
  2>&1 | tee "${OUT_DIR}/eval.log" &

# Test 4: Anchor score mode with Qwen text similarity only
echo "=== Test 4: Anchor score mode with Qwen text similarity only ==="
RUN_TAG="sweep_v2_anchor_qwen"
OUT_DIR="${OUT_ROOT}/${RUN_TAG}"
mkdir -p "${OUT_DIR}"
python evalute/evaluate_fmax_bce_HGAT.py \
  "${COMMON_ARGS[@]}" \
  --metrics_output_tsv "${OUT_DIR}/metrics.tsv" \
  --metrics_output_jsonl "${OUT_DIR}/metrics.jsonl" \
  --pred_output_dir "${OUT_DIR}/predictions" \
  --run_tag "${RUN_TAG}" \
  --inductive_pred_mode anchor_score \
  --retrieval_w_mmseqs 0.0 \
  --retrieval_w_esm2 0.0 \
  --retrieval_w_qwen 1.0 \
  --retrieval_w_meme 0.0 \
  --retrieval_w_meme_pred 0.0 \
  --fusion_w_retrieval 0.5 \
  --fusion_w_propagation 0.0 \
  --rho 0.3 \
  2>&1 | tee "${OUT_DIR}/eval.log" &

# Test 5: Anchor score mode with MMseqs + ESM2 (equal weights)
echo "=== Test 5: Anchor score mode with MMseqs + ESM2 (equal weights) ==="
RUN_TAG="sweep_v2_anchor_mmseqs_esm2"
OUT_DIR="${OUT_ROOT}/${RUN_TAG}"
mkdir -p "${OUT_DIR}"
python evalute/evaluate_fmax_bce_HGAT.py \
  "${COMMON_ARGS[@]}" \
  --metrics_output_tsv "${OUT_DIR}/metrics.tsv" \
  --metrics_output_jsonl "${OUT_DIR}/metrics.jsonl" \
  --pred_output_dir "${OUT_DIR}/predictions" \
  --run_tag "${RUN_TAG}" \
  --inductive_pred_mode anchor_score \
  --retrieval_use_mmseqs \
  --retrieval_w_mmseqs 0.5 \
  --retrieval_w_esm2 0.5 \
  --retrieval_w_qwen 0.0 \
  --retrieval_w_meme 0.0 \
  --retrieval_w_meme_pred 0.0 \
  --fusion_w_retrieval 0.5 \
  --fusion_w_propagation 0.0 \
  --rho 0.3 \
  --retrieval_use_esm2 \
  --retrieval_esm2_train_pt "${DATASET_DIR}/esm_embeddings_train.pt" \
  --retrieval_esm2_query_pt "${DATASET_DIR}/esm_embeddings_ind_test.pt" \
  2>&1 | tee "${OUT_DIR}/eval.log" &

# Test 6: Embed mode with retrieval fusion (fusion_w_retrieval > 0)
echo "=== Test 6: Embed mode with retrieval fusion ==="
RUN_TAG="sweep_v2_embed_fusion"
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
  --fusion_w_retrieval 0.3 \
  --fusion_w_propagation 0.0 \
  --rho 0.3 \
  2>&1 | tee "${OUT_DIR}/eval.log" &

wait
echo "=== All retrieval weight sweep v2 tests completed ==="
