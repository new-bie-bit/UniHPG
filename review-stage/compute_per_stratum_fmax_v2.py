"""
Per-stratum retrieval-difficulty analysis v2:
Use pickle protein set consistently across ground truth, MMseqs, and UniHPG.
"""
import json
import os
import pickle
import numpy as np
from sklearn.metrics import precision_recall_curve, auc

PRED_DIR = "outputs/eval_runs/ablation_transductive_full_inductive_mmseqs_preds/predictions"
MMSEQS_TMP = "mmseqs/tmp"

# ── Load namespace terms (GO ID lists) ──────────────────────────────────────
with open("data/origin/namespace_terms.pkl", "rb") as f:
    ns_terms = pickle.load(f)

# ── Load ind_test ground truth from pickle ──────────────────────────────────
with open("data/origin/dataset_state_ind_dict.pkl", "rb") as f:
    ind_data = pickle.load(f)

# ── Load MMseqs hits: top-hit identity per query ────────────────────────────
def load_top_hits(tsv_path):
    """Return dict: query_name -> fident (best hit)"""
    top = {}
    if not os.path.exists(tsv_path):
        return top
    with open(tsv_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5: continue
            q = parts[0]
            try:
                fident = float(parts[4])
            except ValueError:
                continue
            if q not in top or fident > top[q]:
                top[q] = fident
    return top

# ── Compute Fmax ────────────────────────────────────────────────────────────
def compute_fmax(pred_matrix, label_matrix):
    if label_matrix.sum() <= 0:
        return 0.0, 0.0
    precision, recall, _ = precision_recall_curve(label_matrix.ravel(), pred_matrix.ravel())
    f_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    return float(np.max(f_scores)), float(auc(recall, precision))

# ── Strata ──────────────────────────────────────────────────────────────────
STRATA = [
    ("Hard (<30%)", 0.0, 0.30),
    ("Medium (30-60%)", 0.30, 0.60),
    ("Easy (>60%)", 0.60, 1.01),
]

# ── MMseqs-only label transfer (top hit's annotations from training set) ────
with open("data/origin/dataset_state_ind_dict.pkl", "rb") as f:
    train_data_full = pickle.load(f)

# ── Per-namespace analysis ──────────────────────────────────────────────────
all_results = {}

for ns_short, ns_file, pred_prefix in [
    ("BP", "biological_process", "ind_test_biological_process"),
    ("MF", "molecular_function", "ind_test_molecular_function"),
    ("CC", "cellular_component", "ind_test_cellular_component"),
]:
    print(f"\n{'='*60}")
    print(f"  {ns_short} ({ns_file})")
    print(f"{'='*60}")

    # Load ground truth from pickle
    cat_data = ind_data["ind_test"][ns_file]
    test_proteins = cat_data["proteins"]          # list of bare names
    test_annotations = cat_data["prop_annotations"]  # list of lists of GO indices

    # GO ID list for this namespace
    go_ids = ns_terms[ns_file]  # list of "GO:XXXXXXX"
    n_go = len(go_ids)
    print(f"  Test proteins: {len(test_proteins)}, GO terms: {n_go}")

    # Load UniHPG predictions
    proteins_path = os.path.join(PRED_DIR, f"{pred_prefix}.proteins.json")
    go_ids_pred_path = os.path.join(PRED_DIR, f"{pred_prefix}.go_ids.json")
    preds_path = os.path.join(PRED_DIR, f"{pred_prefix}.preds.npz")

    with open(proteins_path) as f:
        pred_proteins = json.load(f)
    with open(go_ids_pred_path) as f:
        pred_go_ids = json.load(f)
    pred_data = np.load(preds_path)
    unihpg_preds = pred_data["preds"]

    print(f"  UniHPG predictions: {len(pred_proteins)} proteins, {len(pred_go_ids)} GO terms")

    # Verify protein order matches
    assert pred_proteins == test_proteins, "Protein order mismatch!"
    assert pred_go_ids == go_ids, "GO ID order mismatch!"

    # Load MMseqs top-hit identity
    mmseqs_hits_file = os.path.join(MMSEQS_TMP, f"v5_mmseqs_hits_ind_test_{ns_file}.tsv")
    top_identity = load_top_hits(mmseqs_hits_file)
    print(f"  MMseqs hits loaded: {len(top_identity)} queries")

    # Map protein name to identity
    protein_identity = {}
    for p in test_proteins:
        if p in top_identity:
            protein_identity[p] = top_identity[p]

    print(f"  Proteins with identity data: {len(protein_identity)}")

    # Identity distribution
    fidents = list(protein_identity.values())
    if fidents:
        print(f"  Identity: mean={np.mean(fidents):.3f}, median={np.median(fidents):.3f}, "
              f"min={min(fidents):.3f}, max={max(fidents):.3f}")

    # Build ground truth label matrix
    label_mat_full = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, annos in enumerate(test_annotations):
        for idx in annos:
            if 0 <= idx < n_go:
                label_mat_full[i, idx] = 1.0

    # Load training annotations for MMseqs label transfer
    train_cat = train_data_full["train"][ns_file]
    train_proteins_list = train_cat["proteins"]
    train_annotations_list = train_cat["prop_annotations"]
    train_anno_map = {}  # bare_name -> set of GO indices
    for p, annos in zip(train_proteins_list, train_annotations_list):
        train_anno_map[p] = set(annos)

    # Load MMseqs top hit WITH target name for label transfer
    def load_top_hit_target(tsv_path):
        """Return dict: query_name -> (target_name, fident) by best bits"""
        best = {}
        if not os.path.exists(tsv_path):
            return best
        with open(tsv_path) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 5: continue
                q, t = parts[0], parts[1]
                try:
                    bits = float(parts[2])
                    fident = float(parts[4])
                except ValueError:
                    continue
                if q not in best or bits > best[q][2]:
                    best[q] = (t, fident, bits)
        return {q: (t, fi) for q, (t, fi, _) in best.items()}

    top_hit_targets = load_top_hit_target(mmseqs_hits_file)

    # Per-stratum analysis
    ns_results = {}
    for label, lo, hi in STRATA:
        stratum_indices = []
        for i, p in enumerate(test_proteins):
            if p in protein_identity and lo <= protein_identity[p] < hi:
                stratum_indices.append(i)

        if len(stratum_indices) < 5:
            print(f"\n  {label}: only {len(stratum_indices)} proteins — skipping")
            continue

        # UniHPG predictions and labels for this stratum
        unihpg_stratum = unihpg_preds[stratum_indices]
        label_stratum = label_mat_full[stratum_indices]

        unihpg_fmax, unihpg_auprc = compute_fmax(unihpg_stratum, label_stratum)

        # MMseqs-only: transfer labels from top hit
        mmseqs_pred = np.zeros((len(stratum_indices), n_go), dtype=np.float32)
        for row, idx in enumerate(stratum_indices):
            p = test_proteins[idx]
            if p in top_hit_targets:
                target_name, _ = top_hit_targets[p]
                if target_name in train_anno_map:
                    for go_idx in train_anno_map[target_name]:
                        if 0 <= go_idx < n_go:
                            mmseqs_pred[row, go_idx] = 1.0

        mmseqs_fmax, mmseqs_auprc = compute_fmax(mmseqs_pred, label_stratum)

        n_labels = int(label_stratum.sum())
        delta = unihpg_fmax - mmseqs_fmax

        print(f"\n  {label} ({len(stratum_indices)} proteins, {n_labels} labels):")
        print(f"    MMseqs-only:  Fmax={mmseqs_fmax:.4f}  AUPRC={mmseqs_auprc:.4f}")
        print(f"    UniHPG:       Fmax={unihpg_fmax:.4f}  AUPRC={unihpg_auprc:.4f}")
        print(f"    Delta (UniHPG - MMseqs): {delta:+.4f}")

        ns_results[label] = {
            "n_proteins": len(stratum_indices),
            "n_labels": n_labels,
            "mmseqs_fmax": round(mmseqs_fmax, 4),
            "mmseqs_auprc": round(mmseqs_auprc, 4),
            "unihpg_fmax": round(unihpg_fmax, 4),
            "unihpg_auprc": round(unihpg_auprc, 4),
            "delta_fmax": round(delta, 4),
        }

    # Also compute overall (no stratification)
    overall_unihpg_fmax, overall_unihpg_auprc = compute_fmax(unihpg_preds, label_mat_full)
    mmseqs_overall = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, p in enumerate(test_proteins):
        if p in top_hit_targets:
            target_name, _ = top_hit_targets[p]
            if target_name in train_anno_map:
                for go_idx in train_anno_map[target_name]:
                    if 0 <= go_idx < n_go:
                        mmseqs_overall[i, go_idx] = 1.0
    overall_mmseqs_fmax, overall_mmseqs_auprc = compute_fmax(mmseqs_overall, label_mat_full)

    print(f"\n  Overall:")
    print(f"    MMseqs-only:  Fmax={overall_mmseqs_fmax:.4f}")
    print(f"    UniHPG:       Fmax={overall_unihpg_fmax:.4f}")
    print(f"    Delta:        {overall_unihpg_fmax - overall_mmseqs_fmax:+.4f}")

    ns_results["Overall"] = {
        "n_proteins": len(test_proteins),
        "mmseqs_fmax": round(overall_mmseqs_fmax, 4),
        "unihpg_fmax": round(overall_unihpg_fmax, 4),
        "delta_fmax": round(overall_unihpg_fmax - overall_mmseqs_fmax, 4),
    }

    all_results[ns_short] = ns_results

# ── Summary table ───────────────────────────────────────────────────────────
print("\n\n" + "=" * 85)
print("  SUMMARY: Retrieval-Difficulty Analysis")
print("=" * 85)
print(f"{'NS':<5} {'Stratum':<18} {'N':>5} {'MMseqs':>10} {'UniHPG':>10} {'Delta':>10} {'UniHPG Gain':>12}")
print("-" * 85)
for ns_short in ["BP", "MF", "CC"]:
    for label, _, _ in STRATA + [("Overall", 0, 0)]:
        r = all_results.get(ns_short, {}).get(label, {})
        if not r:
            continue
        gain_pct = ""
        if r["mmseqs_fmax"] > 0:
            gain_pct = f"{100*r['delta_fmax']/r['mmseqs_fmax']:+.1f}%"
        print(f"{ns_short:<5} {label:<18} {r['n_proteins']:>5} "
              f"{r['mmseqs_fmax']:>10.4f} {r['unihpg_fmax']:>10.4f} "
              f"{r['delta_fmax']:>+10.4f} {gain_pct:>12}")
    print()

# ── Save ────────────────────────────────────────────────────────────────────
output_path = "review-stage/retrieval_difficulty_results.json"
with open(output_path, "w") as f:
    json.dump({
        "strata": {label: {"lo": lo, "hi": hi} for label, lo, hi in STRATA},
        "per_stratum_results": all_results,
    }, f, indent=2)
print(f"\nResults saved to {output_path}")
