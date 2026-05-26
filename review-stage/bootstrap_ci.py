"""
Bootstrap confidence intervals (1,000 resamples, 95% CI) for Fmax/AUPRC.
Computes CIs for UniHPG and MMseqs-only across all namespaces and strata.
"""
import json
import os
import pickle
import numpy as np
from sklearn.metrics import precision_recall_curve, auc
from tqdm import tqdm

PRED_DIR = "outputs/eval_runs/ablation_transductive_full_inductive_mmseqs_preds/predictions"
MMSEQS_TMP = "mmseqs/tmp"
N_BOOTSTRAP = 1000
RNG_SEED = 42
CI_LEVEL = 0.95

# ── Load data ───────────────────────────────────────────────────────────────
with open("data/origin/namespace_terms.pkl", "rb") as f:
    ns_terms = pickle.load(f)

with open("data/origin/dataset_state_ind_dict.pkl", "rb") as f:
    ind_data = pickle.load(f)

# ── Helper functions ────────────────────────────────────────────────────────
def compute_fmax(pred_matrix, label_matrix):
    if label_matrix.sum() <= 0:
        return 0.0, 0.0
    precision, recall, _ = precision_recall_curve(label_matrix.ravel(), pred_matrix.ravel())
    f_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    return float(np.max(f_scores)), float(auc(recall, precision))

def load_top_hit_target(tsv_path):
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

def load_top_identity(tsv_path):
    top = {}
    if not os.path.exists(tsv_path):
        return top
    with open(tsv_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5: continue
            try:
                fident = float(parts[4])
            except ValueError:
                continue
            if parts[0] not in top or fident > top[parts[0]]:
                top[parts[0]] = fident
    return top

def bootstrap_ci(values, n_boot=1000, ci=0.95, rng=None):
    """Bootstrap CI for a scalar statistic (mean)."""
    if rng is None:
        rng = np.random.default_rng(42)
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    boot_means = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_means[b] = np.mean(values[idx])
    alpha = (1 - ci) / 2
    lo = float(np.percentile(boot_means, 100 * alpha))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha)))
    return float(np.mean(values)), lo, hi

# ── Main analysis ───────────────────────────────────────────────────────────
STRATA = [
    ("Hard (<30%)", 0.0, 0.30),
    ("Medium (30-60%)", 0.30, 0.60),
    ("Easy (>60%)", 0.60, 1.01),
]

rng = np.random.default_rng(RNG_SEED)
all_ci_results = {}

for ns_short, ns_file, pred_prefix in [
    ("BP", "biological_process", "ind_test_biological_process"),
    ("MF", "molecular_function", "ind_test_molecular_function"),
    ("CC", "cellular_component", "ind_test_cellular_component"),
]:
    print(f"\n{'='*60}")
    print(f"  {ns_short} ({ns_file})")
    print(f"{'='*60}")

    cat_data = ind_data["ind_test"][ns_file]
    test_proteins = cat_data["proteins"]
    test_annotations = cat_data["prop_annotations"]
    go_ids = ns_terms[ns_file]
    n_go = len(go_ids)

    # Load predictions
    with open(os.path.join(PRED_DIR, f"{pred_prefix}.proteins.json")) as f:
        pred_proteins = json.load(f)
    with open(os.path.join(PRED_DIR, f"{pred_prefix}.go_ids.json")) as f:
        pred_go_ids = json.load(f)
    pred_data = np.load(os.path.join(PRED_DIR, f"{pred_prefix}.preds.npz"))
    unihpg_preds = pred_data["preds"]

    assert pred_proteins == test_proteins
    assert pred_go_ids == go_ids

    # Load MMseqs
    mmseqs_file = os.path.join(MMSEQS_TMP, f"v5_mmseqs_hits_ind_test_{ns_file}.tsv")
    top_identity = load_top_identity(mmseqs_file)
    top_hit_targets = load_top_hit_target(mmseqs_file)

    # Training annotations
    train_cat = ind_data["train"][ns_file]
    train_prots = train_cat["proteins"]
    train_annos = train_cat["prop_annotations"]
    train_anno_map = {p: set(a) for p, a in zip(train_prots, train_annos)}

    # Build full label matrix
    label_mat = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, annos in enumerate(test_annotations):
        for idx in annos:
            if 0 <= idx < n_go:
                label_mat[i, idx] = 1.0

    # Build MMseqs prediction matrix
    mmseqs_pred = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, p in enumerate(test_proteins):
        if p in top_hit_targets:
            target_name, _ = top_hit_targets[p]
            if target_name in train_anno_map:
                for go_idx in train_anno_map[target_name]:
                    if 0 <= go_idx < n_go:
                        mmseqs_pred[i, go_idx] = 1.0

    # Per-protein Fmax (for bootstrap)
    # We bootstrap by resampling proteins, computing Fmax on the resample
    ns_results = {}

    for stratum_label, lo, hi in STRATA + [("Overall", 0.0, 1.01)]:
        if stratum_label == "Overall":
            indices = list(range(len(test_proteins)))
        else:
            indices = [i for i, p in enumerate(test_proteins)
                       if p in top_identity and lo <= top_identity[p] < hi]

        if len(indices) < 10:
            continue

        idx_arr = np.array(indices)
        unihpg_sub = unihpg_preds[idx_arr]
        mmseqs_sub = mmseqs_pred[idx_arr]
        label_sub = label_mat[idx_arr]

        # Overall metrics
        u_fmax, u_auprc = compute_fmax(unihpg_sub, label_sub)
        m_fmax, m_auprc = compute_fmax(mmseqs_sub, label_sub)

        # Bootstrap CIs
        n_prots = len(indices)
        boot_u_fmax = np.zeros(N_BOOTSTRAP)
        boot_m_fmax = np.zeros(N_BOOTSTRAP)
        boot_u_auprc = np.zeros(N_BOOTSTRAP)
        boot_m_auprc = np.zeros(N_BOOTSTRAP)

        for b in range(N_BOOTSTRAP):
            boot_idx = rng.integers(0, n_prots, size=n_prots)
            boot_u_fmax[b], boot_u_auprc[b] = compute_fmax(unihpg_sub[boot_idx], label_sub[boot_idx])
            boot_m_fmax[b], boot_m_auprc[b] = compute_fmax(mmseqs_sub[boot_idx], label_sub[boot_idx])

        alpha = (1 - CI_LEVEL) / 2 * 100

        u_fmax_lo, u_fmax_hi = np.percentile(boot_u_fmax, [alpha, 100-alpha])
        m_fmax_lo, m_fmax_hi = np.percentile(boot_m_fmax, [alpha, 100-alpha])
        u_auprc_lo, u_auprc_hi = np.percentile(boot_u_auprc, [alpha, 100-alpha])
        m_auprc_lo, m_auprc_hi = np.percentile(boot_m_auprc, [alpha, 100-alpha])

        # Delta CI
        delta_fmax = boot_u_fmax - boot_m_fmax
        delta_lo, delta_hi = np.percentile(delta_fmax, [alpha, 100-alpha])

        print(f"\n  {stratum_label} (n={n_prots}):")
        print(f"    MMseqs Fmax:  {m_fmax:.4f}  [{m_fmax_lo:.4f}, {m_fmax_hi:.4f}]")
        print(f"    UniHPG Fmax:  {u_fmax:.4f}  [{u_fmax_lo:.4f}, {u_fmax_hi:.4f}]")
        print(f"    Delta Fmax:   {u_fmax-m_fmax:+.4f}  [{delta_lo:+.4f}, {delta_hi:+.4f}]")

        ns_results[stratum_label] = {
            "n_proteins": n_prots,
            "mmseqs_fmax": round(m_fmax, 4),
            "mmseqs_fmax_ci": [round(m_fmax_lo, 4), round(m_fmax_hi, 4)],
            "mmseqs_auprc": round(m_auprc, 4),
            "mmseqs_auprc_ci": [round(m_auprc_lo, 4), round(m_auprc_hi, 4)],
            "unihpg_fmax": round(u_fmax, 4),
            "unihpg_fmax_ci": [round(u_fmax_lo, 4), round(u_fmax_hi, 4)],
            "unihpg_auprc": round(u_auprc, 4),
            "unihpg_auprc_ci": [round(u_auprc_lo, 4), round(u_auprc_hi, 4)],
            "delta_fmax": round(u_fmax - m_fmax, 4),
            "delta_fmax_ci": [round(delta_lo, 4), round(delta_hi, 4)],
        }

    all_ci_results[ns_short] = ns_results

# ── Summary table ───────────────────────────────────────────────────────────
print("\n\n" + "=" * 90)
print("  BOOTSTRAP CI SUMMARY (1000 resamples, 95% CI)")
print("=" * 90)
for ns_short in ["BP", "MF", "CC"]:
    print(f"\n  {ns_short}:")
    print(f"  {'Stratum':<18} {'N':>4}  {'MMseqs Fmax':>22}  {'UniHPG Fmax':>22}  {'Delta':>22}")
    for stratum_label, _, _ in STRATA + [("Overall", 0, 0)]:
        r = all_ci_results.get(ns_short, {}).get(stratum_label, {})
        if not r: continue
        print(f"  {stratum_label:<18} {r['n_proteins']:>4}  "
              f"{r['mmseqs_fmax']:.4f} [{r['mmseqs_fmax_ci'][0]:.4f}-{r['mmseqs_fmax_ci'][1]:.4f}]  "
              f"{r['unihpg_fmax']:.4f} [{r['unihpg_fmax_ci'][0]:.4f}-{r['unihpg_fmax_ci'][1]:.4f}]  "
              f"{r['delta_fmax']:+.4f} [{r['delta_fmax_ci'][0]:+.4f}-{r['delta_fmax_ci'][1]:+.4f}]")

# ── Save ────────────────────────────────────────────────────────────────────
output_path = "review-stage/bootstrap_ci_results.json"
with open(output_path, "w") as f:
    json.dump({
        "n_bootstrap": N_BOOTSTRAP,
        "ci_level": CI_LEVEL,
        "seed": RNG_SEED,
        "results": all_ci_results,
    }, f, indent=2)
print(f"\nResults saved to {output_path}")
