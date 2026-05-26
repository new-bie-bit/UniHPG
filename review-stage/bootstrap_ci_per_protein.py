"""
Fast bootstrap CI using per-protein AUPRC.
Instead of recomputing Fmax (full P-R curve) per resample,
resamples per-protein AUPRC values — O(1) per resample.
Also computes Fmax on the full dataset (point estimate).
"""
import json
import os
import pickle
import numpy as np
from sklearn.metrics import average_precision_score

PRED_DIR = "outputs/eval_runs/ablation_transductive_full_inductive_mmseqs_preds/predictions"
MMSEQS_TMP = "mmseqs/tmp"
N_BOOTSTRAP = 1000
RNG_SEED = 42
CI_ALPHA = 2.5

with open("data/origin/namespace_terms.pkl", "rb") as f:
    ns_terms = pickle.load(f)
with open("data/origin/dataset_state_ind_dict.pkl", "rb") as f:
    ind_data = pickle.load(f)

def load_top_hit_target(tsv_path):
    best = {}
    if not os.path.exists(tsv_path): return best
    with open(tsv_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5: continue
            q, t = parts[0], parts[1]
            try:
                bits = float(parts[2])
                fident = float(parts[4])
            except ValueError: continue
            if q not in best or bits > best[q][2]:
                best[q] = (t, fident, bits)
    return {q: (t, fi) for q, (t, fi, _) in best.items()}

def load_top_identity(tsv_path):
    top = {}
    if not os.path.exists(tsv_path): return top
    with open(tsv_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5: continue
            try: fident = float(parts[4])
            except ValueError: continue
            if parts[0] not in top or fident > top[parts[0]]:
                top[parts[0]] = fident
    return top

def compute_fmax(pred_matrix, label_matrix):
    """Fmax via sklearn (point estimate only)."""
    from sklearn.metrics import precision_recall_curve
    if label_matrix.sum() <= 0:
        return 0.0, 0.0
    precision, recall, _ = precision_recall_curve(label_matrix.ravel(), pred_matrix.ravel())
    f_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    return float(np.max(f_scores)), float(np.trapezoid(precision, recall))

def per_protein_auprc(pred_matrix, label_matrix):
    """Compute per-protein AUPRC. Returns array of length n_proteins."""
    n_proteins = pred_matrix.shape[0]
    aucs = np.zeros(n_proteins)
    for i in range(n_proteins):
        y_true = label_matrix[i]
        y_score = pred_matrix[i]
        if y_true.sum() == 0:
            aucs[i] = np.nan  # skip proteins with no positive labels
            continue
        aucs[i] = average_precision_score(y_true, y_score)
    return aucs

STRATA = [
    ("Hard (<30%)", 0.0, 0.30),
    ("Medium (30-60%)", 0.30, 0.60),
    ("Easy (>60%)", 0.60, 1.01),
]

rng = np.random.default_rng(RNG_SEED)
all_results = {}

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

    with open(os.path.join(PRED_DIR, f"{pred_prefix}.proteins.json")) as f:
        pred_proteins = json.load(f)
    with open(os.path.join(PRED_DIR, f"{pred_prefix}.go_ids.json")) as f:
        pred_go_ids = json.load(f)
    pred_data = np.load(os.path.join(PRED_DIR, f"{pred_prefix}.preds.npz"))
    unihpg_preds = pred_data["preds"]
    assert pred_proteins == test_proteins

    mmseqs_file = os.path.join(MMSEQS_TMP, f"v5_mmseqs_hits_ind_test_{ns_file}.tsv")
    top_identity = load_top_identity(mmseqs_file)
    top_hit_targets = load_top_hit_target(mmseqs_file)

    train_cat = ind_data["train"][ns_file]
    train_anno_map = {p: set(a) for p, a in zip(train_cat["proteins"], train_cat["prop_annotations"])}

    # Build label matrix
    label_mat = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, annos in enumerate(test_annotations):
        for idx in annos:
            if 0 <= idx < n_go:
                label_mat[i, idx] = 1.0

    # Build MMseqs prediction matrix
    mmseqs_pred = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, p in enumerate(test_proteins):
        if p in top_hit_targets:
            tname, _ = top_hit_targets[p]
            if tname in train_anno_map:
                for gi in train_anno_map[tname]:
                    if 0 <= gi < n_go:
                        mmseqs_pred[i, gi] = 1.0

    ns_results = {}

    for label, lo, hi in STRATA + [("Overall", 0.0, 1.01)]:
        if label == "Overall":
            idx = np.arange(len(test_proteins))
        else:
            idx = np.array([i for i, p in enumerate(test_proteins)
                            if p in top_identity and lo <= top_identity[p] < hi])

        if len(idx) < 10:
            print(f"  {label}: only {len(idx)} proteins — skipping")
            continue

        u_sub = unihpg_preds[idx]
        m_sub = mmseqs_pred[idx]
        l_sub = label_mat[idx]

        # Point estimates (Fmax)
        u_fmax, _ = compute_fmax(u_sub, l_sub)
        m_fmax, _ = compute_fmax(m_sub, l_sub)

        # Per-protein AUPRC for bootstrap
        u_auprcs = per_protein_auprc(u_sub, l_sub)
        m_auprcs = per_protein_auprc(m_sub, l_sub)
        # Filter NaN (proteins with no positive labels)
        valid = ~(np.isnan(u_auprcs) | np.isnan(m_auprcs))
        u_auprcs = u_auprcs[valid]
        m_auprcs = m_auprcs[valid]
        n_valid = len(u_auprcs)

        # Bootstrap means of per-protein AUPRC
        boot_u = np.zeros(N_BOOTSTRAP)
        boot_m = np.zeros(N_BOOTSTRAP)
        for b in range(N_BOOTSTRAP):
            bi = rng.integers(0, n_valid, size=n_valid)
            boot_u[b] = u_auprcs[bi].mean()
            boot_m[b] = m_auprcs[bi].mean()

        u_lo, u_hi = np.percentile(boot_u, [CI_ALPHA, 100-CI_ALPHA])
        m_lo, m_hi = np.percentile(boot_m, [CI_ALPHA, 100-CI_ALPHA])
        delta = boot_u - boot_m
        d_lo, d_hi = np.percentile(delta, [CI_ALPHA, 100-CI_ALPHA])

        print(f"\n  {label} (n={len(idx)}, valid={n_valid}):")
        print(f"    Fmax point:   MMseqs={m_fmax:.4f}  UniHPG={u_fmax:.4f}  Delta={u_fmax-m_fmax:+.4f}")
        print(f"    Mean pAUPRC:  MMseqs={m_auprcs.mean():.4f} [{m_lo:.4f}, {m_hi:.4f}]")
        print(f"    Mean pAUPRC:  UniHPG={u_auprcs.mean():.4f} [{u_lo:.4f}, {u_hi:.4f}]")
        print(f"    Delta pAUPRC: {u_auprcs.mean()-m_auprcs.mean():+.4f} [{d_lo:+.4f}, {d_hi:+.4f}]")

        ns_results[label] = {
            "n_proteins": int(len(idx)),
            "n_valid": int(n_valid),
            "mmseqs_fmax": round(m_fmax, 4),
            "unihpg_fmax": round(u_fmax, 4),
            "delta_fmax": round(u_fmax - m_fmax, 4),
            "mmseqs_mean_pauprc": round(float(m_auprcs.mean()), 4),
            "mmseqs_mean_pauprc_ci": [round(m_lo, 4), round(m_hi, 4)],
            "unihpg_mean_pauprc": round(float(u_auprcs.mean()), 4),
            "unihpg_mean_pauprc_ci": [round(u_lo, 4), round(u_hi, 4)],
            "delta_pauprc": round(float(u_auprcs.mean() - m_auprcs.mean()), 4),
            "delta_pauprc_ci": [round(d_lo, 4), round(d_hi, 4)],
        }

    all_results[ns_short] = ns_results

# Summary
print("\n\n" + "=" * 100)
print("  BOOTSTRAP CI SUMMARY (1000 resamples, 95% CI, per-protein AUPRC)")
print("=" * 100)
for ns in ["BP", "MF", "CC"]:
    print(f"\n  {ns}:")
    print(f"  {'Stratum':<18} {'N':>4}  {'MMseqs Fmax':>12} {'UniHPG Fmax':>12} {'Δ Fmax':>8}  "
          f"{'MMseqs pAUPRC':>24}  {'UniHPG pAUPRC':>24}  {'Δ pAUPRC CI':>24}")
    for label, _, _ in STRATA + [("Overall", 0, 0)]:
        r = all_results.get(ns, {}).get(label, {})
        if not r: continue
        print(f"  {label:<18} {r['n_proteins']:>4}  {r['mmseqs_fmax']:>12.4f} {r['unihpg_fmax']:>12.4f} "
              f"{r['delta_fmax']:>+8.4f}  "
              f"{r['mmseqs_mean_pauprc']:.4f} [{r['mmseqs_mean_pauprc_ci'][0]:.4f}-{r['mmseqs_mean_pauprc_ci'][1]:.4f}]  "
              f"{r['unihpg_mean_pauprc']:.4f} [{r['unihpg_mean_pauprc_ci'][0]:.4f}-{r['unihpg_mean_pauprc_ci'][1]:.4f}]  "
              f"{r['delta_pauprc']:+.4f} [{r['delta_pauprc_ci'][0]:+.4f}-{r['delta_pauprc_ci'][1]:+.4f}]")

out = "review-stage/bootstrap_ci_results.json"
with open(out, "w") as f:
    json.dump({"n_bootstrap": N_BOOTSTRAP, "ci_level": 0.95, "seed": RNG_SEED, "results": all_results}, f, indent=2)
print(f"\nSaved to {out}")
