"""
Fast bootstrap confidence intervals for Fmax/AUPRC.
Uses vectorized computation instead of sklearn for speed.
"""
import json
import os
import pickle
import numpy as np
from tqdm import tqdm

PRED_DIR = "outputs/eval_runs/ablation_transductive_full_inductive_mmseqs_preds/predictions"
MMSEQS_TMP = "mmseqs/tmp"
N_BOOTSTRAP = 1000
RNG_SEED = 42
CI_ALPHA = 2.5  # for 95% CI

# ── Load data ───────────────────────────────────────────────────────────────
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

def fast_fmax(pred_flat, label_flat):
    """Fast Fmax computation via sorted threshold sweep."""
    if label_flat.sum() <= 0:
        return 0.0, 0.0
    # Sort by prediction score descending
    order = np.argsort(-pred_flat)
    labels_sorted = label_flat[order]
    # Cumulative sums for TP, FP
    tp = np.cumsum(labels_sorted)
    fp = np.cumsum(1 - labels_sorted)
    total_pos = label_flat.sum()
    total_neg = len(label_flat) - total_pos
    # Precision and recall at each threshold
    precision = tp / (tp + fp)
    recall = tp / total_pos
    # F1 at each point
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-8, None)
    # AUPRC via trapezoidal rule (recall is decreasing, sort it)
    # Note: need unique recall values for proper AUPRC
    fmax = float(f1.max())
    # Simple AUPRC: sort by recall ascending
    recall_order = np.argsort(recall)
    r_sorted = recall[recall_order]
    p_sorted = precision[recall_order]
    auprc = float(np.trapezoid(p_sorted, r_sorted))
    return fmax, auprc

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

    with open(os.path.join(PRED_DIR, f"{pred_prefix}.proteins.json")) as f:
        pred_proteins = json.load(f)
    with open(os.path.join(PRED_DIR, f"{pred_prefix}.go_ids.json")) as f:
        pred_go_ids = json.load(f)
    pred_data = np.load(os.path.join(PRED_DIR, f"{pred_prefix}.preds.npz"))
    unihpg_preds = pred_data["preds"]

    assert pred_proteins == test_proteins
    assert pred_go_ids == go_ids

    mmseqs_file = os.path.join(MMSEQS_TMP, f"v5_mmseqs_hits_ind_test_{ns_file}.tsv")
    top_identity = load_top_identity(mmseqs_file)
    top_hit_targets = load_top_hit_target(mmseqs_file)

    train_cat = ind_data["train"][ns_file]
    train_annos = train_cat["prop_annotations"]
    train_anno_map = {p: set(a) for p, a in zip(train_cat["proteins"], train_annos)}

    label_mat = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, annos in enumerate(test_annotations):
        for idx in annos:
            if 0 <= idx < n_go:
                label_mat[i, idx] = 1.0

    mmseqs_pred = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, p in enumerate(test_proteins):
        if p in top_hit_targets:
            target_name, _ = top_hit_targets[p]
            if target_name in train_anno_map:
                for go_idx in train_anno_map[target_name]:
                    if 0 <= go_idx < n_go:
                        mmseqs_pred[i, go_idx] = 1.0

    ns_results = {}

    for stratum_label, lo, hi in STRATA + [("Overall", 0.0, 1.01)]:
        if stratum_label == "Overall":
            indices = np.array(range(len(test_proteins)))
        else:
            indices = np.array([i for i, p in enumerate(test_proteins)
                                if p in top_identity and lo <= top_identity[p] < hi])

        if len(indices) < 10:
            continue

        n_prots = len(indices)
        u_sub = unihpg_preds[indices]
        m_sub = mmseqs_pred[indices]
        l_sub = label_mat[indices]

        # Overall metrics
        u_fmax, u_auprc = fast_fmax(u_sub.ravel(), l_sub.ravel())
        m_fmax, m_auprc = fast_fmax(m_sub.ravel(), l_sub.ravel())

        # Bootstrap: resample proteins, flatten, compute Fmax
        boot_u_fmax = np.zeros(N_BOOTSTRAP)
        boot_m_fmax = np.zeros(N_BOOTSTRAP)

        print(f"  Bootstrapping {stratum_label} (n={n_prots})...")
        for b in tqdm(range(N_BOOTSTRAP), desc=f"  {ns_short}-{stratum_label}", leave=False):
            boot_idx = rng.integers(0, n_prots, size=n_prots)
            bu = u_sub[boot_idx].ravel()
            bm = m_sub[boot_idx].ravel()
            bl = l_sub[boot_idx].ravel()
            boot_u_fmax[b], _ = fast_fmax(bu, bl)
            boot_m_fmax[b], _ = fast_fmax(bm, bl)

        u_lo, u_hi = np.percentile(boot_u_fmax, [CI_ALPHA, 100-CI_ALPHA])
        m_lo, m_hi = np.percentile(boot_m_fmax, [CI_ALPHA, 100-CI_ALPHA])
        delta = boot_u_fmax - boot_m_fmax
        d_lo, d_hi = np.percentile(delta, [CI_ALPHA, 100-CI_ALPHA])

        print(f"    MMseqs Fmax:  {m_fmax:.4f}  [{m_lo:.4f}, {m_hi:.4f}]")
        print(f"    UniHPG Fmax:  {u_fmax:.4f}  [{u_lo:.4f}, {u_hi:.4f}]")
        print(f"    Delta Fmax:   {u_fmax-m_fmax:+.4f}  [{d_lo:+.4f}, {d_hi:+.4f}]")

        ns_results[stratum_label] = {
            "n_proteins": int(n_prots),
            "mmseqs_fmax": round(m_fmax, 4),
            "mmseqs_fmax_ci": [round(m_lo, 4), round(m_hi, 4)],
            "unihpg_fmax": round(u_fmax, 4),
            "unihpg_fmax_ci": [round(u_lo, 4), round(u_hi, 4)],
            "delta_fmax": round(u_fmax - m_fmax, 4),
            "delta_fmax_ci": [round(d_lo, 4), round(d_hi, 4)],
        }

    all_ci_results[ns_short] = ns_results

# ── Summary ─────────────────────────────────────────────────────────────────
print("\n\n" + "=" * 90)
print("  BOOTSTRAP CI SUMMARY (1000 resamples, 95% CI)")
print("=" * 90)
for ns_short in ["BP", "MF", "CC"]:
    print(f"\n  {ns_short}:")
    print(f"  {'Stratum':<18} {'N':>4}  {'MMseqs Fmax':>22}  {'UniHPG Fmax':>22}  {'Delta':>22}")
    for label, _, _ in STRATA + [("Overall", 0, 0)]:
        r = all_ci_results.get(ns_short, {}).get(label, {})
        if not r: continue
        print(f"  {label:<18} {r['n_proteins']:>4}  "
              f"{r['mmseqs_fmax']:.4f} [{r['mmseqs_fmax_ci'][0]:.4f}-{r['mmseqs_fmax_ci'][1]:.4f}]  "
              f"{r['unihpg_fmax']:.4f} [{r['unihpg_fmax_ci'][0]:.4f}-{r['unihpg_fmax_ci'][1]:.4f}]  "
              f"{r['delta_fmax']:+.4f} [{r['delta_fmax_ci'][0]:+.4f}-{r['delta_fmax_ci'][1]:+.4f}]")

output_path = "review-stage/bootstrap_ci_results.json"
with open(output_path, "w") as f:
    json.dump({"n_bootstrap": N_BOOTSTRAP, "ci_level": 0.95, "seed": RNG_SEED, "results": all_ci_results}, f, indent=2)
print(f"\nResults saved to {output_path}")
