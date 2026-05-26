"""
Fast bootstrap CIs for main results table.
Uses per-protein AUPRC bootstrap (O(n) per resample) + point-estimate Fmax.
Also computes paired Wilcoxon signed-rank test on per-protein AUPRC.
"""
import json, os, pickle
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
from scipy import stats

PRED_DIR = "outputs/eval_runs/ablation_transductive_full_inductive_mmseqs_preds/predictions"
MMSEQS_TMP = "mmseqs/tmp"
N_BOOT = 1000
SEED = 42
ALPHA = 2.5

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

def calculate_fmax(preds, labels):
    """Macro-averaged Fmax matching evaluate script."""
    n = 100
    fmax_score = 0.0
    idx = np.where(labels.sum(1) != 0)[0]
    if len(idx) != len(labels):
        labels = labels[idx]
        preds = preds[idx]
    if len(labels) == 0:
        return 0.0, 0.0
    for t in range(n + 1):
        threshold = t / n
        preds_bin = (preds > threshold).astype(int)
        tp = (preds_bin * labels).sum(axis=1)
        tp_fp = preds_bin.sum(axis=1)
        tp_fn = labels.sum(axis=1)
        with np.errstate(divide='ignore', invalid='ignore'):
            precision = np.divide(tp, tp_fp)
            precision[tp_fp == 0] = 0.0
            avg_precision = np.mean(precision)
            recall = np.divide(tp, tp_fn)
            avg_recall = np.mean(recall)
        denom = avg_precision + avg_recall
        score = 2 * avg_precision * avg_recall / denom if denom > 0 else 0.0
        if score > fmax_score:
            fmax_score = score
    # AUPRC (micro)
    p_micro, r_micro, _ = precision_recall_curve(labels.ravel(), preds.ravel())
    auprc = auc(r_micro, p_micro)
    return fmax_score, auprc

def per_protein_auprc(pred_matrix, label_matrix):
    n = pred_matrix.shape[0]
    aucs = np.zeros(n)
    for i in range(n):
        if label_matrix[i].sum() == 0:
            aucs[i] = np.nan
            continue
        aucs[i] = average_precision_score(label_matrix[i], pred_matrix[i])
    return aucs

rng = np.random.default_rng(SEED)
results = {}

for ns_short, ns_file, pred_prefix in [
    ("BP", "biological_process", "ind_test_biological_process"),
    ("MF", "molecular_function", "ind_test_molecular_function"),
    ("CC", "cellular_component", "ind_test_cellular_component"),
]:
    print(f"\n{'='*60}")
    print(f"  {ns_short}")
    print(f"{'='*60}")

    cat = ind_data["ind_test"][ns_file]
    test_proteins = cat["proteins"]
    test_annos = cat["prop_annotations"]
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

    label_mat = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, annos in enumerate(test_annos):
        for idx in annos:
            if 0 <= idx < n_go:
                label_mat[i, idx] = 1.0

    mmseqs_file = os.path.join(MMSEQS_TMP, f"v5_mmseqs_hits_ind_test_{ns_file}.tsv")
    top_hit = load_top_hit_target(mmseqs_file)
    train_cat = ind_data["train"][ns_file]
    train_anno_map = {p: set(a) for p, a in zip(train_cat["proteins"], train_cat["prop_annotations"])}

    mmseqs_pred = np.zeros((len(test_proteins), n_go), dtype=np.float32)
    for i, p in enumerate(test_proteins):
        if p in top_hit:
            tname, _ = top_hit[p]
            if tname in train_anno_map:
                for gi in train_anno_map[tname]:
                    if 0 <= gi < n_go:
                        mmseqs_pred[i, gi] = 1.0

    # Point estimates (macro Fmax + micro AUPRC)
    u_fmax, u_auprc = calculate_fmax(unihpg_preds.copy(), label_mat.copy())
    m_fmax, m_auprc = calculate_fmax(mmseqs_pred.copy(), label_mat.copy())

    # Per-protein AUPRC (fast bootstrap)
    u_pa = per_protein_auprc(unihpg_preds, label_mat)
    m_pa = per_protein_auprc(mmseqs_pred, label_mat)
    valid = ~(np.isnan(u_pa) | np.isnan(m_pa))
    u_pa_v, m_pa_v = u_pa[valid], m_pa[valid]
    n_valid = len(u_pa_v)

    # Paired Wilcoxon test
    stat, pvalue = stats.wilcoxon(u_pa_v, m_pa_v, alternative='greater')

    # Bootstrap CIs for per-protein AUPRC
    boot_u_pa = np.zeros(N_BOOT)
    boot_m_pa = np.zeros(N_BOOT)
    for b in range(N_BOOT):
        bi = rng.integers(0, n_valid, size=n_valid)
        boot_u_pa[b] = u_pa_v[bi].mean()
        boot_m_pa[b] = m_pa_v[bi].mean()

    u_pa_lo, u_pa_hi = np.percentile(boot_u_pa, [ALPHA, 100-ALPHA])
    m_pa_lo, m_pa_hi = np.percentile(boot_m_pa, [ALPHA, 100-ALPHA])
    delta_pa = boot_u_pa - boot_m_pa
    dpa_lo, dpa_hi = np.percentile(delta_pa, [ALPHA, 100-ALPHA])

    print(f"  UniHPG Fmax={u_fmax:.4f}  Micro-AUPRC={u_auprc:.4f}")
    print(f"  MMseqs Fmax={m_fmax:.4f}  Micro-AUPRC={m_auprc:.4f}")
    print(f"  Delta Fmax={u_fmax-m_fmax:+.4f}  Delta Micro-AUPRC={u_auprc-m_auprc:+.4f}")
    print(f"  UniHPG pAUPRC={u_pa_v.mean():.4f} [{u_pa_lo:.4f}, {u_pa_hi:.4f}]")
    print(f"  MMseqs pAUPRC={m_pa_v.mean():.4f} [{m_pa_lo:.4f}, {m_pa_hi:.4f}]")
    print(f"  Delta pAUPRC={u_pa_v.mean()-m_pa_v.mean():+.4f} [{dpa_lo:+.4f}, {dpa_hi:+.4f}]")
    print(f"  Wilcoxon: stat={stat:.1f}, p={pvalue:.2e}")

    results[ns_short] = {
        "unihpg_fmax": round(u_fmax, 4),
        "unihpg_auprc": round(u_auprc, 4),
        "mmseqs_fmax": round(m_fmax, 4),
        "mmseqs_auprc": round(m_auprc, 4),
        "delta_fmax": round(u_fmax - m_fmax, 4),
        "delta_auprc": round(u_auprc - m_auprc, 4),
        "unihpg_pauprc": round(float(u_pa_v.mean()), 4),
        "unihpg_pauprc_ci": [round(u_pa_lo, 4), round(u_pa_hi, 4)],
        "mmseqs_pauprc": round(float(m_pa_v.mean()), 4),
        "mmseqs_pauprc_ci": [round(m_pa_lo, 4), round(m_pa_hi, 4)],
        "delta_pauprc": round(float(u_pa_v.mean() - m_pa_v.mean()), 4),
        "delta_pauprc_ci": [round(dpa_lo, 4), round(dpa_hi, 4)],
        "wilcoxon_stat": round(float(stat), 1),
        "wilcoxon_p": float(f"{pvalue:.4e}"),
        "n_proteins": int(len(test_proteins)),
        "n_valid": int(n_valid),
    }

print("\n" + "="*80)
print("  MAIN RESULTS: BOOTSTRAP CI + WILCOXON TEST SUMMARY")
print("="*80)
for ns in ["BP", "MF", "CC"]:
    r = results[ns]
    print(f"\n  {ns} (n={r['n_proteins']}, valid={r['n_valid']}):")
    print(f"    UniHPG Fmax={r['unihpg_fmax']:.4f}, MMseqs Fmax={r['mmseqs_fmax']:.4f}, Delta={r['delta_fmax']:+.4f}")
    print(f"    UniHPG pAUPRC={r['unihpg_pauprc']:.4f} [{r['unihpg_pauprc_ci'][0]:.4f}, {r['unihpg_pauprc_ci'][1]:.4f}]")
    print(f"    MMseqs pAUPRC={r['mmseqs_pauprc']:.4f} [{r['mmseqs_pauprc_ci'][0]:.4f}, {r['mmseqs_pauprc_ci'][1]:.4f}]")
    print(f"    Delta pAUPRC={r['delta_pauprc']:+.4f} [{r['delta_pauprc_ci'][0]:+.4f}, {r['delta_pauprc_ci'][1]:+.4f}]")
    print(f"    Wilcoxon: p={r['wilcoxon_p']:.2e} (UniHPG > MMseqs)")

out = "review-stage/bootstrap_ci_main_results.json"
with open(out, "w") as f:
    json.dump({"n_bootstrap": N_BOOT, "ci_level": 0.95, "seed": SEED, "results": results}, f, indent=2)
print(f"\nSaved to {out}")
