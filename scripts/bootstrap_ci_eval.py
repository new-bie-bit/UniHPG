#!/usr/bin/env python3
"""
Bootstrap 95% CI for Fmax / AUPRC / Smin
同时输出标准 CAFA-style protein-centric Fmax 和 macro Fmax

用法:
  python scripts/bootstrap_ci_eval.py \
    --pred_dir outputs/eval_runs/inductive_mmseqs/predictions \
    --dataset_pkl data/origin/dataset_state_ind_dict.pkl \
    --split_key ind_test \
    --n_bootstrap 1000 \
    --output_tsv review-stage/fix_outputs/bootstrap_ci_results.tsv
"""

import argparse
import json
import os
import pickle
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_recall_curve, auc


def calculate_fmax_micro(preds, labels):
    """CAFA-style micro-averaged Fmax (protein-centric)"""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    idx = np.where(labels.sum(1) != 0)[0]
    if len(idx) == 0:
        return 0.0, 0.0, 0.0
    labels = labels[idx]
    preds = preds[idx]

    fmax = 0.0
    best_thresh = 0.0
    for t in range(101):
        threshold = t / 100.0
        pred_labels = (preds > threshold).astype(int)
        tp = (pred_labels * labels).sum()
        tp_fp = pred_labels.sum()
        tp_fn = labels.sum()
        if tp_fp == 0:
            precision = 0.0
        else:
            precision = tp / tp_fp
        if tp_fn == 0:
            recall = 0.0
        else:
            recall = tp / tp_fn
        denom = precision + recall
        if denom == 0:
            continue
        f = 2 * precision * recall / denom
        if f > fmax:
            fmax = f
            best_thresh = threshold

    precision_curve, recall_curve, _ = precision_recall_curve(labels.ravel(), preds.ravel())
    auprc = auc(recall_curve, precision_curve)
    return float(fmax), float(best_thresh), float(auprc)


def calculate_fmax_macro(preds, labels):
    """Macro-averaged Fmax (per-protein mean)"""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    idx = np.where(labels.sum(1) != 0)[0]
    if len(idx) == 0:
        return 0.0, 0.0, 0.0
    labels = labels[idx]
    preds = preds[idx]

    n_proteins = labels.shape[0]
    fmax_per_protein = []

    for i in range(n_proteins):
        p = preds[i]
        l = labels[i]
        best_f = 0.0
        for t in range(101):
            threshold = t / 100.0
            pred_label = (p > threshold).astype(int)
            tp = (pred_label * l).sum()
            tp_fp = pred_label.sum()
            tp_fn = l.sum()
            if tp_fp == 0:
                precision = 0.0
            else:
                precision = tp / tp_fp
            if tp_fn == 0:
                recall = 0.0
            else:
                recall = tp / tp_fn
            denom = precision + recall
            if denom == 0:
                continue
            f = 2 * precision * recall / denom
            if f > best_f:
                best_f = f
        fmax_per_protein.append(best_f)

    return float(np.mean(fmax_per_protein)), 0.0, 0.0


def calculate_smin(preds, labels, n=100):
    """Smin: minimum semantic distance (simplified)"""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    idx = np.where(labels.sum(1) != 0)[0]
    if len(idx) == 0:
        return float('inf')
    labels = labels[idx]
    preds = preds[idx]

    smin_val = float('inf')
    for t in range(n + 1):
        threshold = t / float(n)
        pred_labels = (preds > threshold).astype(int)
        tp = (pred_labels * labels).sum(1).astype(float)
        fp = (pred_labels * (1 - labels)).sum(1).astype(float)
        fn = ((1 - pred_labels) * labels).sum(1).astype(float)
        remaining = labels.sum(1) - tp
        ru = remaining.mean()
        mi = fp.mean()
        s = np.sqrt(ru ** 2 + mi ** 2)
        if s < smin_val:
            smin_val = s
    return float(smin_val)


def load_predictions(pred_dir, category, split_key="ind_test"):
    """Load predictions and labels from npz file (must contain both 'preds' and 'labels')"""
    candidates = [
        os.path.join(pred_dir, f"{split_key}_{category}.preds.npz"),
        os.path.join(pred_dir, f"predictions_{category}.npz"),
        os.path.join(pred_dir, f"{category}_preds.npz"),
    ]
    for pred_file in candidates:
        if os.path.exists(pred_file):
            data = np.load(pred_file)
            preds = data['preds']
            if 'labels' in data:
                labels = data['labels']
                return preds, labels, pred_file
            else:
                print(f"  WARNING: {pred_file} has no 'labels' key, skipping")
    return None, None, None


def bootstrap_metrics(preds, labels, n_bootstrap=1000, seed=42):
    """Compute bootstrap CI for Fmax (micro + macro), AUPRC, Smin"""
    rng = np.random.RandomState(seed)
    n = len(preds)

    metrics = {
        'fmax_micro': [],
        'fmax_macro': [],
        'auprc': [],
        'smin': []
    }

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        p = preds[idx]
        l = labels[idx]

        fmax_micro, _, auprc = calculate_fmax_micro(p, l)
        fmax_macro, _, _ = calculate_fmax_macro(p, l)
        smin = calculate_smin(p, l)

        metrics['fmax_micro'].append(fmax_micro)
        metrics['fmax_macro'].append(fmax_macro)
        metrics['auprc'].append(auprc)
        metrics['smin'].append(smin)

    results = {}
    for key in metrics:
        vals = np.array(metrics[key])
        mean = np.mean(vals)
        ci_low = np.percentile(vals, 2.5)
        ci_high = np.percentile(vals, 97.5)
        results[key] = {
            'mean': float(mean),
            'ci_low': float(ci_low),
            'ci_high': float(ci_high),
            'std': float(np.std(vals))
        }
    return results


def main():
    parser = argparse.ArgumentParser(description='Bootstrap CI for protein function prediction metrics')
    parser.add_argument('--pred_dir', type=str, required=True, help='Directory with prediction npz files')
    parser.add_argument('--dataset_pkl', type=str, default='data/origin/dataset_state_ind_dict.pkl')
    parser.add_argument('--split_key', type=str, default='ind_test')
    parser.add_argument('--n_bootstrap', type=int, default=1000)
    parser.add_argument('--output_tsv', type=str, default='review-stage/fix_outputs/bootstrap_ci_results.tsv')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_tsv), exist_ok=True)

    categories = ['biological_process', 'molecular_function', 'cellular_component']
    all_results = {}

    for cat in categories:
        print(f"\n{'='*60}")
        print(f"Processing: {cat}")

        preds, labels, pred_file = load_predictions(args.pred_dir, cat, args.split_key)
        if preds is None:
            print(f"  No predictions with labels found for {cat}, skipping")
            continue

        print(f"  Loaded {len(preds)} proteins, {preds.shape[1]} GO terms")
        print(f"  Predictions: {pred_file}")
        print(f"  Labels shape: {labels.shape}, positive ratio: {labels.mean():.4f}")

        # Point estimates
        fmax_micro_point, thresh_micro, auprc_point = calculate_fmax_micro(preds, labels)
        fmax_macro_point, _, _ = calculate_fmax_macro(preds, labels)
        smin_point = calculate_smin(preds, labels)

        print(f"  Point estimates:")
        print(f"    Fmax (micro/CAFA): {fmax_micro_point:.4f} (threshold={thresh_micro:.2f})")
        print(f"    Fmax (macro):      {fmax_macro_point:.4f}")
        print(f"    AUPRC:             {auprc_point:.4f}")
        print(f"    Smin:              {smin_point:.4f}")

        # Bootstrap CI
        print(f"  Running {args.n_bootstrap} bootstrap iterations...")
        ci = bootstrap_metrics(preds, labels, args.n_bootstrap, args.seed)

        print(f"  Bootstrap 95% CI:")
        for metric in ['fmax_micro', 'fmax_macro', 'auprc', 'smin']:
            r = ci[metric]
            print(f"    {metric}: {r['mean']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]")

        all_results[cat] = {
            'point': {
                'fmax_micro': fmax_micro_point,
                'fmax_macro': fmax_macro_point,
                'auprc': auprc_point,
                'smin': smin_point,
                'threshold': thresh_micro
            },
            'bootstrap_ci': ci,
            'n_proteins': len(preds),
            'n_go_terms': preds.shape[1]
        }

    # Write TSV
    with open(args.output_tsv, 'w') as f:
        f.write("category\tmetric\tpoint_estimate\tci_low\tci_high\tstd\tn_proteins\n")
        for cat in all_results:
            r = all_results[cat]
            for metric in ['fmax_micro', 'fmax_macro', 'auprc', 'smin']:
                f.write(f"{cat}\t{metric}\t{r['point'][metric]:.6f}\t"
                       f"{r['bootstrap_ci'][metric]['ci_low']:.6f}\t"
                       f"{r['bootstrap_ci'][metric]['ci_high']:.6f}\t"
                       f"{r['bootstrap_ci'][metric]['std']:.6f}\t"
                       f"{r['n_proteins']}\n")

    # Write JSON
    json_path = args.output_tsv.replace('.tsv', '.json')
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved to:")
    print(f"  TSV: {args.output_tsv}")
    print(f"  JSON: {json_path}")


if __name__ == '__main__':
    main()
