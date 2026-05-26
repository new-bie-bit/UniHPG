"""
Retrieval-difficulty analysis: stratify test proteins by MMseqs2 top-hit
sequence identity, then compare MMseqs-only vs UniHPG Fmax per stratum.
"""
import json
import os
import sys
import numpy as np
from collections import defaultdict
from sklearn.metrics import precision_recall_curve, auc

DATA_DIR = "data/ProteinGO_Real"
MMSEQS_TMP = "mmseqs/tmp"

# ── Load entity/relation dicts ──────────────────────────────────────────────
entity2id = {}
with open(os.path.join(DATA_DIR, "entities.dict")) as f:
    for line in f:
        eid, entity = line.strip().split("\t")
        entity2id[entity] = int(eid)
id2entity = {v: k for k, v in entity2id.items()}

# ── Load GO namespace map ───────────────────────────────────────────────────
with open(os.path.join(DATA_DIR, "go_namespace_map.json")) as f:
    go_namespace_map = json.load(f)

go_entity_ids = {}
for go_id, ns in go_namespace_map.items():
    ent_name = f"GO::{go_id}"
    if ent_name in entity2id:
        go_entity_ids[go_id] = entity2id[ent_name]

# ── Load inductive test triples ─────────────────────────────────────────────
def load_triples(path):
    triples = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3:
                continue
            h, r, t = parts
            if h in entity2id and t in entity2id:
                triples.append((entity2id[h], r, entity2id[t]))
    return triples

test_triples = load_triples(os.path.join(DATA_DIR, "inductive_test.tsv"))
REL_NAME = "UniProt::has_function::Protein:GO"

# Per-namespace test labels
ns_test_labels = defaultdict(lambda: defaultdict(set))  # ns -> pid -> {go_eids}
for h, r, t in test_triples:
    if r == REL_NAME:
        # Determine namespace of t
        t_name = id2entity.get(t, "")
        if t_name.startswith("GO::"):
            go_id = t_name[4:]
            ns = go_namespace_map.get(go_id, "")
            if ns:
                ns_test_labels[ns][h].add(t)

# ── Load MMseqs hits and get top-hit identity per query ─────────────────────
def load_top_hit_identity(tsv_path):
    """Return dict: query_name -> top_hit_fident"""
    top = {}
    if not os.path.exists(tsv_path):
        return top
    with open(tsv_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            q, t, bits_s, evalue_s, fident_s = parts[:5]
            try:
                fident = float(fident_s)
            except ValueError:
                continue
            if q not in top or fident > top[q]:
                top[q] = fident
    return top

# Collect top-hit identity across all namespaces
all_top_identity = {}
for ns_short, ns_file in [("BP", "biological_process"), ("MF", "molecular_function"), ("CC", "cellular_component")]:
    # Try v5 first, then regular
    for prefix in ["v5_mmseqs_hits", "mmseqs_hits"]:
        path = os.path.join(MMSEQS_TMP, f"{prefix}_ind_test_{ns_file}.tsv")
        hits = load_top_hit_identity(path)
        if hits:
            all_top_identity.update(hits)
            print(f"  Loaded {len(hits)} queries from {path}")
            break

# Map query names to entity IDs
query_name_to_eid = {}
for name in all_top_identity:
    # Query names might be like "Protein::SR5A3_HUMAN" or just "SR5A3_HUMAN"
    for prefix in ["Protein::", ""]:
        candidate = f"{prefix}{name}"
        if candidate in entity2id:
            query_name_to_eid[name] = entity2id[candidate]
            break

print(f"\nTotal queries with MMseqs hits: {len(all_top_identity)}")
print(f"Queries mapped to entity IDs: {len(query_name_to_eid)}")

# ── Get top-hit identity per test protein (entity ID) ───────────────────────
protein_identity = {}  # eid -> fident
for name, eid in query_name_to_eid.items():
    if name in all_top_identity:
        protein_identity[eid] = all_top_identity[name]

# ── Stratify ────────────────────────────────────────────────────────────────
STRATA = [
    ("Hard (<30%)", 0.0, 0.30),
    ("Medium (30-60%)", 0.30, 0.60),
    ("Easy (>60%)", 0.60, 1.01),
]

print("\n=== Top-Hit Sequence Identity Distribution ===")
for label, lo, hi in STRATA:
    ids = [eid for eid, fid in protein_identity.items() if lo <= fid < hi]
    print(f"  {label}: {len(ids)} proteins ({100*len(ids)/max(len(protein_identity),1):.1f}%)")

# ── MMseqs-only Fmax per stratum ────────────────────────────────────────────
# For MMseqs-only: transfer labels from top MMseqs hit
# Need: for each query, its top hit's GO annotations (from training set)

# Load training triples for label transfer
train_triples = load_triples(os.path.join(DATA_DIR, "inductive_train.tsv"))
train_protein_gos = defaultdict(set)  # eid -> {go_eids}
for h, r, t in train_triples:
    if r == REL_NAME:
        train_protein_gos[h].add(t)

# For each query, find its top MMseqs hit and get that hit's labels
def get_top_hit_with_labels(tsv_path, allowed_train_eids):
    """Return dict: query_name -> (top_hit_eid, fident)"""
    result = {}
    if not os.path.exists(tsv_path):
        return result
    best_bits = {}
    with open(tsv_path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            q, t, bits_s, evalue_s, fident_s = parts[:5]
            try:
                bits = float(bits_s)
                fident = float(fident_s)
            except ValueError:
                continue
            # Resolve target to entity ID
            t0 = t.split()[0]
            t_eid = None
            if t0 in entity2id:
                t_eid = entity2id[t0]
            elif f"Protein::{t0}" in entity2id:
                t_eid = entity2id[f"Protein::{t0}"]
            if t_eid is None or t_eid not in allowed_train_eids:
                continue
            if q not in best_bits or bits > best_bits[q][1]:
                best_bits[q] = (t_eid, bits, fident)
    for q, (t_eid, bits, fident) in best_bits.items():
        result[q] = (t_eid, fident)
    return result

train_eids = set(train_protein_gos.keys())

# Compute MMseqs-only Fmax
def compute_fmax(pred_matrix, label_matrix):
    """Compute Fmax from prediction and label matrices."""
    if label_matrix.sum() <= 0:
        return 0.0, 0.0, 0
    precision, recall, _ = precision_recall_curve(label_matrix.ravel(), pred_matrix.ravel())
    f_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    fmax = float(np.max(f_scores))
    auprc = float(auc(recall, precision))
    return fmax, auprc, int(label_matrix.sum())

print("\n=== Per-Stratum Analysis ===")

for ns_short, ns_file in [("BP", "biological_process"), ("MF", "molecular_function"), ("CC", "cellular_component")]:
    print(f"\n--- {ns_short} ({ns_file}) ---")

    # Get GO terms for this namespace
    ns_go_eids = set()
    for go_id, ns in go_namespace_map.items():
        if ns == ns_file and go_id in go_entity_ids:
            ns_go_eids.add(go_entity_ids[go_id])

    # Get test proteins with labels in this namespace
    test_prots = set(ns_test_labels[ns_file].keys())
    if not test_prots:
        print("  No test proteins with labels")
        continue

    # Build GO index for this namespace
    ns_go_sorted = sorted(ns_go_eids)
    go_to_col = {g: i for i, g in enumerate(ns_go_sorted)}
    n_go = len(ns_go_sorted)

    # Load MMseqs hits for this namespace
    for prefix in ["v5_mmseqs_hits", "mmseqs_hits"]:
        tsv_path = os.path.join(MMSEQS_TMP, f"{prefix}_ind_test_{ns_file}.tsv")
        if os.path.exists(tsv_path):
            break

    top_hits = get_top_hit_with_labels(tsv_path, train_eids)

    # Map query names to entity IDs for this namespace
    query_to_eid = {}
    for name in top_hits:
        for prefix in ["Protein::", ""]:
            candidate = f"{prefix}{name}"
            if candidate in entity2id:
                eid = entity2id[candidate]
                if eid in test_prots:
                    query_to_eid[name] = eid
                break

    # For each stratum, build prediction and label matrices
    for label, lo, hi in STRATA:
        stratum_prots = []
        for name, eid in query_to_eid.items():
            fident = protein_identity.get(eid, -1)
            if lo <= fident < hi:
                stratum_prots.append((name, eid))

        if len(stratum_prots) < 5:
            print(f"  {label}: only {len(stratum_prots)} proteins — skipping")
            continue

        # Build label matrix
        label_mat = np.zeros((len(stratum_prots), n_go), dtype=np.float32)
        # Build MMseqs-only prediction matrix (label transfer from top hit)
        mmseqs_pred = np.zeros((len(stratum_prots), n_go), dtype=np.float32)

        for i, (name, eid) in enumerate(stratum_prots):
            # Ground truth
            for go_eid in ns_test_labels[ns_file].get(eid, set()):
                if go_eid in go_to_col:
                    label_mat[i, go_to_col[go_eid]] = 1.0

            # MMseqs-only: transfer labels from top hit
            if name in top_hits:
                top_hit_eid, _ = top_hits[name]
                for go_eid in train_protein_gos.get(top_hit_eid, set()):
                    if go_eid in go_to_col:
                        mmseqs_pred[i, go_to_col[go_eid]] = 1.0

        mmseqs_fmax, mmseqs_auprc, n_labels = compute_fmax(mmseqs_pred, label_mat)
        print(f"  {label}: {len(stratum_prots)} proteins, {n_labels} labels, "
              f"MMseqs-only Fmax={mmseqs_fmax:.4f}, AUPRC={mmseqs_auprc:.4f}")

# ── Summary statistics ──────────────────────────────────────────────────────
print("\n=== Summary: Identity Distribution ===")
all_fidents = sorted(protein_identity.values(), reverse=True)
if all_fidents:
    print(f"  N proteins: {len(all_fidents)}")
    print(f"  Mean identity: {np.mean(all_fidents):.4f}")
    print(f"  Median identity: {np.median(all_fidents):.4f}")
    print(f"  P10: {np.percentile(all_fidents, 10):.4f}")
    print(f"  P25: {np.percentile(all_fidents, 25):.4f}")
    print(f"  P75: {np.percentile(all_fidents, 75):.4f}")
    print(f"  P90: {np.percentile(all_fidents, 90):.4f}")
    print(f"  Min: {min(all_fidents):.4f}")
    print(f"  Max: {max(all_fidents):.4f}")

    for label, lo, hi in STRATA:
        n = sum(1 for f in all_fidents if lo <= f < hi)
        print(f"  {label}: {n} ({100*n/len(all_fidents):.1f}%)")
