"""
Generate query FASTA for all inductive test proteins and run MMseqs2 search.
Then run retrieval-difficulty analysis with per-stratum Fmax.
"""
import json
import os
import subprocess
import sys
import numpy as np
from collections import defaultdict
from sklearn.metrics import precision_recall_curve, auc

DATA_DIR = "data/ProteinGO_Real"
MMSEQS_TMP = "mmseqs/tmp"
TARGET_FASTA = os.path.join(MMSEQS_TMP, "train_plus_test_data.fasta")
MMSEQS_BIN = "/home/dataset-local/data_local/wengchuangchuang/LLaGO/mmseqs/mmseqs/bin/mmseqs"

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
all_test_proteins = set()
for h, r, t in test_triples:
    if r == REL_NAME:
        t_name = id2entity.get(t, "")
        if t_name.startswith("GO::"):
            go_id = t_name[4:]
            ns = go_namespace_map.get(go_id, "")
            if ns:
                ns_test_labels[ns][h].add(t)
                all_test_proteins.add(h)

print(f"Total inductive test proteins with GO labels: {len(all_test_proteins)}")

# ── Load training triples for label transfer ────────────────────────────────
train_triples = load_triples(os.path.join(DATA_DIR, "inductive_train.tsv"))
train_protein_gos = defaultdict(set)  # eid -> {go_eids}
train_eids = set()
for h, r, t in train_triples:
    if r == REL_NAME:
        train_protein_gos[h].add(t)
        train_eids.add(h)

print(f"Training proteins with GO labels: {len(train_protein_gos)}")

# ── Build query FASTA ───────────────────────────────────────────────────────
# Map entity IDs to bare protein names for FASTA lookup
eid_to_bare_name = {}
for entity_name, eid in entity2id.items():
    if entity_name.startswith("Protein::"):
        bare = entity_name[9:]
        eid_to_bare_name[eid] = bare

# Load sequences from target FASTA
print("Loading sequences from target FASTA...")
seq_map = {}
with open(TARGET_FASTA) as f:
    name = None
    seq_parts = []
    for line in f:
        if line.startswith(">"):
            if name:
                seq_map[name] = "".join(seq_parts)
            name = line[1:].strip().split()[0]
            seq_parts = []
        else:
            seq_parts.append(line.strip())
    if name:
        seq_map[name] = "".join(seq_parts)
print(f"  Loaded {len(seq_map)} sequences")

# Write query FASTA for all inductive test proteins
query_fasta = os.path.join(MMSEQS_TMP, "all_ind_test_queries.fasta")
written = 0
missing = 0
with open(query_fasta, "w") as f:
    for eid in sorted(all_test_proteins):
        bare_name = eid_to_bare_name.get(eid, "")
        if not bare_name or bare_name not in seq_map:
            missing += 1
            continue
        seq = seq_map[bare_name]
        f.write(f">{bare_name}\n")
        for i in range(0, len(seq), 80):
            f.write(seq[i:i+80] + "\n")
        written += 1

print(f"Query FASTA: {written} written, {missing} missing sequences")
print(f"Saved to: {query_fasta}")

# ── Run MMseqs search ───────────────────────────────────────────────────────
out_tsv = os.path.join(MMSEQS_TMP, "all_ind_test_vs_all_hits.tsv")

if os.path.exists(out_tsv):
    print(f"\nMMseqs hits already exist: {out_tsv}")
else:
    print("\nRunning MMseqs search...")
    db_root = "mmseqs/cache_all_ind_test"
    os.makedirs(db_root, exist_ok=True)

    # Import and run
    sys.path.insert(0, ".")
    from mmseqs.cached_search import cached_search_to_tsv

    result = cached_search_to_tsv(
        db_root=db_root,
        target_fasta=TARGET_FASTA,
        query_fasta=query_fasta,
        mmseqs_bin=MMSEQS_BIN,
        threads=16,
        format_output="query,target,bits,evalue,fident",
        out_tsv=out_tsv,
        force=True,
    )
    print(f"MMseqs search complete: {result}")

# ── Parse MMseqs hits ───────────────────────────────────────────────────────
print("\nParsing MMseqs hits...")

# Get top hit (by bits) per query, filtering to training proteins only
top_hits = {}  # query_bare_name -> (target_eid, bits, fident)
with open(out_tsv) as f:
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
        t_eid = None
        if t in entity2id:
            t_eid = entity2id[t]
        elif f"Protein::{t}" in entity2id:
            t_eid = entity2id[f"Protein::{t}"]
        if t_eid is None or t_eid not in train_eids:
            continue
        if q not in top_hits or bits > top_hits[q][1]:
            top_hits[q] = (t_eid, bits, fident)

print(f"Queries with training hits: {len(top_hits)}")

# Map query bare names to entity IDs
query_bare_to_eid = {}
for eid in all_test_proteins:
    bare = eid_to_bare_name.get(eid, "")
    if bare:
        query_bare_to_eid[bare] = eid

# Build protein_identity dict (eid -> fident)
protein_identity = {}  # eid -> top hit fident
for q_bare, (t_eid, bits, fident) in top_hits.items():
    if q_bare in query_bare_to_eid:
        protein_identity[query_bare_to_eid[q_bare]] = fident

print(f"Proteins with identity data: {len(protein_identity)}")

# ── Stratify ────────────────────────────────────────────────────────────────
STRATA = [
    ("Hard (<30%)", 0.0, 0.30),
    ("Medium (30-60%)", 0.30, 0.60),
    ("Easy (>60%)", 0.60, 1.01),
]

print("\n=== Top-Hit Sequence Identity Distribution ===")
for label, lo, hi in STRATA:
    ids = [eid for eid, fid in protein_identity.items() if lo <= fid < hi]
    pct = 100 * len(ids) / max(len(protein_identity), 1)
    print(f"  {label}: {len(ids)} proteins ({pct:.1f}%)")

# ── Compute Fmax ────────────────────────────────────────────────────────────
def compute_fmax(pred_matrix, label_matrix):
    if label_matrix.sum() <= 0:
        return 0.0, 0.0, 0
    precision, recall, _ = precision_recall_curve(label_matrix.ravel(), pred_matrix.ravel())
    f_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    fmax = float(np.max(f_scores))
    auprc = float(auc(recall, precision))
    return fmax, auprc, int(label_matrix.sum())

# ── Per-stratum MMseqs-only Fmax ────────────────────────────────────────────
print("\n=== Per-Stratum MMseqs-Only Fmax ===")

results_summary = {}

for ns_short, ns_file in [("BP", "biological_process"), ("MF", "molecular_function"), ("CC", "cellular_component")]:
    print(f"\n--- {ns_short} ({ns_file}) ---")

    ns_go_eids = set()
    for go_id, ns in go_namespace_map.items():
        if ns == ns_file and go_id in go_entity_ids:
            ns_go_eids.add(go_entity_ids[go_id])

    test_prots = set(ns_test_labels[ns_file].keys())
    if not test_prots:
        print("  No test proteins with labels")
        continue

    ns_go_sorted = sorted(ns_go_eids)
    go_to_col = {g: i for i, g in enumerate(ns_go_sorted)}
    n_go = len(ns_go_sorted)

    for label, lo, hi in STRATA:
        stratum_eids = [eid for eid in test_prots
                        if eid in protein_identity and lo <= protein_identity[eid] < hi]

        if len(stratum_eids) < 5:
            print(f"  {label}: only {len(stratum_eids)} proteins — skipping")
            continue

        label_mat = np.zeros((len(stratum_eids), n_go), dtype=np.float32)
        mmseqs_pred = np.zeros((len(stratum_eids), n_go), dtype=np.float32)

        for i, eid in enumerate(stratum_eids):
            for go_eid in ns_test_labels[ns_file].get(eid, set()):
                if go_eid in go_to_col:
                    label_mat[i, go_to_col[go_eid]] = 1.0

            bare = eid_to_bare_name.get(eid, "")
            if bare in top_hits:
                t_eid, _, _ = top_hits[bare]
                for go_eid in train_protein_gos.get(t_eid, set()):
                    if go_eid in go_to_col:
                        mmseqs_pred[i, go_to_col[go_eid]] = 1.0

        mmseqs_fmax, mmseqs_auprc, n_labels = compute_fmax(mmseqs_pred, label_mat)
        print(f"  {label}: {len(stratum_eids)} proteins, {n_labels} labels, "
              f"MMseqs-only Fmax={mmseqs_fmax:.4f}, AUPRC={mmseqs_auprc:.4f}")
        results_summary[(ns_short, label)] = {
            "n_proteins": len(stratum_eids),
            "n_labels": n_labels,
            "mmseqs_fmax": mmseqs_fmax,
            "mmseqs_auprc": mmseqs_auprc,
        }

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

# Save results
output_path = "review-stage/retrieval_difficulty_results.json"
with open(output_path, "w") as f:
    json.dump({
        "strata": {label: {"lo": lo, "hi": hi} for label, lo, hi in STRATA},
        "identity_stats": {
            "n_proteins": len(all_fidents),
            "mean": float(np.mean(all_fidents)) if all_fidents else 0,
            "median": float(np.median(all_fidents)) if all_fidents else 0,
            "p10": float(np.percentile(all_fidents, 10)) if all_fidents else 0,
            "p25": float(np.percentile(all_fidents, 25)) if all_fidents else 0,
            "p75": float(np.percentile(all_fidents, 75)) if all_fidents else 0,
            "p90": float(np.percentile(all_fidents, 90)) if all_fidents else 0,
            "min": float(min(all_fidents)) if all_fidents else 0,
            "max": float(max(all_fidents)) if all_fidents else 0,
        },
        "per_stratum_mmseqs_fmax": {
            f"{ns}_{label}": v for (ns, label), v in results_summary.items()
        },
    }, f, indent=2)
print(f"\nResults saved to {output_path}")
