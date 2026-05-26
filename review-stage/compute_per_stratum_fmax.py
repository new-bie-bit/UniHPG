"""
Per-stratum retrieval-difficulty analysis:
Compare UniHPG vs MMseqs-only Fmax across Easy/Medium/Hard strata.
"""
import json
import os
import numpy as np
from collections import defaultdict
from sklearn.metrics import precision_recall_curve, auc

DATA_DIR = "data/ProteinGO_Real"
MMSEQS_HITS = "mmseqs/tmp/all_ind_test_vs_all_hits.tsv"
PRED_DIR = "outputs/eval_runs/ablation_transductive_full_inductive_mmseqs_preds/predictions"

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

# ── Load inductive test triples (ground truth) ─────────────────────────────
def load_triples(path):
    triples = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) != 3: continue
            h, r, t = parts
            if h in entity2id and t in entity2id:
                triples.append((entity2id[h], r, entity2id[t]))
    return triples

test_triples = load_triples(os.path.join(DATA_DIR, "inductive_test.tsv"))
REL_NAME = "UniProt::has_function::Protein:GO"

ns_test_labels = defaultdict(lambda: defaultdict(set))
for h, r, t in test_triples:
    if r == REL_NAME:
        t_name = id2entity.get(t, "")
        if t_name.startswith("GO::"):
            go_id = t_name[4:]
            ns = go_namespace_map.get(go_id, "")
            if ns:
                ns_test_labels[ns][h].add(t)

# ── Load training triples for MMseqs label transfer ─────────────────────────
train_triples = load_triples(os.path.join(DATA_DIR, "inductive_train.tsv"))
train_protein_gos = defaultdict(set)
train_eids = set()
for h, r, t in train_triples:
    if r == REL_NAME:
        train_protein_gos[h].add(t)
        train_eids.add(h)

# ── Parse MMseqs hits: top hit per query (training proteins only) ───────────
top_hits = {}  # query_bare_name -> (target_eid, bits, fident)
with open(MMSEQS_HITS) as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) < 5: continue
        q, t, bits_s, evalue_s, fident_s = parts[:5]
        try:
            bits = float(bits_s)
            fident = float(fident_s)
        except ValueError:
            continue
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

# ── Map bare name to entity ID ──────────────────────────────────────────────
bare_to_eid = {}
for entity_name, eid in entity2id.items():
    if entity_name.startswith("Protein::"):
        bare = entity_name[9:]
        bare_to_eid[bare] = eid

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

    # Load UniHPG predictions
    proteins_path = os.path.join(PRED_DIR, f"{pred_prefix}.proteins.json")
    go_ids_path = os.path.join(PRED_DIR, f"{pred_prefix}.go_ids.json")
    preds_path = os.path.join(PRED_DIR, f"{pred_prefix}.preds.npz")

    with open(proteins_path) as f:
        pred_proteins = json.load(f)  # bare names
    with open(go_ids_path) as f:
        pred_go_ids = json.load(f)    # GO IDs like "GO:0005622"

    pred_data = np.load(preds_path)
    unihpg_preds = pred_data['preds']  # (n_proteins, n_go)

    # Map GO IDs to entity IDs for ground truth
    go_id_to_col = {go_id: i for i, go_id in enumerate(pred_go_ids)}

    # Map bare protein names to entity IDs and MMseqs identity
    protein_info = []  # (bare_name, eid, fident)
    for bare in pred_proteins:
        eid = bare_to_eid.get(bare, None)
        if eid is None:
            continue
        fident = None
        if bare in top_hits:
            _, _, fident = top_hits[bare]
        protein_info.append((bare, eid, fident))

    print(f"  Loaded {len(pred_proteins)} predictions, {len(protein_info)} mapped to entity IDs")

    # Identity distribution
    fidents = [fi for _, _, fi in protein_info if fi is not None]
    print(f"  Proteins with MMseqs identity: {len(fidents)}/{len(protein_info)}")
    if fidents:
        print(f"  Identity: mean={np.mean(fidents):.3f}, median={np.median(fidents):.3f}")

    # Per-stratum analysis
    ns_results = {}
    for label, lo, hi in STRATA:
        # Get indices in pred_proteins that fall in this stratum
        stratum_indices = []
        for i, bare in enumerate(pred_proteins):
            eid = bare_to_eid.get(bare, None)
            if eid is None:
                continue
            if bare not in top_hits:
                continue
            _, _, fident = top_hits[bare]
            if lo <= fident < hi:
                stratum_indices.append(i)

        if len(stratum_indices) < 5:
            print(f"\n  {label}: only {len(stratum_indices)} proteins — skipping")
            continue

        # Build label matrix for this stratum
        n_go = len(pred_go_ids)
        label_mat = np.zeros((len(stratum_indices), n_go), dtype=np.float32)

        for row, idx in enumerate(stratum_indices):
            bare = pred_proteins[idx]
            eid = bare_to_eid.get(bare)
            if eid is None:
                continue
            gt_gos = ns_test_labels[ns_file].get(eid, set())
            for go_eid in gt_gos:
                go_name = id2entity.get(go_eid, "")
                if go_name.startswith("GO::"):
                    go_id = go_name[4:]
                    if go_id in go_id_to_col:
                        label_mat[row, go_id_to_col[go_id]] = 1.0

        # UniHPG predictions for this stratum
        unihpg_stratum = unihpg_preds[stratum_indices]
        unihpg_fmax, unihpg_auprc = compute_fmax(unihpg_stratum, label_mat)

        # MMseqs-only predictions for this stratum
        mmseqs_pred = np.zeros((len(stratum_indices), n_go), dtype=np.float32)
        for row, idx in enumerate(stratum_indices):
            bare = pred_proteins[idx]
            if bare in top_hits:
                t_eid, _, _ = top_hits[bare]
                for go_eid in train_protein_gos.get(t_eid, set()):
                    go_name = id2entity.get(go_eid, "")
                    if go_name.startswith("GO::"):
                        go_id = go_name[4:]
                        if go_id in go_id_to_col:
                            mmseqs_pred[row, go_id_to_col[go_id]] = 1.0

        mmseqs_fmax, mmseqs_auprc = compute_fmax(mmseqs_pred, label_mat)

        n_labels = int(label_mat.sum())
        delta = unihpg_fmax - mmseqs_fmax

        print(f"\n  {label} ({len(stratum_indices)} proteins, {n_labels} labels):")
        print(f"    MMseqs-only:  Fmax={mmseqs_fmax:.4f}  AUPRC={mmseqs_auprc:.4f}")
        print(f"    UniHPG:       Fmax={unihpg_fmax:.4f}  AUPRC={unihpg_auprc:.4f}")
        print(f"    Delta (UniHPG - MMseqs): {delta:+.4f}")

        ns_results[label] = {
            "n_proteins": len(stratum_indices),
            "n_labels": n_labels,
            "mmseqs_fmax": mmseqs_fmax,
            "mmseqs_auprc": mmseqs_auprc,
            "unihpg_fmax": unihpg_fmax,
            "unihpg_auprc": unihpg_auprc,
            "delta_fmax": delta,
        }

    all_results[ns_short] = ns_results

# ── Summary table ───────────────────────────────────────────────────────────
print("\n\n" + "=" * 80)
print("  SUMMARY TABLE")
print("=" * 80)
print(f"{'Namespace':<12} {'Stratum':<18} {'N':>5} {'MMseqs Fmax':>13} {'UniHPG Fmax':>13} {'Delta':>8}")
print("-" * 80)
for ns_short in ["BP", "MF", "CC"]:
    for label, _, _ in STRATA:
        r = all_results.get(ns_short, {}).get(label, {})
        if not r:
            continue
        print(f"{ns_short:<12} {label:<18} {r['n_proteins']:>5} "
              f"{r['mmseqs_fmax']:>13.4f} {r['unihpg_fmax']:>13.4f} {r['delta_fmax']:>+8.4f}")
    print()

# ── Save results ────────────────────────────────────────────────────────────
output_path = "review-stage/retrieval_difficulty_results.json"
with open(output_path, "w") as f:
    json.dump({
        "strata": {label: {"lo": lo, "hi": hi} for label, lo, hi in STRATA},
        "per_stratum_results": all_results,
    }, f, indent=2)
print(f"\nResults saved to {output_path}")
