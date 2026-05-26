#!/usr/bin/env python3
"""
Analysis script for Auto Review Loop Round 1, Fix #1 & #2:
1. Data leakage analysis: protein overlap between transductive train and inductive test
2. Dataset statistics comparison between transductive and inductive splits
"""
import os
import sys
from collections import defaultdict, Counter

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "ProteinGO_Real")

def load_triples(path):
    triples = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                triples.append(tuple(parts))
    return triples

def extract_proteins(triples):
    proteins = set()
    for h, r, t in triples:
        if h.startswith("Protein::"):
            proteins.add(h)
        if t.startswith("Protein::"):
            proteins.add(t)
    return proteins

def extract_has_function(triples):
    """Extract protein->GO annotations"""
    annotations = defaultdict(set)
    for h, r, t in triples:
        if "has_function" in r and h.startswith("Protein::") and t.startswith("GO::"):
            annotations[h].add(t)
    return annotations

def extract_ppi(triples):
    """Extract PPI edges"""
    ppi = defaultdict(set)
    for h, r, t in triples:
        if "interacts" in r and h.startswith("Protein::") and t.startswith("Protein::"):
            ppi[h].add(t)
            ppi[t].add(h)
    return ppi

def k_hop_neighbors(proteins, ppi_graph, k):
    """Find all proteins within k hops of given proteins"""
    visited = set(proteins)
    frontier = set(proteins)
    for _ in range(k):
        next_frontier = set()
        for p in frontier:
            for neighbor in ppi_graph.get(p, set()):
                if neighbor not in visited:
                    next_frontier.add(neighbor)
                    visited.add(neighbor)
        frontier = next_frontier
    return visited

def namespace_from_go(go_id):
    """Infer namespace from GO term (simplified)"""
    # This is a rough heuristic; proper mapping needs ontology
    return "unknown"

def main():
    # Load all split files
    files = {
        "train.tsv": "transductive_train",
        "valid.tsv": "transductive_valid",
        "test.tsv": "transductive_test",
        "inductive_train.tsv": "inductive_train",
        "inductive_valid.tsv": "inductive_valid",
        "inductive_test.tsv": "inductive_test",
    }
    
    all_triples = {}
    for fname, label in files.items():
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            all_triples[label] = load_triples(path)
            print(f"Loaded {label}: {len(all_triples[label])} triples")
        else:
            print(f"MISSING: {path}")
    
    print("\n" + "="*80)
    print("LEAKAGE ANALYSIS: Transductive Train vs Inductive Test")
    print("="*80)
    
    # Extract proteins from each split
    trans_train_proteins = extract_proteins(all_triples.get("transductive_train", []))
    trans_test_proteins = extract_proteins(all_triples.get("transductive_test", []))
    ind_train_proteins = extract_proteins(all_triples.get("inductive_train", []))
    ind_test_proteins = extract_proteins(all_triples.get("inductive_test", []))
    
    print(f"\nProtein counts:")
    print(f"  Transductive train: {len(trans_train_proteins)}")
    print(f"  Transductive test:  {len(trans_test_proteins)}")
    print(f"  Inductive train:    {len(ind_train_proteins)}")
    print(f"  Inductive test:     {len(ind_test_proteins)}")
    
    # Direct overlap check
    direct_overlap_trans_ind_test = trans_train_proteins & ind_test_proteins
    print(f"\n*** Direct protein overlap: transductive_train ∩ inductive_test = {len(direct_overlap_trans_ind_test)} ***")
    if direct_overlap_trans_ind_test:
        print(f"  WARNING: Direct overlap found! Sample: {list(direct_overlap_trans_ind_test)[:5]}")
    else:
        print(f"  OK: No direct protein overlap between training and test sets.")
    
    # Check if transductive test and inductive test overlap
    test_overlap = trans_test_proteins & ind_test_proteins
    print(f"  Transductive test ∩ inductive test = {len(test_overlap)}")
    
    # Build PPI graph from ALL transductive data (train+valid+test)
    all_trans_triples = all_triples.get("transductive_train", []) + \
                        all_triples.get("transductive_valid", []) + \
                        all_triples.get("transductive_test", [])
    ppi_graph = extract_ppi(all_trans_triples)
    
    print(f"\nPPI graph (transductive): {len(ppi_graph)} proteins, {sum(len(v) for v in ppi_graph.values())//2} edges")
    
    # K-hop analysis
    # How many inductive test proteins are reachable from transductive train via PPI?
    trans_train_reach_1 = k_hop_neighbors(trans_train_proteins, ppi_graph, 1)
    trans_train_reach_2 = k_hop_neighbors(trans_train_proteins, ppi_graph, 2)
    trans_train_reach_3 = k_hop_neighbors(trans_train_proteins, ppi_graph, 3)
    
    ind_test_in_1hop = ind_test_proteins & trans_train_reach_1
    ind_test_in_2hop = ind_test_proteins & trans_train_reach_2
    ind_test_in_3hop = ind_test_proteins & trans_train_reach_3
    
    print(f"\n*** Inductive test proteins reachable from transductive train via PPI: ***")
    print(f"  1-hop: {len(ind_test_in_1hop)} / {len(ind_test_proteins)} ({100*len(ind_test_in_1hop)/max(1,len(ind_test_proteins)):.1f}%)")
    print(f"  2-hop: {len(ind_test_in_2hop)} / {len(ind_test_proteins)} ({100*len(ind_test_in_2hop)/max(1,len(ind_test_proteins)):.1f}%)")
    print(f"  3-hop: {len(ind_test_in_3hop)} / {len(ind_test_proteins)} ({100*len(ind_test_in_3hop)/max(1,len(ind_test_proteins)):.1f}%)")
    
    # Now check with inductive train PPI
    ind_train_triples = all_triples.get("inductive_train", [])
    ind_all_triples = ind_train_triples + \
                      all_triples.get("inductive_valid", []) + \
                      all_triples.get("inductive_test", [])
    ind_ppi = extract_ppi(ind_all_triples)
    
    print(f"\nPPI graph (inductive): {len(ind_ppi)} proteins, {sum(len(v) for v in ind_ppi.values())//2} edges")
    
    ind_train_reach_2 = k_hop_neighbors(ind_train_proteins, ind_ppi, 2)
    ind_test_in_ind_2hop = ind_test_proteins & ind_train_reach_2
    print(f"  Inductive test reachable from inductive train (2-hop): {len(ind_test_in_ind_2hop)} / {len(ind_test_proteins)}")
    
    # Dataset statistics comparison
    print("\n" + "="*80)
    print("DATASET STATISTICS COMPARISON")
    print("="*80)
    
    for split_name in ["transductive_train", "transductive_valid", "transductive_test",
                        "inductive_train", "inductive_valid", "inductive_test"]:
        triples = all_triples.get(split_name, [])
        proteins = extract_proteins(triples)
        annotations = extract_has_function(triples)
        ppi = extract_ppi(triples)
        
        n_has_function = sum(len(v) for v in annotations.values())
        avg_labels = n_has_function / max(1, len(annotations))
        
        print(f"\n--- {split_name} ---")
        print(f"  Total triples: {len(triples)}")
        print(f"  Proteins: {len(proteins)}")
        print(f"  has_function triples: {n_has_function}")
        print(f"  Proteins with annotations: {len(annotations)}")
        print(f"  Avg labels per protein: {avg_labels:.1f}")
        print(f"  PPI edges (undirected): {sum(len(v) for v in ppi)//2}")
        print(f"  PPI proteins: {len(ppi)}")
    
    # GO term distribution comparison
    print("\n" + "="*80)
    print("GO TERM OVERLAP ANALYSIS")
    print("="*80)
    
    trans_train_ann = extract_has_function(all_triples.get("transductive_train", []))
    ind_train_ann = extract_has_function(all_triples.get("inductive_train", []))
    ind_test_ann = extract_has_function(all_triples.get("inductive_test", []))
    
    trans_train_gos = set()
    for gos in trans_train_ann.values():
        trans_train_gos.update(gos)
    ind_train_gos = set()
    for gos in ind_train_ann.values():
        ind_train_gos.update(gos)
    ind_test_gos = set()
    for gos in ind_test_ann.values():
        ind_test_gos.update(gos)
    
    print(f"  Transductive train GO terms: {len(trans_train_gos)}")
    print(f"  Inductive train GO terms: {len(ind_train_gos)}")
    print(f"  Inductive test GO terms: {len(ind_test_gos)}")
    print(f"  Trans_train ∩ Ind_test GO: {len(trans_train_gos & ind_test_gos)} ({100*len(trans_train_gos & ind_test_gos)/max(1,len(ind_test_gos)):.1f}% of test)")
    print(f"  Ind_train ∩ Ind_test GO: {len(ind_train_gos & ind_test_gos)} ({100*len(ind_train_gos & ind_test_gos)/max(1,len(ind_test_gos)):.1f}% of test)")
    
    # Check: how many test proteins have NO training annotations in inductive split?
    ind_test_proteins_with_ann = set(ind_test_ann.keys())
    orphan_test = ind_test_proteins - ind_train_proteins - set().union(*[set(ind_ppi.get(p, set())) for p in ind_test_proteins]) if ind_test_proteins else set()
    
    # Key question: why does inductive training hurt?
    print("\n" + "="*80)
    print("WHY INDUCTIVE TRAINING MAY HURT: HYPOTHESIS CHECK")
    print("="*80)
    
    # Hypothesis 1: Inductive train has fewer proteins
    print(f"\nH1: Inductive train has fewer proteins")
    print(f"  Transductive train: {len(trans_train_proteins)} proteins")
    print(f"  Inductive train: {len(ind_train_proteins)} proteins")
    print(f"  Ratio: {len(ind_train_proteins)/max(1,len(trans_train_proteins)):.2f}")
    
    # Hypothesis 2: Inductive train has fewer annotations per protein
    trans_ann_count = sum(len(v) for v in trans_train_ann.values())
    ind_ann_count = sum(len(v) for v in ind_train_ann.values())
    print(f"\nH2: Inductive train has fewer annotations per protein")
    print(f"  Transductive train: {trans_ann_count} annotations / {len(trans_train_ann)} proteins = {trans_ann_count/max(1,len(trans_train_ann)):.1f}")
    print(f"  Inductive train: {ind_ann_count} annotations / {len(ind_train_ann)} proteins = {ind_ann_count/max(1,len(ind_train_ann)):.1f}")
    
    # Hypothesis 3: Inductive train has sparser PPI
    print(f"\nH3: Inductive train has sparser PPI graph")
    trans_ppi = extract_ppi(all_triples.get("transductive_train", []))
    ind_train_ppi = extract_ppi(all_triples.get("inductive_train", []))
    print(f"  Transductive train PPI: {len(trans_ppi)} proteins, {sum(len(v) for v in trans_ppi.values())//2} edges")
    print(f"  Inductive train PPI: {len(ind_train_ppi)} proteins, {sum(len(v) for v in ind_train_ppi.values())//2} edges")
    trans_density = sum(len(v) for v in trans_ppi.values()) / max(1, len(trans_ppi))
    ind_density = sum(len(v) for v in ind_train_ppi.values()) / max(1, len(ind_train_ppi))
    print(f"  Avg degree: transductive={trans_density:.1f}, inductive={ind_density:.1f}")

if __name__ == "__main__":
    main()
