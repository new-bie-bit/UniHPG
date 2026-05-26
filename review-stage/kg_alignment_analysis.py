"""
KG Alignment Analysis: Compare entity embedding similarities before/after KG training
with text embedding similarities to demonstrate alignment effect.
"""
import json, os, pickle
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

SEED = 42
OUT_DIR = "review-stage"
N_SAMPLE = 2000  # proteins for pairwise analysis
N_UMAP = 3000    # proteins for UMAP

# Load entity info
with open("data/ProteinGO_Real/entities.dict") as f:
    entity_lines = f.readlines()
entity_names = [line.strip().split("\t")[1] for line in entity_lines]
protein_mask = np.array([n.startswith("Protein::") for n in entity_names])
protein_indices = np.where(protein_mask)[0]
name_to_idx = {ename: eid for eid, ename in enumerate(entity_names)}

print(f"Total entities: {len(entity_names)}, Proteins: {protein_mask.sum()}")

# Load struct mask
struct_mask = np.load("data/ProteinGO_Real/entity_struct_mask.npy").astype(bool)

# Load embeddings
print("Loading embeddings...")
text_emb = np.load("data/ProteinGO_Real/entity_text_embeddings_swissprot_exp.npy")
struct_emb = np.nan_to_num(np.load("data/ProteinGO_Real/entity_struct_embeddings.npy"))
trained_emb = np.load("outputs/train_runs/ablation_transductive_full/entity_embedding.npy")

def normalize(x):
    x = np.nan_to_num(x, nan=0.0)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return x / norms

text_norm = normalize(text_emb)
struct_norm = normalize(struct_emb)
trained_norm = normalize(trained_emb)

# Load training annotations
with open("data/origin/dataset_state_ind_dict.pkl", "rb") as f:
    ind_data = pickle.load(f)
bp_cat = ind_data["train"]["biological_process"]
bp_anno_map = {p: set(a) for p, a in zip(bp_cat["proteins"], bp_cat["prop_annotations"])}

# Sample well-annotated proteins with struct embeddings
well_annotated = [name_to_idx[f"Protein::{p}"] for p in bp_cat["proteins"]
                  if len(bp_anno_map.get(p, set())) >= 3
                  and f"Protein::{p}" in name_to_idx
                  and struct_mask[name_to_idx[f"Protein::{p}"]]]
rng = np.random.default_rng(SEED)
rng.shuffle(well_annotated)

# === Analysis 1: Pairwise similarity correlation ===
print("\n=== Pairwise Similarity Correlation ===")
sample_idx = np.array(well_annotated[:N_SAMPLE])
text_s = text_norm[sample_idx]
struct_s = struct_norm[sample_idx]
trained_s = trained_norm[sample_idx]

# Compute full similarity matrices (too big for 2000x2000)
# Instead, sample random pairs
n_pairs = 50000
pair_i = rng.integers(0, len(sample_idx), size=n_pairs)
pair_j = rng.integers(0, len(sample_idx), size=n_pairs)
# Remove self-pairs
mask = pair_i != pair_j
pair_i, pair_j = pair_i[mask], pair_j[mask]

text_sim = np.sum(text_s[pair_i] * text_s[pair_j], axis=1)
struct_sim = np.sum(struct_s[pair_i] * struct_s[pair_j], axis=1)
trained_sim = np.sum(trained_s[pair_i] * trained_s[pair_j], axis=1)

# Correlations
corr_text_struct = np.corrcoef(text_sim, struct_sim)[0, 1]
corr_text_trained = np.corrcoef(text_sim, trained_sim)[0, 1]
corr_struct_trained = np.corrcoef(struct_sim, trained_sim)[0, 1]

print(f"Text sim vs Struct sim:   corr={corr_text_struct:.4f}")
print(f"Text sim vs Trained sim:  corr={corr_text_trained:.4f}")
print(f"Struct sim vs Trained sim: corr={corr_struct_trained:.4f}")
print(f"Delta (trained - struct):  +{corr_text_trained - corr_text_struct:.4f}")

# === Analysis 2: Annotation Jaccard vs embedding similarity ===
print("\n=== Annotation Jaccard vs Embedding Alignment ===")

# Get protein pairs from training set and compute Jaccard
name_pairs_jaccard = []
name_pairs_text_sim = []
name_pairs_struct_sim_before = []
name_pairs_struct_sim_after = []

train_prots = [p for p in bp_cat["proteins"]
               if f"Protein::{p}" in name_to_idx
               and len(bp_anno_map.get(p, set())) >= 3]

for _ in range(n_pairs):
    p1, p2 = rng.choice(train_prots, size=2, replace=False)
    a1, a2 = bp_anno_map[p1], bp_anno_map[p2]
    jacc = len(a1 & a2) / len(a1 | a2)
    i1, i2 = name_to_idx[f"Protein::{p1}"], name_to_idx[f"Protein::{p2}"]
    ts = np.dot(text_norm[i1], text_norm[i2])
    ss = np.dot(struct_norm[i1], struct_norm[i2])
    trs = np.dot(trained_norm[i1], trained_norm[i2])
    name_pairs_jaccard.append(jacc)
    name_pairs_text_sim.append(ts)
    name_pairs_struct_sim_before.append(ss)
    name_pairs_struct_sim_after.append(trs)

jacc = np.array(name_pairs_jaccard)
ts = np.array(name_pairs_text_sim)
ss_before = np.array(name_pairs_struct_sim_before)
ss_after = np.array(name_pairs_struct_sim_after)

corr_jacc_text = np.corrcoef(jacc, ts)[0, 1]
corr_jacc_struct_before = np.corrcoef(jacc, ss_before)[0, 1]
corr_jacc_struct_after = np.corrcoef(jacc, ss_after)[0, 1]

print(f"Jaccard vs Text sim:     corr={corr_jacc_text:.4f}")
print(f"Jaccard vs Struct sim:   corr={corr_jacc_struct_before:.4f}")
print(f"Jaccard vs Trained sim:  corr={corr_jacc_struct_after:.4f}")
print(f"Delta corr (trained - struct): +{corr_jacc_struct_after - corr_jacc_struct_before:.4f}")

# Bin analysis
print("\n  Binned analysis:")
for lo, hi in [(0.0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 1.0)]:
    mask_bin = (jacc >= lo) & (jacc < hi)
    if mask_bin.sum() < 10: continue
    print(f"  Jaccard [{lo:.2f},{hi:.2f}) n={mask_bin.sum():4d}: "
          f"text_sim={ts[mask_bin].mean():.4f}, "
          f"struct_sim={ss_before[mask_bin].mean():.4f}, "
          f"trained_sim={ss_after[mask_bin].mean():.4f}")

# === Analysis 3: UMAP Visualization ===
print("\n=== UMAP Visualization ===")
try:
    import umap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Use well-annotated proteins
    umap_idx = np.array(well_annotated[:N_UMAP])

    # Color by top GO terms
    go_counter = Counter()
    for eid in umap_idx:
        pname = entity_names[eid].replace("Protein::", "")
        for gi in list(bp_anno_map.get(pname, set()))[:2]:
            go_counter[gi] += 1
    top_go = [g for g, _ in go_counter.most_common(8)]

    colors = np.full(len(umap_idx), -1, dtype=int)
    for i, eid in enumerate(umap_idx):
        pname = entity_names[eid].replace("Protein::", "")
        annos = bp_anno_map.get(pname, set())
        for gi in top_go:
            if gi in annos:
                colors[i] = top_go.index(gi)
                break
    colored = colors >= 0

    # Fit UMAP on text embeddings, project others
    reducer = umap.UMAP(n_components=2, random_state=SEED, n_neighbors=30, min_dist=0.3)
    text_proj = reducer.fit_transform(text_norm[umap_idx])
    struct_proj = reducer.transform(struct_norm[umap_idx])
    trained_proj = reducer.transform(trained_norm[umap_idx])

    cmap = plt.cm.Set2
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, proj, title in zip(axes,
                                [struct_proj, text_proj, trained_proj],
                                ["Struct (init)", "Text (frozen)", "KG-trained"]):
        ax.scatter(proj[colored, 0], proj[colored, 1],
                  c=colors[colored], cmap=cmap, s=3, alpha=0.6)
        ax.set_title(title, fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle("Protein Embedding Space: KG Training Aligns with Text Semantics", fontsize=14)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "kg_alignment_umap.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {fig_path}")

    # Side-by-side: Text vs Trained
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    for ax, proj, title in zip(axes2,
                                [text_proj, trained_proj],
                                ["Text (frozen)", "KG-trained"]):
        ax.scatter(proj[colored, 0], proj[colored, 1],
                  c=colors[colored], cmap=cmap, s=3, alpha=0.6)
        ax.set_title(title, fontsize=14)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle("KG Training Aligns Entity Embeddings with Text Semantics", fontsize=14)
    plt.tight_layout()
    fig_path2 = os.path.join(OUT_DIR, "kg_alignment_umap_text_vs_trained.png")
    plt.savefig(fig_path2, dpi=150, bbox_inches="tight")
    print(f"Saved: {fig_path2}")

    # Similarity distribution plot
    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 4))
    axes3[0].hist(ss_before[jacc > 0.3], bins=50, alpha=0.6, label="Struct (init)", density=True)
    axes3[0].hist(ss_after[jacc > 0.3], bins=50, alpha=0.6, label="KG-trained", density=True)
    axes3[0].set_title("Similar proteins (Jaccard > 0.3)")
    axes3[0].set_xlabel("Embedding cosine similarity")
    axes3[0].legend()

    axes3[1].hist(ss_before[jacc < 0.05], bins=50, alpha=0.6, label="Struct (init)", density=True)
    axes3[1].hist(ss_after[jacc < 0.05], bins=50, alpha=0.6, label="KG-trained", density=True)
    axes3[1].set_title("Dissimilar proteins (Jaccard < 0.05)")
    axes3[1].set_xlabel("Embedding cosine similarity")
    axes3[1].legend()
    plt.tight_layout()
    fig_path3 = os.path.join(OUT_DIR, "kg_alignment_similarity_dist.png")
    plt.savefig(fig_path3, dpi=150, bbox_inches="tight")
    print(f"Saved: {fig_path3}")

except ImportError as e:
    print(f"Skipping UMAP: {e}")

# Save results
results = {
    "pairwise_correlation": {
        "text_sim_vs_struct_sim": round(float(corr_text_struct), 4),
        "text_sim_vs_trained_sim": round(float(corr_text_trained), 4),
        "delta": round(float(corr_text_trained - corr_text_struct), 4),
    },
    "jaccard_vs_similarity": {
        "corr_jaccard_vs_text_sim": round(float(corr_jacc_text), 4),
        "corr_jaccard_vs_struct_sim": round(float(corr_jacc_struct_before), 4),
        "corr_jaccard_vs_trained_sim": round(float(corr_jacc_struct_after), 4),
        "delta_corr": round(float(corr_jacc_struct_after - corr_jacc_struct_before), 4),
    },
    "sample_size": int(N_SAMPLE),
    "n_pairs": int(len(jacc)),
}

with open(os.path.join(OUT_DIR, "kg_alignment_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {OUT_DIR}/kg_alignment_results.json")
