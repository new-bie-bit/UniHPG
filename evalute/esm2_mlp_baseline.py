"""
ESM2 + MLP baseline for Protein-GO prediction.
Simple sequence-only baseline: ESM2 embeddings -> 2-layer MLP -> GO predictions.
"""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_curve, auc
from collections import defaultdict

DATA_DIR = "data/ProteinGO_Real"

# Load entity/relation dicts
entity2id = {}
with open(os.path.join(DATA_DIR, "entities.dict")) as f:
    for line in f:
        eid, entity = line.strip().split("\t")
        entity2id[entity] = int(eid)

id2entity = {v: k for k, v in entity2id.items()}

# Load GO info
with open(os.path.join(DATA_DIR, "go_namespace_map.json")) as f:
    go_namespace_map = json.load(f)

# Map GO IDs to entity IDs and namespace columns
go_entity_ids = {}
for go_id, ns in go_namespace_map.items():
    ent_name = f"GO::{go_id}"
    if ent_name in entity2id:
        go_entity_ids[go_id] = entity2id[ent_name]

ns_go_ids = defaultdict(list)
for go_id, ns in go_namespace_map.items():
    if go_id in go_entity_ids:
        ns_go_ids[ns].append(go_entity_ids[go_id])

# Load inductive splits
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

train_triples = load_triples(os.path.join(DATA_DIR, "inductive_train.tsv"))
test_triples = load_triples(os.path.join(DATA_DIR, "inductive_test.tsv"))

# Filter Protein->GO triples (relation = "UniProt::has_function::Protein:GO")
REL_NAME = "UniProt::has_function::Protein:GO"
def filter_protein_go(triples):
    return [(h, t) for h, r, t in triples if r == REL_NAME]

train_pg = filter_protein_go(train_triples)
test_pg = filter_protein_go(test_triples)

print(f"Train Protein-GO pairs: {len(train_pg)}")
print(f"Test Protein-GO pairs: {len(test_pg)}")

# Load ESM2 embeddings
# Note: inductive test proteins exist in the train ESM file (shared protein set, different annotations)
all_esm = torch.load(os.path.join(DATA_DIR, "esm_embeddings_train.pt"), map_location="cpu", weights_only=False)

# Map entity names to ESM keys
# entity names are like "Protein::PROTNAME", ESM keys are just "PROTNAME"
def entity_to_esm_key(entity_name):
    if entity_name.startswith("Protein::"):
        return entity_name[len("Protein::"):]
    return entity_name

# Build protein -> GO labels from training
train_protein_gos = defaultdict(set)
for h, t in train_pg:
    train_protein_gos[h].add(t)

test_protein_gos = defaultdict(set)
for h, t in test_pg:
    test_protein_gos[h].add(t)

# Get all GO terms in each namespace
all_go_ids = sorted(set(t for _, t in train_pg))
go_to_col = {gid: i for i, gid in enumerate(all_go_ids)}
n_go = len(all_go_ids)

print(f"Total GO terms with training labels: {n_go}")

# Build feature matrix for training
train_proteins = sorted(train_protein_gos.keys())
train_features = []
train_labels = np.zeros((len(train_proteins), n_go), dtype=np.float32)
missing_esm = 0
for i, pid in enumerate(train_proteins):
    entity_name = id2entity.get(pid, "")
    esm_key = entity_to_esm_key(entity_name)
    if esm_key in all_esm:
        train_features.append(all_esm[esm_key].numpy())
    else:
        train_features.append(np.zeros(1152, dtype=np.float32))
        missing_esm += 1
    for go_id in train_protein_gos[pid]:
        if go_id in go_to_col:
            train_labels[i, go_to_col[go_id]] = 1.0

train_features = np.stack(train_features)
print(f"Train proteins: {len(train_proteins)}, missing ESM: {missing_esm}")
print(f"Train features shape: {train_features.shape}, labels shape: {train_labels.shape}")

# Build feature matrix for testing
test_proteins = sorted(test_protein_gos.keys())
test_features = []
test_labels = np.zeros((len(test_proteins), n_go), dtype=np.float32)
missing_esm_test = 0
for i, pid in enumerate(test_proteins):
    entity_name = id2entity.get(pid, "")
    esm_key = entity_to_esm_key(entity_name)
    if esm_key in all_esm:
        test_features.append(all_esm[esm_key].numpy())
    else:
        test_features.append(np.zeros(1152, dtype=np.float32))
        missing_esm_test += 1
    for go_id in test_protein_gos[pid]:
        if go_id in go_to_col:
            test_labels[i, go_to_col[go_id]] = 1.0

test_features = np.stack(test_features)
print(f"Test proteins: {len(test_proteins)}, missing ESM: {missing_esm_test}")
print(f"Test features shape: {test_features.shape}, labels shape: {test_labels.shape}")

# Define MLP model
class MLPBaseline(nn.Module):
    def __init__(self, input_dim=1152, hidden_dim=512, output_dim=n_go):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)

# Train
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLPBaseline(output_dim=n_go).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
pos_weight = torch.tensor([100.0], device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

X_train = torch.tensor(train_features, dtype=torch.float32)
Y_train = torch.tensor(train_labels, dtype=torch.float32)
X_test = torch.tensor(test_features, dtype=torch.float32)

dataset = torch.utils.data.TensorDataset(X_train, Y_train)
loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)

print("\nTraining ESM2+MLP baseline...")
for epoch in range(30):
    model.train()
    total_loss = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        loss = criterion(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
    if (epoch + 1) % 10 == 0:
        print(f"  Epoch {epoch+1}: loss={total_loss/len(dataset):.4f}")

# Evaluate
model.eval()
with torch.no_grad():
    preds = torch.sigmoid(model(X_test.to(device))).cpu().numpy()

# Compute Fmax per namespace
def compute_fmax_auprc(preds, labels):
    if labels.sum() <= 0:
        return 0.0, 0.0
    precision, recall, _ = precision_recall_curve(labels.ravel(), preds.ravel())
    f_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    fmax = float(np.max(f_scores))
    auprc = float(auc(recall, precision))
    return fmax, auprc

print("\n=== ESM2+MLP Baseline Results (inductive test) ===")
for ns_name, go_ids in sorted(ns_go_ids.items()):
    cols = [go_to_col[gid] for gid in go_ids if gid in go_to_col]
    if not cols:
        continue
    ns_preds = preds[:, cols]
    ns_labels = test_labels[:, cols]
    fmax, auprc = compute_fmax_auprc(ns_preds, ns_labels)
    short = ns_name.replace("biological_process", "BP").replace("molecular_function", "MF").replace("cellular_component", "CC")
    print(f"  {short}: Fmax={fmax:.4f}, AUPRC={auprc:.4f} ({len(cols)} GO terms)")

# Also compute micro-average
fmax_micro, auprc_micro = compute_fmax_auprc(preds, test_labels)
print(f"  Micro: Fmax={fmax_micro:.4f}, AUPRC={auprc_micro:.4f}")
