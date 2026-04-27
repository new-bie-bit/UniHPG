import argparse
import glob
import os
from pathlib import Path

import numpy as np


def git_root():
    cur = Path(__file__).resolve().parent
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Not inside a git repository")


PROJECT_ROOT = git_root()
DEFAULT_DATA_PATH = PROJECT_ROOT / "data"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, default=str(DEFAULT_DATA_PATH))
    p.add_argument("--dataset", type=str, default="ProteinGO_Real")
    p.add_argument("--parts_dir", type=str, required=True)
    p.add_argument("--target_dim", type=int, default=1024)
    p.add_argument("--output_embeddings_path", type=str, default="")
    p.add_argument("--output_mask_path", type=str, default="")
    return p.parse_args()


def count_entities(entities_dict_path: str):
    max_id = -1
    with open(entities_dict_path, "r") as f:
        for line in f:
            eid, _ = line.rstrip("\n").split("\t")
            max_id = max(max_id, int(eid))
    return max_id + 1


def main():
    args = parse_args()
    dataset_dir = Path(args.data_path) / args.dataset
    entities_dict_path = dataset_dir / "entities.dict"
    nentity = count_entities(entities_dict_path)

    output_embeddings_path = args.output_embeddings_path or str(dataset_dir / "entity_struct_embeddings.npy")
    output_mask_path = args.output_mask_path or str(dataset_dir / "entity_struct_mask.npy")

    ids_files = sorted(glob.glob(os.path.join(args.parts_dir, "entity_ids.rank*.npy")))
    if not ids_files:
        raise FileNotFoundError(f"No part files found in {args.parts_dir}")

    emb = np.full((nentity, args.target_dim), np.nan, dtype=np.float32)
    mask = np.zeros((nentity,), dtype=np.bool_)

    for ids_path in ids_files:
        rank = os.path.basename(ids_path).split("rank", 1)[1].split(".", 1)[0]
        emb_path = os.path.join(args.parts_dir, f"entity_emb.rank{rank}.npy")
        if not os.path.exists(emb_path):
            raise FileNotFoundError(emb_path)

        ids = np.load(ids_path)
        part = np.load(emb_path)

        if part.shape[0] != ids.shape[0]:
            raise ValueError(f"Mismatch rows: {ids_path} vs {emb_path}")

        if part.shape[1] > args.target_dim:
            part = part[:, : args.target_dim]
        elif part.shape[1] < args.target_dim:
            pad = np.zeros((part.shape[0], args.target_dim - part.shape[1]), dtype=part.dtype)
            part = np.concatenate([part, pad], axis=1)

        emb[ids] = part
        mask[ids] = True

    np.save(output_embeddings_path, emb)
    np.save(output_mask_path, mask)
    print(f"Saved: {output_embeddings_path}")
    print(f"Saved: {output_mask_path}")


if __name__ == "__main__":
    main()
