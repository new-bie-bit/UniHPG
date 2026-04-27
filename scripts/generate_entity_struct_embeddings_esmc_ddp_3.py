import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm


def git_root():
    cur = Path(__file__).resolve().parent
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Not inside a git repository")


PROJECT_ROOT = git_root()
DEFAULT_DATA_PATH = PROJECT_ROOT / "data"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "Premodel" / "EvolutionaryScale" / "esmc-600m-2024-12"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_path", type=str, default=str(DEFAULT_DATA_PATH))
    p.add_argument("--dataset", type=str, default="ProteinGO_Real")
    p.add_argument(
        "--fasta_paths",
        type=str,
        default="",
        help="Comma-separated FASTA paths. If empty, use data/origin/train_data.fasta and test_data.fasta.",
    )
    p.add_argument(
        "--model_dir",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
        help="Local folder containing data/weights/*.pth",
    )
    p.add_argument("--variant", type=str, default="600m", choices=["600m", "300m"])
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"])
    p.add_argument("--use_flash_attn", action="store_true", default=True)
    p.add_argument("--no_flash_attn", action="store_true", default=False)
    p.add_argument("--parts_dir", type=str, default="")
    p.add_argument("--save_every", type=int, default=2000)
    return p.parse_args()


def iter_fasta(path: str):
    header = None
    seq = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(seq)
                header = line[1:].split()[0]
                seq = []
            else:
                seq.append(line)
    if header is not None:
        yield header, "".join(seq)


def load_sequences(fasta_paths):
    seqs = {}
    for fp in fasta_paths:
        for pid, s in iter_fasta(fp):
            if pid not in seqs:
                seqs[pid] = s
    return seqs


def load_entity2id(entities_dict_path: str):
    entity2id = {}
    with open(entities_dict_path, "r") as f:
        for line in f:
            eid, ent = line.rstrip("\n").split("\t")
            entity2id[ent] = int(eid)
    return entity2id


def resolve_entity_id(protein_id: str, entity2id: dict):
    if protein_id in entity2id:
        return entity2id[protein_id]
    key = f"Protein::{protein_id}"
    if key in entity2id:
        return entity2id[key]
    return None


def resolve_fasta_paths(args):
    if args.fasta_paths.strip():
        return [p for p in (x.strip() for x in args.fasta_paths.split(",")) if p]
    root = Path(args.data_path).resolve()
    return [str(root / "origin" / "train_data.fasta"), str(root / "origin" / "test_data.fasta")]


def get_rank_info():
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if local_rank == -1:
        return False, 0, 1, None
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend)
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return True, rank, world_size, device


def to_dtype(dtype_str: str):
    if dtype_str == "float16":
        return torch.float16
    if dtype_str == "bfloat16":
        return torch.bfloat16
    return torch.float32


def resolve_weights_path(model_dir: str, variant: str) -> str:
    model_dir = str(Path(model_dir).resolve())
    expected = {
        "600m": "esmc_600m_2024_12_v0.pth",
        "300m": "esmc_300m_2024_12_v0.pth",
    }[variant]

    direct = os.path.join(model_dir, "data", "weights", expected)
    if os.path.exists(direct):
        return direct

    candidates = list(Path(model_dir).glob(f"**/{expected}"))
    if candidates:
        return str(candidates[0])

    raise FileNotFoundError(
        f"Could not find weights file {expected} under {model_dir}. Expected at {direct}."
    )


def build_model(variant: str, use_flash_attn: bool, device: torch.device):
    from esm.models.esmc import ESMC
    from esm.pretrained import get_esmc_model_tokenizers

    if variant == "600m":
        cfg = dict(d_model=1152, n_heads=18, n_layers=36)
    else:
        cfg = dict(d_model=960, n_heads=15, n_layers=30)

    with torch.device(device):
        model = ESMC(
            **cfg,
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=use_flash_attn,
        ).eval()
    return model


def main():
    args = parse_args()
    use_flash_attn = bool(args.use_flash_attn) and (not args.no_flash_attn)
    is_ddp, rank, world_size, device = get_rank_info()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fasta_paths = resolve_fasta_paths(args)
    for fp in fasta_paths:
        if not os.path.exists(fp):
            raise FileNotFoundError(fp)

    dataset_dir = os.path.join(args.data_path, args.dataset)
    entities_dict_path = os.path.join(dataset_dir, "entities.dict")
    if not os.path.exists(entities_dict_path):
        raise FileNotFoundError(entities_dict_path)

    if args.parts_dir.strip():
        parts_dir = Path(args.parts_dir).resolve()
    else:
        parts_dir = Path(dataset_dir) / f"esmc_parts_{args.variant}"
    parts_dir.mkdir(parents=True, exist_ok=True)

    weights_path = resolve_weights_path(args.model_dir, args.variant)

    seqs = load_sequences(fasta_paths)
    entity2id = load_entity2id(entities_dict_path)
    items = []
    for pid, seq in seqs.items():
        eid = resolve_entity_id(pid, entity2id)
        if eid is None:
            continue
        items.append((eid, seq))
    items.sort(key=lambda x: x[0])
    if is_ddp:
        items = items[rank::world_size]

    model = build_model(args.variant, use_flash_attn=use_flash_attn, device=device)
    try:
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)

    model_dtype = to_dtype(args.dtype)
    if device.type == "cuda" and model_dtype in (torch.float16, torch.bfloat16):
        model = model.to(model_dtype)

    tokenizer = model.tokenizer
    hidden_size = 1152 if args.variant == "600m" else 960
    n = len(items)

    ids_path = str(parts_dir / f"entity_ids.rank{rank}.npy")
    emb_path = str(parts_dir / f"entity_emb.rank{rank}.npy")
    meta_path = str(parts_dir / f"meta.rank{rank}.json")

    ids_mm = np.lib.format.open_memmap(ids_path, mode="w+", dtype=np.int64, shape=(n,))
    emb_mm = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float32, shape=(n, hidden_size))

    if rank == 0:
        meta_common = {
            "variant": args.variant,
            "weights_path": weights_path,
            "hidden_size": hidden_size,
            "max_length": args.max_length,
            "use_flash_attn": use_flash_attn,
        }
        with open(str(parts_dir / "meta.common.json"), "w") as f:
            json.dump(meta_common, f)

    ids_mm[:] = np.array([eid for eid, _ in items], dtype=np.int64)
    ids_mm.flush()

    use_autocast = device.type == "cuda" and model_dtype in (torch.float16, torch.bfloat16)
    pbar = tqdm(total=n, disable=(rank != 0))
    write_i = 0

    with torch.no_grad():
        for start in range(0, n, args.batch_size):
            batch = items[start : start + args.batch_size]
            seq_batch = [s for _, s in batch]
            enc = tokenizer(
                seq_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            if use_autocast:
                with torch.autocast(device_type="cuda", dtype=model_dtype):
                    out = model(sequence_tokens=input_ids)
            else:
                out = model(sequence_tokens=input_ids)

            if out.embeddings is None:
                raise RuntimeError("ESMCOutput.embeddings is None; cannot build sequence embeddings.")

            reps = out.embeddings
            attn = attention_mask.unsqueeze(-1).to(reps.dtype)
            reps = reps * attn
            denom = attn.sum(dim=1).clamp(min=1.0)
            mean = (reps.sum(dim=1) / denom).float().cpu().numpy()

            bs = mean.shape[0]
            emb_mm[write_i : write_i + bs] = mean
            write_i += bs
            if rank == 0:
                pbar.update(bs)
            if write_i % args.save_every == 0:
                emb_mm.flush()

    emb_mm.flush()
    with open(meta_path, "w") as f:
        json.dump({"rank": rank, "world_size": world_size, "num_items": n}, f)

    if rank == 0:
        pbar.close()
        print(f"Saved parts to {str(parts_dir)}")

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
