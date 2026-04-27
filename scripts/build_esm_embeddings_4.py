#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
build_esm_embeddings.py

从蛋白质序列提取 ESM2 embedding（支持多卡 DDP 分片 + 自动合并）
================================

输入：
- protein_ids: 蛋白质 ID 列表（从 dataset_state_ind_dict.pkl 获取）
- fasta_train / fasta_test / fasta_ind_test: 按 split 对应的 FASTA 文件
- fasta_file: (deprecated) 单一 FASTA，兼容旧用法

输出：
- {out_name_prefix}_{split}.pt: {protein_id: esm_embedding} 字典（Tensor, shape=(hidden_dim,)）
- DDP 模式下还会产生中间 shard：
  {out_name_prefix}_{split}.rank{r}-of-{world}.pt

使用：
- ESM2-650M（facebook/esm2_t33_650M_UR50D）或你的本地模型目录
- HuggingFace transformers 加载（支持本地路径）
- Mean pooling over sequence length

多卡用法（推荐）：
torchrun --nproc_per_node=2 tools/build_esm_embeddings.py ... --ddp

注意：
- 需要 GPU（建议）
- 默认 missing protein 会报错（--warn_on_missing 可改为 warning）
"""

import os
import argparse
import pickle
from typing import Dict, List, Optional, Tuple
import datetime
from pathlib import Path
import torch
import torch.distributed as dist
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


CATEGORIES = ['biological_process', 'molecular_function', 'cellular_component']

def git_root():
    cur = Path(__file__).resolve().parent
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Not inside a git repository")


PROJECT_ROOT = git_root()
DATA_DIR = PROJECT_ROOT / "data" / "origin"
DEFAULT_DATASET_PKL = DATA_DIR / "dataset_state_ind_dict.pkl"
DEFAULT_FASTA_TRAIN = DATA_DIR / "train_data.fasta"
DEFAULT_FASTA_TEST = DATA_DIR / "test_data.fasta"
DEFAULT_FASTA_IND_TEST = DATA_DIR / "ind_test_data.fasta"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "ProteinGO_Real"
DEFAULT_ESMC_MODEL_DIR = PROJECT_ROOT / "Premodel" / "EvolutionaryScale" / "esmc-600m-2024-12"


# -----------------------
# DDP helpers
# -----------------------
def ddp_is_enabled(args) -> bool:
    return args.ddp and ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)


def ddp_init():
    # 我们只用 barrier/协调，不需要 NCCL
    # 用 gloo 能避免 ncclUniqueId 相关 timeout
    if dist.is_available() and not dist.is_initialized():
        dist.init_process_group(
            backend="gloo",
            init_method="env://",
            timeout=datetime.timedelta(hours=12),
        )



def ddp_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def ddp_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def ddp_barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def shard_list(items: List[str], rank: int, world_size: int) -> List[str]:
    # round-robin 分片：负载更均匀
    return items[rank::world_size]


# -----------------------
# Data I/O
# -----------------------
def load_protein_ids_from_pkl(pkl_path: str, split: str = 'train') -> List[str]:
    """从 dataset_state_ind_dict.pkl 加载蛋白质 ID 列表（去重）"""
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    if split not in data:
        raise ValueError(f"Split '{split}' not found. Available: {list(data.keys())}")

    split_data = data[split]
    all_proteins = set()

    for category in CATEGORIES:
        if category in split_data:
            proteins = split_data[category].get('proteins', [])
            all_proteins.update(proteins)

    return sorted(list(all_proteins))


def load_fasta_sequences(fasta_path: str) -> Dict[str, str]:
    """
    加载 FASTA 文件中的蛋白质序列
    Returns: {protein_id: sequence}
    """
    sequences: Dict[str, str] = {}
    current_id = None
    current_seq: List[str] = []

    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith('>'):
                if current_id is not None:
                    sequences[current_id] = ''.join(current_seq)

                header = line[1:].split()[0]
                # 处理可能的前缀，如 "Protein::"
                if '::' in header:
                    current_id = header.split('::')[-1]
                else:
                    current_id = header
                current_seq = []
            else:
                current_seq.append(line)

        if current_id is not None:
            sequences[current_id] = ''.join(current_seq)

    return sequences


def pick_fasta_for_split(args, split: str) -> str:
    """
    自动根据 split 选择对应 fasta。
    新参数优先，旧参数 fasta_file 作为兜底。
    """
    if split == 'train' and args.fasta_train:
        return args.fasta_train
    if split == 'test' and args.fasta_test:
        return args.fasta_test
    if split == 'ind_test' and args.fasta_ind_test:
        return args.fasta_ind_test

    if args.fasta_file:
        return args.fasta_file

    raise ValueError(
        f"No FASTA provided for split='{split}'. "
        f"Provide --fasta_train/--fasta_test/--fasta_ind_test (recommended) "
        f"or --fasta_file (deprecated)."
    )


def _hf_local_only_flag(model_path: str) -> bool:
    """如果给的是本地目录，则 local_files_only=True；否则 False 允许从 HF 下载。"""
    return os.path.isdir(model_path)


def _resolve_esmc_weights_path(model_dir: str) -> str:
    candidate = os.path.join(model_dir, "data", "weights", "esmc_600m_2024_12_v0.pth")
    if os.path.exists(candidate):
        return candidate
    import glob

    pats = [
        os.path.join(model_dir, "**", "esmc_600m_2024_12_v0.pth"),
        os.path.join(model_dir, "**", "esmc_*_v0.pth"),
        os.path.join(model_dir, "**", "esmc_*.pth"),
    ]
    hits = []
    for p in pats:
        hits.extend(glob.glob(p, recursive=True))
    hits = [h for h in hits if os.path.isfile(h)]
    if not hits:
        raise FileNotFoundError(f"Cannot find ESMC weights under: {model_dir}")
    hits.sort()
    return hits[0]


# -----------------------
# ESM embedding extraction
# -----------------------
def extract_esm_embeddings(
    protein_ids: List[str],
    sequences: Dict[str, str],
    model_path: str = "facebook/esm2_t33_650M_UR50D",
    batch_size: int = 4,
    device: str = "cuda",
    cache_path: Optional[str] = None,
    max_length: int = 1024,
    error_on_missing: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    使用 ESM2 提取 embedding
    Returns: {protein_id: embedding} (CPU tensor)
    """
    if cache_path and os.path.exists(cache_path):
        print(f"[cache] Loading cached embeddings from: {cache_path}")
        obj = torch.load(cache_path, map_location='cpu')
        if not isinstance(obj, dict):
            raise RuntimeError(f"Cache file {cache_path} is not a dict.")
        return obj

    local_only = _hf_local_only_flag(model_path)
    print(f"[model] Loading ESM2 from: {model_path} (local_files_only={local_only})")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
    model = AutoModel.from_pretrained(model_path, local_files_only=local_only)

    model = model.to(device)
    model.eval()

    valid_pairs: List[Tuple[str, str]] = [(pid, sequences[pid]) for pid in protein_ids if pid in sequences]
    missing = sorted(list(set(protein_ids) - set(sequences.keys())))

    if missing:
        msg = f"[data] {len(missing)} proteins not found in FASTA. Example: {missing[:10]}"
        if error_on_missing:
            raise RuntimeError(msg)
        else:
            print("Warning:", msg)

    print(f"[data] Extracting embeddings for {len(valid_pairs)} proteins...")

    embeddings: Dict[str, torch.Tensor] = {}

    # 分批处理
    for i in tqdm(range(0, len(valid_pairs), batch_size), desc="ESM2"):
        batch = valid_pairs[i:i + batch_size]
        batch_pids = [pid for pid, _ in batch]
        batch_seqs = [seq for _, seq in batch]

        inputs = tokenizer(
            batch_seqs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            hidden_states = outputs.last_hidden_state  # (B, L, D)

        attention_mask = inputs.get('attention_mask', None)
        if attention_mask is None:
            pooled = hidden_states.mean(dim=1)
            for j, pid in enumerate(batch_pids):
                embeddings[pid] = pooled[j].detach().cpu()
            continue

        mask = attention_mask.unsqueeze(-1).float()                 # (B, L, 1)
        summed = (hidden_states * mask).sum(dim=1)                  # (B, D)
        denom = mask.sum(dim=1).clamp_min(1.0)                      # (B, 1)
        pooled = summed / denom                                     # (B, D)

        for j, pid in enumerate(batch_pids):
            embeddings[pid] = pooled[j].detach().cpu()

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(embeddings, cache_path)
        print(f"[cache] Saved embeddings to: {cache_path}")

    return embeddings


def extract_esmc_embeddings(
    protein_ids: List[str],
    sequences: Dict[str, str],
    model_dir: str,
    batch_size: int = 4,
    device: str = "cuda",
    cache_path: Optional[str] = None,
    max_length: int = 1024,
    error_on_missing: bool = True,
    dtype: str = "bf16",
) -> Dict[str, torch.Tensor]:
    if cache_path and os.path.exists(cache_path):
        print(f"[cache] Loading cached embeddings from: {cache_path}")
        obj = torch.load(cache_path, map_location="cpu")
        if not isinstance(obj, dict):
            raise RuntimeError(f"Cache file {cache_path} is not a dict.")
        return obj

    from esm.models.esmc import ESMC
    from esm.pretrained import get_esmc_model_tokenizers

    weights_path = _resolve_esmc_weights_path(model_dir)
    print(f"[model] Loading ESMC from: {model_dir}")
    print(f"[model] weights: {weights_path}")

    use_flash_attn = False
    if "cuda" in str(device) and torch.cuda.is_available():
        try:
            import flash_attn  # noqa: F401

            use_flash_attn = True
        except Exception:
            use_flash_attn = False

    model = ESMC(d_model=1152, n_heads=18, n_layers=36, tokenizer=get_esmc_model_tokenizers(), use_flash_attn=use_flash_attn)
    state_dict = torch.load(weights_path, map_location="cpu")
    if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict, strict=True)

    if dtype == "fp16":
        model = model.half()
    elif dtype == "bf16":
        model = model.to(dtype=torch.bfloat16)
    model = model.to(device)
    model.eval()

    valid_pairs: List[Tuple[str, str]] = [(pid, sequences[pid]) for pid in protein_ids if pid in sequences]
    missing = sorted(list(set(protein_ids) - set(sequences.keys())))

    if missing:
        msg = f"[data] {len(missing)} proteins not found in FASTA. Example: {missing[:10]}"
        if error_on_missing:
            raise RuntimeError(msg)
        print("Warning:", msg)

    print(f"[data] Extracting embeddings for {len(valid_pairs)} proteins...")
    embeddings: Dict[str, torch.Tensor] = {}

    tokenizer = model.tokenizer
    for i in tqdm(range(0, len(valid_pairs), batch_size), desc="ESMC"):
        batch = valid_pairs[i : i + batch_size]
        batch_pids = [pid for pid, _ in batch]
        batch_seqs = [seq for _, seq in batch]

        enc = tokenizer(
            batch_seqs,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask", None)

        with torch.inference_mode():
            out = model(sequence_tokens=input_ids)
            reps = out.embeddings

        if attention_mask is None:
            pooled = reps.mean(dim=1)
        else:
            mask = attention_mask.to(device).unsqueeze(-1).float()
            pooled = (reps * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

        pooled = pooled.float().cpu()
        for j, pid in enumerate(batch_pids):
            embeddings[pid] = pooled[j]

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(embeddings, cache_path)
        print(f"[cache] Saved embeddings to: {cache_path}")
    return embeddings


def merge_ddp_shards(final_path: str, out_dir: str, prefix: str, split: str, world: int):
    print(f"[merge] Merging {world} shards for split={split} ...")
    merged: Dict[str, torch.Tensor] = {}

    for r in range(world):
        p = os.path.join(out_dir, f'{prefix}_{split}.rank{r}-of-{world}.pt')
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing shard: {p}")
        part = torch.load(p, map_location="cpu")
        if not isinstance(part, dict):
            raise RuntimeError(f"Shard {p} is not a dict.")

        overlap = set(merged.keys()) & set(part.keys())
        if overlap:
            raise RuntimeError(f"Duplicate protein ids across shards. Example: {list(overlap)[:5]}")

        merged.update(part)

    torch.save(merged, final_path)
    print(f"[merge] Saved merged file: {final_path} (N={len(merged)})")


def main():
    parser = argparse.ArgumentParser(description='Extract ESM2 embeddings for proteins')

    parser.add_argument('--dataset_pkl', type=str, default=str(DEFAULT_DATASET_PKL),
                        help='Path to dataset_state_ind_dict.pkl')

    # 新接口：按 split 提供不同 FASTA
    parser.add_argument('--fasta_train', type=str, default=str(DEFAULT_FASTA_TRAIN), help='FASTA for train split')
    parser.add_argument('--fasta_test', type=str, default=str(DEFAULT_FASTA_TEST), help='FASTA for test split')
    parser.add_argument('--fasta_ind_test', type=str, default=str(DEFAULT_FASTA_IND_TEST), help='FASTA for ind_test split')

    # 旧接口（兼容）
    parser.add_argument('--fasta_file', type=str, default=None, help='(deprecated) single FASTA for all splits')

    parser.add_argument('--output_dir', type=str, default=str(DEFAULT_OUTPUT_DIR), help='Output directory for embeddings')
    parser.add_argument('--splits', type=str, nargs='+', default=['train', 'ind_test'],
                        help='Splits to process, e.g. train ind_test test')

    parser.add_argument(
        '--backend',
        type=str,
        default='esmc',
        choices=['esmc', 'esm2_hf'],
        help='Embedding backend: esmc (EvolutionaryScale ESMC) or esm2_hf (HF transformers ESM2)',
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default=str(DEFAULT_ESMC_MODEL_DIR),
        help='Model path: for esmc, local model_dir; for esm2_hf, local path or HuggingFace model name',
    )
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size for ESM2 inference')
    parser.add_argument('--max_length', type=int, default=1024, help='Maximum sequence length')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--dtype', type=str, default='bf16', choices=['fp32', 'fp16', 'bf16'], help='ESMC dtype')
    parser.add_argument('--max_proteins', type=int, default=0, help='If >0, limit proteins per split (for debug)')
    parser.add_argument('--dry_run', action='store_true', help='Only run a small sample and exit')

    # missing 策略
    parser.add_argument('--error_on_missing', action='store_true', help='Raise error if any protein is missing')
    parser.add_argument('--warn_on_missing', action='store_true', help='Only warn if missing proteins exist')

    # DDP
    parser.add_argument('--ddp', action='store_true', help='Enable torchrun DDP sharding')
    parser.add_argument('--merge_only', action='store_true', help='Only merge ddp shards into final .pt and exit')
    parser.add_argument('--out_name_prefix', type=str, default='esm_embeddings',
                        help='Output prefix (default: esm_embeddings)')

    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)
    print(f"[path] PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"[path] dataset_pkl: {Path(args.dataset_pkl).resolve()}")
    if args.backend == "esmc":
        print(f"[path] esmc_model_dir: {Path(args.model_path).resolve()}")
    print(f"[path] output_dir: {output_dir.resolve()}")

    # missing 策略：默认报错；--warn_on_missing -> warning；--error_on_missing 强制报错
    error_on_missing = True
    if args.warn_on_missing:
        error_on_missing = False
    if args.error_on_missing:
        error_on_missing = True

    # 初始化 DDP（如果启用）
    use_ddp = ddp_is_enabled(args)
    if use_ddp:
        ddp_init()
        rank = ddp_rank()
        world = ddp_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        if args.device.startswith("cuda"):
            args.device = f"cuda:{local_rank}"
    else:
        rank, world, local_rank = 0, 1, 0

    if use_ddp and rank == 0:
        print(f"[ddp] Enabled: world_size={world}")
    if use_ddp:
        print(f"[ddp] rank={rank} local_rank={local_rank} device={args.device}")

    for split in args.splits:
        if rank == 0:
            print(f"\n{'=' * 60}")
            print(f"[split] Processing: {split}")
            print(f"{'=' * 60}")
        else:
            print(f"\n[split] rank {rank} processing: {split}")

        fasta_path = pick_fasta_for_split(args, split)
        print(f"[split] Using FASTA: {fasta_path}")

        sequences = load_fasta_sequences(fasta_path)
        print(f"[split] Loaded {len(sequences)} sequences")

        # 输出路径
        final_path = os.path.join(args.output_dir, f'{args.out_name_prefix}_{split}.pt')
        shard_path = os.path.join(args.output_dir, f'{args.out_name_prefix}_{split}.rank{rank}-of-{world}.pt')

        # merge-only（可选）
        if args.merge_only:
            ddp_barrier()
            if rank == 0:
                merge_ddp_shards(final_path, args.output_dir, args.out_name_prefix, split, world)
            ddp_barrier()
            continue

        # protein ids & sharding
        protein_ids = load_protein_ids_from_pkl(args.dataset_pkl, split)
        print(f"[split] Found {len(protein_ids)} proteins in dataset pkl")
        if int(args.max_proteins) > 0:
            protein_ids = protein_ids[: int(args.max_proteins)]
            print(f"[split] Truncated to max_proteins={len(protein_ids)}")

        if use_ddp:
            my_ids = shard_list(protein_ids, rank, world)
            print(f"[ddp] rank {rank}/{world} -> {len(my_ids)} proteins")
            cache_path = shard_path
        else:
            my_ids = protein_ids
            cache_path = final_path

        if args.dry_run:
            my_ids = my_ids[: min(8, len(my_ids))]
            print(f"[dry_run] Using first {len(my_ids)} proteins on rank {rank}")

        if args.backend == "esmc":
            embeddings = extract_esmc_embeddings(
                protein_ids=my_ids,
                sequences=sequences,
                model_dir=args.model_path,
                batch_size=args.batch_size,
                device=args.device,
                cache_path=cache_path,
                max_length=args.max_length,
                error_on_missing=error_on_missing,
                dtype=args.dtype,
            )
        else:
            embeddings = extract_esm_embeddings(
                protein_ids=my_ids,
                sequences=sequences,
                model_path=args.model_path,
                batch_size=args.batch_size,
                device=args.device,
                cache_path=cache_path,
                max_length=args.max_length,
                error_on_missing=error_on_missing,
            )

        print(f"[split] rank {rank} extracted {len(embeddings)} embeddings -> {cache_path}")

        # 合并
        if use_ddp:
            ddp_barrier()
            if rank == 0:
                merge_ddp_shards(final_path, args.output_dir, args.out_name_prefix, split, world)
                merged = torch.load(final_path, map_location="cpu")
                print(f"[merge] final merged embeddings: {len(merged)} -> {final_path}")
            ddp_barrier()
        if args.dry_run:
            break

    if rank == 0:
        print("\nDone.")


if __name__ == "__main__":
    main()
