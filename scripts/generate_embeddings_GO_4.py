import os
import argparse
import pickle
import tqdm
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from transformers import AutoTokenizer, AutoModel, AutoConfig
import json
import sys
from pathlib import Path


def git_root():
    cur = Path(__file__).resolve().parent
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Not inside a git repository")


PROJECT_ROOT = git_root()

# Initialize distributed environment
def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        local_rank = int(os.environ["LOCAL_RANK"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return local_rank, dist.get_world_size()
    else:
        # Fallback for single GPU
        return 0, 1


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()

class EntityDataset(Dataset):
    def __init__(self, entities, go_defs, protein_descs):
        self.entities = entities
        self.go_defs = go_defs
        self.protein_descs = protein_descs
        
    def __len__(self):
        return len(self.entities)
        
    def __getitem__(self, idx):
        entity = self.entities[idx]
        text = entity
        if entity.startswith('GO:'):
            if entity in self.go_defs:
                text = self.go_defs[entity]
            else:
                text = f"Gene Ontology term {entity}"
        elif entity.startswith('Protein::'):
            p_id = entity.replace('Protein::', '')
            if p_id in self.protein_descs:
                text = self.protein_descs[p_id]
            else:
                text = f"Protein {p_id}"
        return text

def load_entities(entities_file):
    entities = []
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"Loading entities from {entities_file}...")
    with open(entities_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                entities.append(parts[1])
    return entities

def load_go_definitions(obo_path):
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"Loading GO definitions from {obo_path}...")
    go_defs = {}
    current_term = None
    current_def = None
    current_name = None
    skip_mode = False
    
    with open(obo_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line == '[Term]':
                skip_mode = False
                if current_term and current_name:
                    desc = f"{current_name}"
                    if current_def:
                        desc += f": {current_def}"
                    go_defs[current_term] = desc
                current_term = None
                current_def = None
                current_name = None
            elif line == '[Typedef]':
                # Save previous term if any
                if current_term and current_name:
                    desc = f"{current_name}"
                    if current_def:
                        desc += f": {current_def}"
                    go_defs[current_term] = desc
                current_term = None
                current_def = None
                current_name = None
                skip_mode = True
                
            if skip_mode:
                continue

            if line.startswith('id: '):
                current_term = line[4:].strip()
            elif line.startswith('name: '):
                current_name = line[6:].strip()
            elif line.startswith('def: '):
                parts = line[5:].split('"')
                if len(parts) >= 2:
                    current_def = parts[1]
                    
    if current_term and current_name and not skip_mode:
        desc = f"{current_name}"
        if current_def:
            desc += f": {current_def}"
        go_defs[current_term] = desc

    return go_defs

def generate_embeddings(model_path, entities, go_defs, protein_desc_file, output_file, batch_size=16, debug=False, attn_implementation="auto"):
    local_rank, world_size = setup_distributed()
    is_main_process = (local_rank == 0)

    protein_descs = {}
    if os.path.exists(protein_desc_file):
        if is_main_process:
            print(f"Loading protein descriptions from {protein_desc_file}...")
        with open(protein_desc_file, 'r') as f:
            protein_descs = json.load(f)
    else:
        if is_main_process:
            print("Warning: Protein description file not found.")

    if is_main_process:
        print(f"Loading embedding model from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    attn_impl = None
    if attn_implementation and attn_implementation != "auto":
        attn_impl = attn_implementation
    else:
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
            if is_main_process:
                print("Using attn_implementation=flash_attention_2")
        except Exception:
            attn_impl = None

    load_kwargs = dict(
        trust_remote_code=True,
        output_hidden_states=True,
        torch_dtype=torch.bfloat16,
    )
    if attn_impl is not None:
        load_kwargs["attn_implementation"] = attn_impl
    model = AutoModel.from_pretrained(model_path, **load_kwargs).to(local_rank)
    model.eval()
    
    if debug:
        if is_main_process:
            print("DEBUG MODE: Processing only first 50 entities")
        entities = entities[:50]
    
    # Setup Dataset and Dataloader
    dataset = EntityDataset(entities, go_defs, protein_descs)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=local_rank, shuffle=False)
    dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    
    local_embeddings = []
    
    if is_main_process:
        print(f"Generating embeddings for {len(entities)} entities across {world_size} GPUs...")
        dataloader_iter = tqdm.tqdm(dataloader, desc="Generating embeddings", unit="batch")
    else:
        dataloader_iter = dataloader

    for batch_texts in dataloader_iter:
        inputs = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(local_rank)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
            if hasattr(outputs, 'last_hidden_state'):
                last_hidden_state = outputs.last_hidden_state
            elif hasattr(outputs, 'hidden_states'):
                last_hidden_state = outputs.hidden_states[-1]
            else:
                last_hidden_state = outputs[0]
            
            # Mean Pooling
            attention_mask = inputs['attention_mask']
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
            
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            local_embeddings.append(embeddings.cpu().numpy())
            
    # Concatenate local embeddings
    local_embeddings = np.concatenate(local_embeddings, axis=0)
    
    if dist.is_initialized():
        part_base = os.path.splitext(output_file)[0]
        part_file = f"{part_base}.part{local_rank}.npy"
        np.save(part_file, local_embeddings)
        dist.barrier()
        if is_main_process:
            total_samples = len(dataset)
            part0 = np.load(f"{part_base}.part0.npy")
            embedding_dim = part0.shape[1]
            final_embeddings = np.zeros((total_samples, embedding_dim), dtype=np.float32)
            for rank in range(world_size):
                part_path = f"{part_base}.part{rank}.npy"
                if not os.path.exists(part_path):
                    continue
                embs = np.load(part_path)
                indices = list(range(rank, total_samples, world_size))
                valid_count = len(indices)
                if len(embs) > valid_count:
                    embs = embs[:valid_count]
                elif len(embs) < valid_count:
                    indices = indices[:len(embs)]
                final_embeddings[indices] = embs
                os.remove(part_path)
            print(f"Saving embeddings shape {final_embeddings.shape} to {output_file}...")
            np.save(output_file, final_embeddings)
            print("Done!")
        dist.barrier()
    else:
        print(f"Saving embeddings shape {local_embeddings.shape} to {output_file}...")
        np.save(output_file, local_embeddings)
        print("Done!")

    cleanup_distributed()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default=str(PROJECT_ROOT / "LLMmodel" / "Qwen3-VL-Embedding-8B"))
    parser.add_argument("--entities_file", type=str, default=str(PROJECT_ROOT / "data" / "ProteinGO_Real" / "entities.dict"))
    parser.add_argument("--obo_file", type=str, default=str(PROJECT_ROOT / "data" / "origin" / "go-basic.obo"))
    parser.add_argument("--protein_desc_file", type=str, default=str(PROJECT_ROOT / "data" / "ProteinGO_Real" / "protein_descriptions.json"))
    parser.add_argument("--output_file", type=str, default=str(PROJECT_ROOT / "data" / "ProteinGO_Real" / "entity_text_embeddings.npy"))
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug_only", action="store_true")
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
    )
    
    args = parser.parse_args()
    
    if int(os.environ.get("RANK", 0)) == 0:
        print(f"[path] PROJECT_ROOT: {PROJECT_ROOT}")
    entities = load_entities(args.entities_file)
    go_defs = load_go_definitions(args.obo_file)
    if args.debug_only:
        if int(os.environ.get("RANK", 0)) == 0:
            print(f"[debug_only] entities={len(entities)} go_defs={len(go_defs)}")
        raise SystemExit(0)
    
    generate_embeddings(
        args.model_path,
        entities,
        go_defs,
        args.protein_desc_file,
        args.output_file,
        args.batch_size,
        args.debug,
        args.attn_implementation,
    )
