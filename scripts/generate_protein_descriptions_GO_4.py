import os
import argparse
import pickle
import json
import tqdm
import numpy as np
import torch
import torch.distributed as dist
from pathlib import Path
import heapq
from collections import defaultdict
from transformers import AutoProcessor, AutoModel

# =========================
# Project root
# =========================
def git_root():
    cur = Path(__file__).resolve().parent
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Not inside a git repository")

PROJECT_ROOT = git_root()
# =========================
# Step 0: Qwen3-VL 专用生成模型类（若 transformers 支持）
# =========================
try:
    from transformers import Qwen3VLForConditionalGeneration
    HAS_QWEN3_CLASS = True
except ImportError:
    HAS_QWEN3_CLASS = False


def _has_accelerate() -> bool:
    try:
        import accelerate  # noqa: F401
        return True
    except Exception:
        return False


def _has_flash_attn() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


def _resolve_attn_implementation(attn_implementation: str):
    if not attn_implementation or attn_implementation == "auto":
        if torch.cuda.is_available() and _has_flash_attn():
            return "flash_attention_2"
        return None
    return attn_implementation


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank, dist.get_world_size()
    return 0, 1


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


# =========================
# Fast JSONL helpers (append-only)
# =========================
def _load_jsonl_into_results(path: str, results: dict):
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                p_id = obj.get("p_id")
                txt = obj.get("text", "")
                if p_id and str(txt).strip():
                    results[p_id] = str(txt).strip()
            except Exception:
                continue


def _append_jsonl(path: str, items: list[tuple[str, str]]):
    if not items:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for p_id, text in items:
            f.write(json.dumps({"p_id": p_id, "text": text}, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


# =========================
# Step 1: 从 entities.dict 读取 Protein 列表
# =========================
def load_proteins(entities_file):
    proteins = []
    proteins_seen = set()
    total_entity_lines = 0
    protein_entries = 0
    print(f"Loading proteins from {entities_file}...")

    with open(entities_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                total_entity_lines += 1
                entity_id = parts[1]
                if entity_id.startswith("Protein::"):
                    protein_entries += 1
                    protein_name = entity_id.replace("Protein::", "")
                    if protein_name in proteins_seen:
                        continue
                    proteins_seen.add(protein_name)
                    proteins.append(protein_name)

    print(
        f"Found {len(proteins)} unique proteins (from {protein_entries} Protein:: entries; "
        f"{total_entity_lines} entity lines scanned)."
    )
    return proteins


# =========================
# Step 2: ID normalize
# =========================
# 目的：
# - Protein 实体可能是 "Protein::P12345" 或已经是 "P12345"
# - GO 实体可能是 "GO::GO:0008150" / "GO::0008150" / "GO:0008150" / "8150" 等
# - 为了下游对齐和查表，统一成标准形式：
#   - protein：去掉 "Protein::"
#   - go：统一为 "GO:0008150" 这样的 7 位数字格式
def _normalize_protein_id(x: str) -> str:
    if x.startswith("Protein::"):
        return x.replace("Protein::", "", 1)
    return x


def _normalize_go_id(x: str) -> str:
    if x.startswith("GO::"):
        x = x.replace("GO::", "", 1)
    x = x.strip()
    if x.startswith("GO:"):
        tail = x[3:]
        if tail.isdigit():
            return f"GO:{tail.zfill(7)}"
        return x
    if x.isdigit():
        return f"GO:{x.zfill(7)}"
    return x


def _strip_taxid(x: str) -> str:
    if "." in x:
        a, b = x.split(".", 1)
        if a.isdigit():
            return b
    return x


def load_fasta_sequences(fasta_path: str) -> tuple[list[str], dict]:
    if not fasta_path or not os.path.exists(fasta_path):
        raise FileNotFoundError(f"FASTA not found: {fasta_path}")
    names = []
    seq_map = {}
    current_id = None
    current_seq = []
    with open(fasta_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    seq = "".join(current_seq)
                    if seq:
                        names.append(current_id)
                        seq_map[current_id] = seq
                header = line[1:].split()[0]
                if header.startswith("Protein::"):
                    header = header.split("Protein::", 1)[1]
                current_id = header if header else None
                current_seq = []
            else:
                if current_id is None:
                    continue
                current_seq.append(line)
    if current_id is not None:
        seq = "".join(current_seq)
        if seq:
            names.append(current_id)
            seq_map[current_id] = seq
    if not names:
        raise RuntimeError(f"No sequences parsed from FASTA: {fasta_path}")
    return names, seq_map


def _select_go_ids_from_pred_row(row, go_list, topk: int, threshold: float):
    x = np.asarray(row, dtype=np.float32).reshape(-1)
    if x.shape[0] != len(go_list):
        raise ValueError(f"Prediction dim mismatch: pred_dim={x.shape[0]} vs go_list={len(go_list)}")
    if float(threshold) >= 0:
        idx = np.where(x >= float(threshold))[0]
    else:
        idx = np.arange(x.shape[0], dtype=np.int64)
    if idx.size == 0:
        return []
    scores = x[idx]
    order = np.argsort(-scores, kind="mergesort")
    if int(topk) > 0:
        order = order[: int(topk)]
    picked = idx[order]
    return [str(go_list[int(i)]) for i in picked.tolist()]


# =========================
# Step 3: 读取 Protein -> {BP/MF/CC GO IDs}
# =========================
def load_protein_go_namespace_map(dataset_state_dict_pkl: str, namespace_terms_pkl: str, split_mode: str):
    with open(dataset_state_dict_pkl, "rb") as f:
        dataset_state_dict = pickle.load(f)
    with open(namespace_terms_pkl, "rb") as f:
        namespace_terms = pickle.load(f)
    if split_mode == "train":
        split_keys = ["train"]
    elif split_mode == "all":
        split_keys = ["train", "test"]
    elif split_mode == "test":
        split_keys = ["test"]
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    namespaces = ["biological_process", "molecular_function", "cellular_component"]
    protein2ns = {}

    for split in split_keys:
        if split not in dataset_state_dict:
            continue
        for ns in namespaces:
            if ns not in dataset_state_dict[split]:
                continue
            proteins = dataset_state_dict[split][ns]["proteins"]
            annos = dataset_state_dict[split][ns]["prop_annotations"]
            terms = namespace_terms[ns]
            for p_id, idx_list in zip(proteins, annos):
                go_ids = [terms[i] for i in idx_list]
                entry = protein2ns.get(p_id)
                if entry is None:
                    entry = {"biological_process": [], "molecular_function": [], "cellular_component": []}
                    protein2ns[p_id] = entry
                entry[ns] = go_ids

    return protein2ns


def _load_go_namespace_maps_from_obo(obo_path: str):
    go2ns = {}
    alt2primary = {}

    cur_id = None
    cur_ns = None
    cur_alt = []
    in_term = False

    def _flush():
        nonlocal cur_id, cur_ns, cur_alt, in_term
        if cur_id and cur_ns:
            go2ns[cur_id] = cur_ns
            for a in cur_alt:
                alt2primary[a] = cur_id
        cur_id = None
        cur_ns = None
        cur_alt = []
        in_term = False

    with open(obo_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "[Term]":
                _flush()
                in_term = True
                continue
            if line == "[Typedef]":
                _flush()
                continue
            if not in_term:
                continue
            if line.startswith("id: "):
                cur_id = line[4:].strip()
                continue
            if line.startswith("namespace: "):
                cur_ns = line[11:].strip()
                continue
            if line.startswith("alt_id: "):
                cur_alt.append(line[8:].strip())
                continue

    _flush()
    return go2ns, alt2primary


def load_protein_go_namespace_map_from_swissprot(
    swissprot_pkl: str,
    namespace_terms_pkl: str,
    go_obo_path: str,
):
    with open(namespace_terms_pkl, "rb") as f:
        namespace_terms = pickle.load(f)

    bp_terms = set(namespace_terms.get("biological_process", []) or [])
    mf_terms = set(namespace_terms.get("molecular_function", []) or [])
    cc_terms = set(namespace_terms.get("cellular_component", []) or [])

    go2ns, alt2primary = _load_go_namespace_maps_from_obo(go_obo_path)

    df = pickle.load(open(swissprot_pkl, "rb"))
    sids_col = df["string_ids"]
    exp_col = df["exp_annotations"]

    pid2go = defaultdict(set)
    n_rows = 0
    n_rows_with_exp = 0
    exp_go_raw = 0
    exp_go_norm_kept = 0

    for sids, exp_annos in tqdm.tqdm(zip(sids_col, exp_col), desc="load exp_annotations", total=len(exp_col)):
        n_rows += 1
        if not isinstance(exp_annos, (list, tuple)) or not exp_annos:
            continue
        if not isinstance(sids, (list, tuple)) or not sids:
            continue
        n_rows_with_exp += 1
        norm_go = []
        for g in exp_annos:
            if not isinstance(g, str) or not g:
                continue
            exp_go_raw += 1
            ng = _normalize_go_id(g)
            if not ng or not ng.startswith("GO:"):
                continue
            norm_go.append(ng)
        if not norm_go:
            continue
        for sid in sids:
            if not isinstance(sid, str) or not sid:
                continue
            pid = _strip_taxid(sid)
            before = len(pid2go[pid])
            pid2go[pid].update(norm_go)
            after = len(pid2go[pid])
            if after > before:
                exp_go_norm_kept += (after - before)

    protein2ns = {}
    n_proteins_with_any_go = 0
    n_go_total = 0
    n_in_vocab = 0
    n_oov_but_bucketed = 0
    n_unknown = 0
    n_alt_mapped = 0

    for pid, goset in pid2go.items():
        bp = []
        mf = []
        cc = []
        for go in goset:
            if go in bp_terms:
                bp.append(go)
                n_in_vocab += 1
                continue
            if go in mf_terms:
                mf.append(go)
                n_in_vocab += 1
                continue
            if go in cc_terms:
                cc.append(go)
                n_in_vocab += 1
                continue

            ns = go2ns.get(go)
            if ns is None:
                p = alt2primary.get(go)
                if p is not None:
                    n_alt_mapped += 1
                    if p in bp_terms:
                        bp.append(p)
                        n_in_vocab += 1
                        continue
                    if p in mf_terms:
                        mf.append(p)
                        n_in_vocab += 1
                        continue
                    if p in cc_terms:
                        cc.append(p)
                        n_in_vocab += 1
                        continue
                    ns = go2ns.get(p)
                    if ns is not None:
                        go = p
                if ns is None:
                    n_unknown += 1
                    continue

            if ns == "biological_process":
                bp.append(go)
                n_oov_but_bucketed += 1
            elif ns == "molecular_function":
                mf.append(go)
                n_oov_but_bucketed += 1
            elif ns == "cellular_component":
                cc.append(go)
                n_oov_but_bucketed += 1
            else:
                n_unknown += 1

        bp = sorted(set(bp))
        mf = sorted(set(mf))
        cc = sorted(set(cc))
        if bp or mf or cc:
            n_proteins_with_any_go += 1
            n_go_total += (len(bp) + len(mf) + len(cc))
            protein2ns[pid] = {
                "biological_process": bp,
                "molecular_function": mf,
                "cellular_component": cc,
            }

    stats = {
        "rows": n_rows,
        "rows_with_exp": n_rows_with_exp,
        "proteins_with_exp_any": len(pid2go),
        "proteins_with_any_go_bucketed": n_proteins_with_any_go,
        "go_unique_bucketed_total": n_go_total,
        "exp_go_raw": exp_go_raw,
        "exp_go_unique_kept": exp_go_norm_kept,
        "in_vocab": n_in_vocab,
        "oov_bucketed": n_oov_but_bucketed,
        "unknown": n_unknown,
        "alt_mapped": n_alt_mapped,
        "obo_terms": len(go2ns),
        "obo_alt_ids": len(alt2primary),
    }
    return protein2ns, stats

# =========================
# Step 4: prompt builders
# =========================
def build_go_prompt(p_id: str, organism: str, bp_go_ids, mf_go_ids, cc_go_ids):
    bp_go_id_list_str = "，".join(bp_go_ids) if bp_go_ids else ""
    mf_go_id_list_str = "，".join(mf_go_ids) if mf_go_ids else ""
    cc_go_id_list_str = "，".join(cc_go_ids) if cc_go_ids else ""
    return (
        f"蛋白质“{p_id}”（生物体：{organism}）已知关联以下 Gene Ontology 注释（GO ID）：\n"
        f"BP: {bp_go_id_list_str}\n"
        f"MF: {mf_go_id_list_str}\n"
        f"CC: {cc_go_id_list_str}\n\n"
        "请基于这些 GO 注释所隐含的生物学语义，生成一段“蛋白中心（protein-centric）”的功能摘要，"
        "用于后续语义表示学习（embedding）与 GO 分类训练。请重点描述：\n"
        "1) 分子功能（Molecular Function）\n"
        "2) 生物学过程（Biological Process）\n"
        "3) 细胞组成/亚细胞定位（Cellular Component）\n"
        "4) 三者之间的关系：在哪里执行什么功能，从而参与/调控哪些过程（允许使用“可能/通常/推测”表不确定）\n"
        "硬性限制：输出英文，信息密度高、连贯、客观陈述，不要出现“作为AI”；输出中不要直接列出 GO ID。\n"
        "输出格式严格为一行：\n"
        f"This Protein:{p_id} has Molecular Function:..., Biological Process:..., Cellular Component:..., 三者关系:...\n"
        "不要编造具体底物/反应/结构细节；若注释不足或存在矛盾，请明确说明不确定性并给出最可能的 1–2 类功能方向。"
    )


def build_unknown_pred_go_prompt(unknown_label: str, bp_go_ids, mf_go_ids, cc_go_ids, seq: str = "", include_sequence: bool = False, seq_max_chars: int = 400):
    bp_go_id_list_str = "，".join(bp_go_ids) if bp_go_ids else ""
    mf_go_id_list_str = "，".join(mf_go_ids) if mf_go_ids else ""
    cc_go_id_list_str = "，".join(cc_go_ids) if cc_go_ids else ""
    seq_txt = ""
    if include_sequence:
        s = (seq or "").strip().replace("\n", "")
        if int(seq_max_chars) > 0 and len(s) > int(seq_max_chars):
            s = s[: int(seq_max_chars)] + "...(truncated)"
        seq_txt = f"\n氨基酸序列（仅供参考）：\n{s}\n"
    return (
        f"{unknown_label} 预测可能关联以下 Gene Ontology 注释（GO ID）：\n"
        f"BP: {bp_go_id_list_str}\n"
        f"MF: {mf_go_id_list_str}\n"
        f"CC: {cc_go_id_list_str}\n"
        f"{seq_txt}\n"
        "请基于这些“预测 GO 注释”所隐含的生物学语义，生成一段“蛋白中心（protein-centric）”的功能摘要，"
        "用于后续语义表示学习（embedding）与 GO 分类训练。请重点描述：\n"
        "1) 分子功能（Molecular Function）\n"
        "2) 生物学过程（Biological Process）\n"
        "3) 细胞组成/亚细胞定位（Cellular Component）\n"
        "4) 三者之间的关系：在哪里执行什么功能，从而参与/调控哪些过程（允许使用“可能/通常/推测”表不确定）\n"
        "硬性限制：输出英文，信息密度高、连贯、客观陈述，不要出现“作为AI”；输出中不要直接列出 GO ID。\n"
        "输出格式严格为一行：\n"
        "This unknown protein has Molecular Function:..., Biological Process:..., Cellular Component:..., 三者关系:...\n"
        "不要编造具体底物/反应/结构细节；若注释不足或存在矛盾，请明确说明不确定性并给出最可能的 1–2 类功能方向。"
    )


def build_fallback_prompt(p_id: str, organism: str):
    return (
        f"蛋白质“{p_id}”（生物体：{organism}）缺少明确的 GO 注释信息。\n"
        "请仅根据蛋白质名称与常见命名模式，推测并概括该蛋白家族的一般功能特征，重点包括分子功能、生物学过程、细胞定位及其关系。"
        "允许不确定性标注（可能/通常/推测）。输出英文，信息密度高、连贯、客观陈述，不要出现“作为AI”。\n"
        "输出格式严格为一行：\n"
        f"This Protein:{p_id} has Molecular Function:..., Biological Process:..., Cellular Component:..., 三者关系:...\n"
    )


def load_ppi_topk_map(tsv_paths, topk: int):
    missing = [p for p in tsv_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing triple files: {missing}")

    degree = defaultdict(int)
    for tsv_path in tsv_paths:
        with open(tsv_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                h, r, t = parts
                if "interacts" not in r:
                    continue
                if not h.startswith("Protein::") or not t.startswith("Protein::"):
                    continue
                a = _normalize_protein_id(h)
                b = _normalize_protein_id(t)
                degree[a] += 1
                degree[b] += 1

    k = max(int(topk), 0)
    if k == 0:
        return {}

    heap_k = k * 3
    topk_heaps = defaultdict(list)
    for tsv_path in tsv_paths:
        with open(tsv_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                h, r, t = parts
                if "interacts" not in r:
                    continue
                if not h.startswith("Protein::") or not t.startswith("Protein::"):
                    continue
                a = _normalize_protein_id(h)
                b = _normalize_protein_id(t)
                sa = degree.get(b, 0)
                sb = degree.get(a, 0)

                ha = topk_heaps[a]
                if len(ha) < heap_k:
                    heapq.heappush(ha, (sa, b))
                else:
                    if sa > ha[0][0]:
                        heapq.heapreplace(ha, (sa, b))

                hb = topk_heaps[b]
                if len(hb) < heap_k:
                    heapq.heappush(hb, (sb, a))
                else:
                    if sb > hb[0][0]:
                        heapq.heapreplace(hb, (sb, a))

    topk_map = {}
    for p_id, heap in topk_heaps.items():
        heap_sorted = sorted(heap, key=lambda x: (-x[0], x[1]))
        uniq = []
        seen = set()
        for _, n in heap_sorted:
            if n in seen:
                continue
            seen.add(n)
            uniq.append(n)
            if len(uniq) >= k:
                break
        if uniq:
            topk_map[p_id] = uniq
    return topk_map


def build_ppi_prompt(p_id: str, organism: str, neighbors, neighbor_summaries, k: int):
    neighbor_list_str = "，".join(neighbors) if neighbors else ""
    neighbor_summary_str = "\n".join(neighbor_summaries) if neighbor_summaries else ""
    return (
        f"蛋白质“{p_id}”（生物体：{organism}）缺少直接的 GO 注释信息。\n"
        f"已知其在蛋白互作网络（PPI）中与以下 Top-{k} 个蛋白互作（按置信度/分数排序）：\n"
        f"{neighbor_list_str}\n\n"
        f"其中部分邻居的功能摘要如下（若缺失则忽略）：\n"
        f"{neighbor_summary_str}\n\n"
        "请综合“互作邻居的功能语义 + 网络上下文”，生成一段“蛋白中心（protein-centric）”的功能摘要，"
        "用于后续语义表示学习（embedding）与 GO 分类训练。请重点描述：\n"
        "1) 分子功能（Molecular Function）\n"
        "2) 生物学过程（Biological Process）\n"
        "3) 细胞组成/亚细胞定位（Cellular Component）\n"
        "4) 三者之间的关系：定位如何支持功能、功能如何驱动过程；以及互作如何为推断提供依据（允许使用“可能/通常/推测”表不确定）\n"
        "硬性限制：输出英文，信息密度高、连贯、客观陈述，不要出现“作为AI”；不要编造具体底物/反应/结构细节。\n"
        "若邻居信息不足或相互矛盾，请明确说明不确定性，并给出最可能的 1–2 类功能方向。"
    )


# =========================
# Step 5: 生成描述（优化版：长度排序 + jsonl 追加 + microbatch）
# =========================
def generate_descriptions(
    model_path,
    output_file,
    proteins,
    batch_size=32,
    protein2ns=None,
    use_gt_go=True,
    split_mode="train",
    ppi_topk_map=None,
    use_ppi_prompt=False,
    ppi_topk=10,
    ppi_neighbor_summary_topn=5,
    ppi_neighbor_summary_max_chars=160,
    attn_implementation="auto",
    dtype="auto",
    max_new_tokens=256,
    save_every=400,
    prompt_mode="default",
    protein2seq=None,
    unknown_label="未知蛋白",
    unknown_include_sequence=False,
    unknown_seq_max_chars=400,
):
    local_rank, world_size = setup_distributed()
    is_main_process = (local_rank == 0)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    def log(msg: str):
        if is_main_process:
            print(msg)

    log(f"Loading model from {model_path}...")
    has_accelerate = _has_accelerate()
    resolved_attn_impl = _resolve_attn_implementation(attn_implementation)
    if resolved_attn_impl is not None:
        log(f"Using attn_implementation={resolved_attn_impl}")

    resolved_dtype = dtype
    if isinstance(resolved_dtype, str):
        if resolved_dtype == "bfloat16":
            resolved_dtype = torch.bfloat16
        elif resolved_dtype == "float16":
            resolved_dtype = torch.float16
        elif resolved_dtype == "auto":
            if resolved_attn_impl == "flash_attention_2" and torch.cuda.is_available():
                resolved_dtype = torch.bfloat16
        else:
            raise ValueError(f"Unknown dtype: {dtype}")

    if HAS_QWEN3_CLASS:
        log("Using Qwen3VLForConditionalGeneration class...")
        load_kwargs = dict(dtype=resolved_dtype, trust_remote_code=True)
        if resolved_attn_impl is not None:
            load_kwargs["attn_implementation"] = resolved_attn_impl
        if world_size == 1 and has_accelerate:
            load_kwargs["device_map"] = "auto"
        elif world_size == 1 and not has_accelerate:
            log("Warning: accelerate not installed; loading without device_map.")
            load_kwargs["low_cpu_mem_usage"] = True
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
    else:
        log("Qwen3VLForConditionalGeneration not found, using AutoModel (trust_remote_code=True)...")
        load_kwargs = dict(dtype=resolved_dtype, trust_remote_code=True)
        if resolved_attn_impl is not None:
            load_kwargs["attn_implementation"] = resolved_attn_impl
        if world_size == 1 and has_accelerate:
            load_kwargs["device_map"] = "auto"
        elif world_size == 1 and not has_accelerate:
            log("Warning: accelerate not installed; loading without device_map.")
            load_kwargs["low_cpu_mem_usage"] = True
        model = AutoModel.from_pretrained(model_path, **load_kwargs)

    if world_size > 1:
        model = model.to(local_rank)
    elif not has_accelerate:
        model = model.to("cuda:0" if torch.cuda.is_available() else "cpu")
    log("Loading processor...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.padding_side = "left"
    # output paths
    final_output_file = output_file
    base, _ext = os.path.splitext(final_output_file)
    part_output_file = f"{base}.part{local_rank}.jsonl"

    # resume: final json + part jsonl
    results = {}
    if os.path.exists(final_output_file):
        if is_main_process:
            log(f"Resuming from final json: {final_output_file}")
        try:
            with open(final_output_file, "r", encoding="utf-8") as f:
                results = json.load(f)
            results = {k: str(v).strip() for k, v in results.items() if str(v).strip()}
            if is_main_process:
                log(f"Loaded {len(results)} descriptions from final json.")
        except Exception:
            results = {}
            if is_main_process:
                log("Failed to load final json, continue with empty results.")

    _load_jsonl_into_results(part_output_file, results)
    if is_main_process:
        log(f"After loading part jsonl, total results={len(results)}")

    # decide to process
    all_to_process = [p for p in proteins if p not in results]
    proteins_to_process = all_to_process[local_rank::world_size] if world_size > 1 else all_to_process
    if world_size > 1:
        log(f"Remaining proteins to process: {len(all_to_process)} (per-rank: {len(proteins_to_process)})")
    else:
        log(f"Remaining proteins to process: {len(proteins_to_process)}")

    # length estimate for bucketing
    def _estimate_len(text: str) -> int:
        if tokenizer is not None:
            try:
                return len(tokenizer(text, add_special_tokens=False).input_ids)
            except Exception:
                pass
        return len(text)

    prepared = []
    for p_id in proteins_to_process:
        if str(prompt_mode).strip() == "unknown_pred_go":
            entry = protein2ns.get(p_id, {}) if protein2ns else {}
            seq = ""
            if protein2seq is not None:
                seq = str(protein2seq.get(p_id, "") or "")
            text_prompt = build_unknown_pred_go_prompt(
                unknown_label=str(unknown_label),
                bp_go_ids=entry.get("biological_process", []) or [],
                mf_go_ids=entry.get("molecular_function", []) or [],
                cc_go_ids=entry.get("cellular_component", []) or [],
                seq=seq,
                include_sequence=bool(unknown_include_sequence),
                seq_max_chars=int(unknown_seq_max_chars),
            )
        else:
            organism = "unknown organism"
            if "_" in p_id:
                organism = p_id.split("_")[-1]

            effective_use_gt = bool(use_gt_go)
            if split_mode == "test":
                effective_use_gt = False

            ns_entry = protein2ns.get(p_id) if (protein2ns and effective_use_gt) else None
            has_ppi = (
                bool(use_ppi_prompt)
                and ppi_topk_map is not None
                and p_id in ppi_topk_map
                and len(ppi_topk_map[p_id]) > 0
            )

            if ns_entry is not None:
                text_prompt = build_go_prompt(
                    p_id=p_id,
                    organism=organism,
                    bp_go_ids=ns_entry.get("biological_process", []),
                    mf_go_ids=ns_entry.get("molecular_function", []),
                    cc_go_ids=ns_entry.get("cellular_component", []),
                )
            elif has_ppi:
                neighbors = ppi_topk_map[p_id][: max(int(ppi_topk), 0)]
                neighbor_summaries = []
                for n_id in neighbors:
                    s = str(results.get(n_id, "")).strip()
                    if not s:
                        continue
                    if len(s) > int(ppi_neighbor_summary_max_chars):
                        s = s[: int(ppi_neighbor_summary_max_chars)] + "...(truncated)"
                    neighbor_summaries.append(f"{n_id}：{s}")
                    if len(neighbor_summaries) >= int(ppi_neighbor_summary_topn):
                        break

                text_prompt = build_ppi_prompt(
                    p_id=p_id,
                    organism=organism,
                    neighbors=neighbors,
                    neighbor_summaries=neighbor_summaries,
                    k=len(neighbors),
                )
            else:
                text_prompt = build_fallback_prompt(p_id=p_id, organism=organism)

        messages = [{"role": "user", "content": [{"type": "text", "text": text_prompt}]}]
        text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prepared.append((p_id, text_input, _estimate_len(text_input)))

    # sort by length to reduce padding
    prepared.sort(key=lambda x: x[2])

    def _is_cuda_oom(err: Exception) -> bool:
        msg = str(err).lower()
        return ("out of memory" in msg) or ("cuda out of memory" in msg)

    def _generate_texts_with_auto_microbatch(text_inputs_local: list[str]) -> list[str]:
        if not text_inputs_local:
            return []
        try:
            inputs = processor(text=text_inputs_local, padding=True, return_tensors="pt")
            inputs = inputs.to(model.device)
            with torch.inference_mode():
                generated_ids = model.generate(**inputs, max_new_tokens=int(max_new_tokens))
            input_len = int(inputs.input_ids.shape[1])
            generated_ids_trimmed = [out_ids[input_len:] for out_ids in generated_ids]
            return processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        except Exception as e:
            if torch.cuda.is_available() and _is_cuda_oom(e) and len(text_inputs_local) > 1:
                torch.cuda.empty_cache()
                mid = len(text_inputs_local) // 2
                left = _generate_texts_with_auto_microbatch(text_inputs_local[:mid])
                right = _generate_texts_with_auto_microbatch(text_inputs_local[mid:])
                return left + right
            raise

    processed_count = 0
    next_save_at = int(save_every) if int(save_every) > 0 else None
    pending_to_flush: list[tuple[str, str]] = []

    it = range(0, len(prepared), int(batch_size))
    if is_main_process:
        it = tqdm.tqdm(it)

    for i in it:
        chunk = prepared[i:i + int(batch_size)]
        if not chunk:
            continue
        p_ids = [x[0] for x in chunk]
        text_inputs = [x[1] for x in chunk]

        try:
            outs = _generate_texts_with_auto_microbatch(text_inputs)
            for p_id, out in zip(p_ids, outs):
                txt = str(out).strip()
                if txt:
                    results[p_id] = txt
                    pending_to_flush.append((p_id, txt))
        except Exception as e:
            print(f"[rank{local_rank}] Batch failed at i={i}, fallback to single. err={e}")
            for p_id, ti in zip(p_ids, text_inputs):
                try:
                    out = _generate_texts_with_auto_microbatch([ti])[0]
                    txt = str(out).strip()
                    if txt:
                        results[p_id] = txt
                        pending_to_flush.append((p_id, txt))
                except Exception as e2:
                    print(f"[rank{local_rank}] Error processing {p_id}: {e2}")
                    continue

        processed_count += len(chunk)
        if next_save_at is not None and processed_count >= next_save_at:
            _append_jsonl(part_output_file, pending_to_flush)
            pending_to_flush.clear()
            next_save_at += int(save_every)

    # final flush
    _append_jsonl(part_output_file, pending_to_flush)
    pending_to_flush.clear()

    if dist.is_initialized():
        cleanup_distributed()

    log(f"Done! part_output_file={part_output_file}")


# =========================
# Entry: parse args -> build maps -> run
# =========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path", type=str,
                        default=str(PROJECT_ROOT / "LLMmodel" / "Qwen3-VL-8B-Instruct"))
    parser.add_argument("--entities_file", type=str,
                        default=str(PROJECT_ROOT / "data" / "ProteinGO_Real" / "entities.dict"))
    parser.add_argument("--output_file", type=str,
                        default=str(PROJECT_ROOT / "data" / "ProteinGO_Real" / "protein_descriptions.json"))
    parser.add_argument("--triples_dir", type=str,
                        default=str(PROJECT_ROOT / "data" / "ProteinGO_Real"))

    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_gt_go", action="store_true")
    parser.add_argument("--split_mode", type=str, default="train", choices=["train", "test", "all"])
    parser.add_argument("--go_source", type=str, default="dataset_state",
                        choices=["dataset_state", "swissprot_exp"])

    parser.add_argument("--dataset_state_dict_pkl", type=str,
                        default=str(PROJECT_ROOT / "data" / "origin" / "dataset_state_dict.pkl"))
    parser.add_argument("--namespace_terms_pkl", type=str,
                        default=str(PROJECT_ROOT / "data" / "origin" / "namespace_terms.pkl"))
    parser.add_argument("--swissprot_pkl", type=str,
                        default=str(PROJECT_ROOT / "data" / "origin" / "swissprot_2022_04.pkl"))
    parser.add_argument("--go_obo_path", type=str,
                        default=str(PROJECT_ROOT / "data" / "origin" / "go-basic.obo"))

    parser.add_argument("--use_ppi_prompt", action="store_true")
    parser.add_argument("--ppi_topk", type=int, default=10)
    parser.add_argument("--ppi_neighbor_summary_topn", type=int, default=5)
    parser.add_argument("--ppi_neighbor_summary_max_chars", type=int, default=160)

    parser.add_argument("--attn_implementation", type=str, default="auto",
                        choices=["auto", "flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16"])
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--save_every", type=int, default=400)

    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug_samples", type=int, default=20)
    parser.add_argument("--debug_only", action="store_true")
    parser.add_argument("--prompt_mode", type=str, default="default", choices=["default", "unknown_pred_go"])
    parser.add_argument("--unknown_fasta", type=str, default="")
    parser.add_argument("--unknown_pred_npy", type=str, default="")
    parser.add_argument("--unknown_pred_bp_npy", type=str, default="")
    parser.add_argument("--unknown_pred_mf_npy", type=str, default="")
    parser.add_argument("--unknown_pred_cc_npy", type=str, default="")
    parser.add_argument("--unknown_pred_topk", type=int, default=50)
    parser.add_argument("--unknown_pred_threshold", type=float, default=-1.0)
    parser.add_argument("--unknown_label", type=str, default="未知蛋白xxx")
    parser.add_argument("--unknown_include_sequence", action="store_true")
    parser.add_argument("--unknown_seq_max_chars", type=int, default=400)

    args = parser.parse_args()

    proteins = []
    protein2ns = None
    protein2seq = None

    if args.prompt_mode == "unknown_pred_go":
        if not args.unknown_fasta:
            raise ValueError("--unknown_fasta is required when --prompt_mode=unknown_pred_go")
        fasta_names, fasta_seq_map = load_fasta_sequences(args.unknown_fasta)
        proteins = fasta_names
        protein2seq = fasta_seq_map

        with open(args.namespace_terms_pkl, "rb") as f:
            namespace_terms = pickle.load(f)
        bp_list = list(namespace_terms.get("biological_process", []) or [])
        mf_list = list(namespace_terms.get("molecular_function", []) or [])
        cc_list = list(namespace_terms.get("cellular_component", []) or [])

        protein2ns = {p: {"biological_process": [], "molecular_function": [], "cellular_component": []} for p in proteins}

        def _normalize_pred_array(arr, path: str):
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2:
                raise ValueError(f"Pred npy must be 1D or 2D, got shape={arr.shape} path={path}")
            if arr.shape[0] != len(proteins):
                raise ValueError(f"Pred rows mismatch: pred_n={arr.shape[0]} vs fasta_n={len(proteins)} path={path}")
            return arr

        def _apply_pred(path, go_list, ns_key: str):
            if not path:
                return
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            arr = np.load(path, mmap_mode="r")
            arr = _normalize_pred_array(arr, path)
            if arr.shape[1] != len(go_list):
                raise ValueError(f"Pred cols mismatch: pred_dim={arr.shape[1]} vs go_list={len(go_list)} ns={ns_key} path={path}")
            for i, p in enumerate(proteins):
                go_ids = _select_go_ids_from_pred_row(
                    arr[i],
                    go_list,
                    topk=int(args.unknown_pred_topk),
                    threshold=float(args.unknown_pred_threshold),
                )
                protein2ns[p][ns_key] = go_ids

        if args.unknown_pred_npy and not (args.unknown_pred_bp_npy or args.unknown_pred_mf_npy or args.unknown_pred_cc_npy):
            if not os.path.exists(args.unknown_pred_npy):
                raise FileNotFoundError(args.unknown_pred_npy)
            arr = np.load(args.unknown_pred_npy, mmap_mode="r")
            arr = _normalize_pred_array(arr, args.unknown_pred_npy)
            dim = int(arr.shape[1])
            candidates = []
            if dim == len(bp_list):
                candidates.append("biological_process")
            if dim == len(mf_list):
                candidates.append("molecular_function")
            if dim == len(cc_list):
                candidates.append("cellular_component")
            if len(candidates) != 1:
                raise ValueError(
                    f"Cannot infer namespace from pred_dim={dim}. "
                    f"Expected one of BP={len(bp_list)}, MF={len(mf_list)}, CC={len(cc_list)}. "
                    f"Please pass --unknown_pred_bp_npy/--unknown_pred_mf_npy/--unknown_pred_cc_npy explicitly."
                )
            ns = candidates[0]
            if ns == "biological_process":
                _apply_pred(args.unknown_pred_npy, bp_list, "biological_process")
            elif ns == "molecular_function":
                _apply_pred(args.unknown_pred_npy, mf_list, "molecular_function")
            else:
                _apply_pred(args.unknown_pred_npy, cc_list, "cellular_component")
        else:
            if args.unknown_pred_npy:
                raise ValueError("--unknown_pred_npy cannot be combined with --unknown_pred_{bp,mf,cc}_npy")

        _apply_pred(args.unknown_pred_bp_npy, bp_list, "biological_process")
        _apply_pred(args.unknown_pred_mf_npy, mf_list, "molecular_function")
        _apply_pred(args.unknown_pred_cc_npy, cc_list, "cellular_component")

        has_any = any(
            (len(v.get("biological_process", [])) + len(v.get("molecular_function", [])) + len(v.get("cellular_component", []))) > 0
            for v in protein2ns.values()
        )
        if not has_any:
            raise ValueError("No predicted GO IDs selected; check *_pred_*.npy paths and threshold/topk.")
    else:
        proteins = load_proteins(args.entities_file)

    if args.prompt_mode != "unknown_pred_go" and args.use_gt_go and args.split_mode != "test":
        if args.go_source == "dataset_state":
            if not os.path.exists(args.dataset_state_dict_pkl):
                raise FileNotFoundError(f"dataset_state_dict_pkl not found: {args.dataset_state_dict_pkl}")
            if not os.path.exists(args.namespace_terms_pkl):
                raise FileNotFoundError(f"namespace_terms_pkl not found: {args.namespace_terms_pkl}")
            protein2ns = load_protein_go_namespace_map(
                dataset_state_dict_pkl=args.dataset_state_dict_pkl,
                namespace_terms_pkl=args.namespace_terms_pkl,
                split_mode=args.split_mode,
            )
            entities_set = set(proteins)
            overlap = entities_set.intersection(protein2ns.keys())
            proteins_with_go = len(overlap)
            protein_go_pairs = 0
            unique_go_ids = set()
            for p_id in overlap:
                ns_entry = protein2ns.get(p_id, {})
                per_p = set()
                for ns in ["biological_process", "molecular_function", "cellular_component"]:
                    for go_id in ns_entry.get(ns, []):
                        per_p.add(go_id)
                protein_go_pairs += len(per_p)
                unique_go_ids.update(per_p)
            coverage = proteins_with_go / max(len(proteins), 1)
            avg_go = protein_go_pairs / max(proteins_with_go, 1)
            print(
                f"Loaded Protein-GO namespace annotations from dataset_state_dict.pkl: "
                f"{proteins_with_go}/{len(proteins)} proteins have >=1 GO "
                f"(coverage={coverage:.2%}), "
                f"{protein_go_pairs} unique Protein-GO pairs, "
                f"{len(unique_go_ids)} unique GO IDs, "
                f"avg_go_per_protein={avg_go:.2f}."
            )
        elif args.go_source == "swissprot_exp":
            if not os.path.exists(args.namespace_terms_pkl):
                raise FileNotFoundError(f"namespace_terms_pkl not found: {args.namespace_terms_pkl}")
            if not os.path.exists(args.swissprot_pkl):
                raise FileNotFoundError(f"swissprot_pkl not found: {args.swissprot_pkl}")
            if not os.path.exists(args.go_obo_path):
                raise FileNotFoundError(f"go_obo_path not found: {args.go_obo_path}")

            protein2ns, anno_stats = load_protein_go_namespace_map_from_swissprot(
                swissprot_pkl=args.swissprot_pkl,
                namespace_terms_pkl=args.namespace_terms_pkl,
                go_obo_path=args.go_obo_path,
            )
            entities_set = set(proteins)
            overlap = entities_set.intersection(protein2ns.keys())
            proteins_with_go = len(overlap)
            protein_go_pairs = 0
            unique_go_ids = set()
            for p_id in overlap:
                ns_entry = protein2ns.get(p_id, {})
                per_p = set()
                for ns in ["biological_process", "molecular_function", "cellular_component"]:
                    for go_id in ns_entry.get(ns, []):
                        per_p.add(go_id)
                protein_go_pairs += len(per_p)
                unique_go_ids.update(per_p)
            coverage = proteins_with_go / max(len(proteins), 1)
            avg_go = protein_go_pairs / max(proteins_with_go, 1)
            print(
                f"Loaded Protein-GO namespace annotations from swissprot exp_annotations: "
                f"{proteins_with_go}/{len(proteins)} proteins have >=1 GO "
                f"(coverage={coverage:.2%}), "
                f"{protein_go_pairs} unique Protein-GO pairs, "
                f"{len(unique_go_ids)} unique GO IDs, "
                f"avg_go_per_protein={avg_go:.2f}."
            )
            denom = (anno_stats.get("in_vocab", 0) + anno_stats.get("oov_bucketed", 0) + anno_stats.get("unknown", 0))
            if denom > 0:
                in_vocab_rate = anno_stats.get("in_vocab", 0) / denom
                oov_rate = anno_stats.get("oov_bucketed", 0) / denom
                unknown_rate = anno_stats.get("unknown", 0) / denom
            else:
                in_vocab_rate = 0.0
                oov_rate = 0.0
                unknown_rate = 0.0
            print(
                f"[exp_annotations stats] rows={anno_stats.get('rows')} rows_with_exp={anno_stats.get('rows_with_exp')} "
                f"proteins_with_exp_any={anno_stats.get('proteins_with_exp_any')} "
                f"proteins_with_any_go_bucketed={anno_stats.get('proteins_with_any_go_bucketed')} "
                f"exp_go_raw={anno_stats.get('exp_go_raw')} exp_go_unique_kept={anno_stats.get('exp_go_unique_kept')} "
                f"in_vocab={anno_stats.get('in_vocab')}({in_vocab_rate:.2%}) "
                f"oov_bucketed={anno_stats.get('oov_bucketed')}({oov_rate:.2%}) "
                f"unknown={anno_stats.get('unknown')}({unknown_rate:.2%}) "
                f"alt_mapped={anno_stats.get('alt_mapped')} "
                f"obo_terms={anno_stats.get('obo_terms')} obo_alt_ids={anno_stats.get('obo_alt_ids')}"
            )
        else:
            raise ValueError(f"Unknown go_source: {args.go_source}")

    ppi_topk_map = None
    if args.use_ppi_prompt:
        ppi_tsv_paths = []
        for fn in ["train.tsv", "valid.tsv", "test.tsv"]:
            p = os.path.join(args.triples_dir, fn)
            if os.path.exists(p):
                ppi_tsv_paths.append(p)
        if not ppi_tsv_paths:
            raise FileNotFoundError(f"No triple files found under: {args.triples_dir}")
        print(f"Loading PPI top-{args.ppi_topk} neighbors from {len(ppi_tsv_paths)} files...")
        ppi_topk_map = load_ppi_topk_map(ppi_tsv_paths, topk=args.ppi_topk)
        print(f"Loaded PPI neighbors for {len(ppi_topk_map)} proteins (top-{args.ppi_topk} per protein).")

    if args.debug or args.debug_only:
        sample_n = min(len(proteins), max(int(args.debug_samples), 0))
        effective_use_gt = protein2ns is not None and (
            args.prompt_mode == "unknown_pred_go" or (bool(args.use_gt_go) and args.split_mode != "test")
        )
        effective_use_ppi = bool(args.use_ppi_prompt) and ppi_topk_map is not None
        print(
            f"[DEBUG] prompt_mode={args.prompt_mode} sample_n={sample_n} effective_use_gt={effective_use_gt} "
            f"effective_use_ppi={effective_use_ppi} split_mode={args.split_mode}"
        )
        for idx, p_id in enumerate(proteins[:sample_n]):
            organism = "unknown organism"
            if "_" in p_id:
                organism = p_id.split("_")[-1]

            bp_go_ids = []
            mf_go_ids = []
            cc_go_ids = []
            if effective_use_gt and p_id in protein2ns:
                entry = protein2ns.get(p_id, {})
                bp_go_ids = entry.get("biological_process", []) or []
                mf_go_ids = entry.get("molecular_function", []) or []
                cc_go_ids = entry.get("cellular_component", []) or []

            ppi_neighbors_preview = ""
            n_ppi = 0
            if effective_use_ppi and p_id in ppi_topk_map:
                n_ppi = len(ppi_topk_map[p_id])
                ppi_neighbors_preview = "，".join(ppi_topk_map[p_id][: min(n_ppi, 5)])

            print(
                f"[DEBUG {idx + 1}/{sample_n}] p_id={p_id}\torganism={organism}\t"
                f"n_bp={len(bp_go_ids)}\tn_mf={len(mf_go_ids)}\tn_cc={len(cc_go_ids)}\t"
                f"n_ppi={n_ppi}\tppi_neighbors_preview={ppi_neighbors_preview}"
            )
        if args.debug_only:
            raise SystemExit(0)

    generate_descriptions(
        args.model_path,
        args.output_file,
        proteins,
        batch_size=args.batch_size,
        protein2ns=protein2ns,
        use_gt_go=args.use_gt_go,
        split_mode=args.split_mode,
        ppi_topk_map=ppi_topk_map,
        use_ppi_prompt=args.use_ppi_prompt,
        ppi_topk=args.ppi_topk,
        ppi_neighbor_summary_topn=args.ppi_neighbor_summary_topn,
        ppi_neighbor_summary_max_chars=args.ppi_neighbor_summary_max_chars,
        attn_implementation=args.attn_implementation,
        dtype=args.dtype,
        max_new_tokens=args.max_new_tokens,
        save_every=args.save_every,
        prompt_mode=args.prompt_mode,
        protein2seq=protein2seq,
        unknown_label=args.unknown_label,
        unknown_include_sequence=args.unknown_include_sequence,
        unknown_seq_max_chars=args.unknown_seq_max_chars,
    )
