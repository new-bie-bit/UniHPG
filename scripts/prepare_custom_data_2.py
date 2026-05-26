import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split


def _file_size_mb(path):
    try:
        return Path(path).stat().st_size / (1024 * 1024)
    except OSError:
        return None


def git_root():
    cur = Path(__file__).resolve().parent
    while cur != cur.parent:
        if (cur / ".git").exists():
            return cur
        cur = cur.parent
    raise RuntimeError("Not inside a git repository")


PROJECT_ROOT = git_root()
INPUT_FILE = PROJECT_ROOT / "data/ProteinGO_Real/raw_triples.txt"
OUTPUT_DIR = PROJECT_ROOT / "data/ProteinGO_Real"
HAS_FUNCTION_REL = "UniProt::has_function::Protein:GO"
PPI_REL = "STRING::interacts::Protein:Protein"


def _save_triples(output_dir, data, filename):
    with open(output_dir / filename, 'w', encoding='utf-8') as fout:
        for h, r, t in data:
            fout.write(f"{h}\t{r}\t{t}\n")


def _relation_summary(triples):
    freq = Counter(r for _, r, _ in triples)
    top_relations = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    return {key: int(value) for key, value in top_relations}


def _collect_split_stats(split_name, triples, train_proteins=None):
    protein_heads = {h for h, r, _ in triples if r == HAS_FUNCTION_REL and h.startswith("Protein::")}
    annotations = sum(1 for _, r, _ in triples if r == HAS_FUNCTION_REL)
    namespace_counts = Counter()
    for _, r, t in triples:
        if r != HAS_FUNCTION_REL or not t.startswith("GO::"):
            continue
        go_id = t[4:]
        if go_id.startswith("GO:"):
            namespace_counts[go_id.split(":", 1)[0]] += 1
    overlap = None
    if train_proteins is not None:
        denom = max(len(protein_heads), 1)
        overlap = len(protein_heads & train_proteins) / float(denom)
    return {
        "name": split_name,
        "num_triples": len(triples),
        "num_has_function_annotations": annotations,
        "num_proteins": len(protein_heads),
        "train_protein_overlap_ratio": overlap,
        "top_relations": _relation_summary(triples),
        "namespace_counts_proxy": dict(namespace_counts),
    }


def _write_stats(output_dir, filename, payload):
    with open(output_dir / filename, 'w', encoding='utf-8') as fout:
        json.dump(payload, fout, ensure_ascii=True, indent=2, sort_keys=True)


def _split_transductive(triples, train_ratio, valid_ratio, test_ratio, random_state):
    triple_relations = [r for _, r, _ in triples]
    train_data, temp_data, _, temp_rel = train_test_split(
        triples,
        triple_relations,
        test_size=1 - train_ratio,
        random_state=random_state,
        stratify=triple_relations
    )
    valid_data, test_data = train_test_split(
        temp_data,
        test_size=test_ratio / (valid_ratio + test_ratio),
        random_state=random_state,
        stratify=temp_rel
    )
    return train_data, valid_data, test_data


def _split_inductive(triples, train_ratio, valid_ratio, test_ratio, random_state):
    protein_go = [triple for triple in triples if triple[1] == HAS_FUNCTION_REL and triple[0].startswith("Protein::")]
    ppi = [triple for triple in triples if triple[1] == PPI_REL]
    shared_graph = [triple for triple in triples if triple[1] not in {HAS_FUNCTION_REL, PPI_REL}]

    proteins = sorted({h for h, _, _ in protein_go})
    if len(proteins) < 3:
        raise ValueError("Inductive split requires at least 3 proteins with has_function annotations.")

    train_proteins, temp_proteins = train_test_split(
        proteins,
        test_size=1 - train_ratio,
        random_state=random_state,
    )
    valid_proteins, test_proteins = train_test_split(
        temp_proteins,
        test_size=test_ratio / (valid_ratio + test_ratio),
        random_state=random_state,
    )
    split_sets = {
        "train": set(train_proteins),
        "valid": set(valid_proteins),
        "test": set(test_proteins),
    }

    split_triples = {
        "train": list(shared_graph),
        "valid": list(shared_graph),
        "test": list(shared_graph),
    }

    for triple in protein_go:
        head = triple[0]
        for split_name, protein_set in split_sets.items():
            if head in protein_set:
                split_triples[split_name].append(triple)
                break

    dropped_cross_split_ppi = 0
    for triple in ppi:
        h, _, t = triple
        assigned = False
        for split_name, protein_set in split_sets.items():
            if h in protein_set and t in protein_set:
                split_triples[split_name].append(triple)
                assigned = True
                break
        if not assigned:
            dropped_cross_split_ppi += 1

    meta = {
        "train_proteins": len(split_sets["train"]),
        "valid_proteins": len(split_sets["valid"]),
        "test_proteins": len(split_sets["test"]),
        "dropped_cross_split_ppi": dropped_cross_split_ppi,
    }
    return split_triples["train"], split_triples["valid"], split_triples["test"], split_sets, meta


def process_data(input_file, output_dir, train_ratio=0.8, valid_ratio=0.1, test_ratio=0.1,
                 split_mode="both", random_state=42):
    """
    功能：将一个包含所有三元组的 TSV 文件，处理成 UniHPG 常用的数据格式：
    - entities.dict / relations.dict（实体/关系到ID的映射）
    - train.tsv / valid.tsv / test.tsv（训练/验证/测试三元组）
    - entity_init_embeddings.npy（实体初始 embedding，这里用随机噪声占位）

    参数：
    - input_file: 输入三元组文件路径，每行格式为：Head\tRelation\tTail
    - output_dir: 输出目录
    - train_ratio, valid_ratio, test_ratio: 划分比例（默认 8:1:1）
    """

    input_file = Path(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # Step 1: 读取三元组文件，统计实体和关系集合
    # =========================
    print(f"Reading triples from {input_file.resolve()}...")
    print(f"Output directory: {output_dir.resolve()}")
    triples = []            # 存储所有合法三元组 (h, r, t)
    entities = set()        # 存储所有实体（头实体 + 尾实体）
    relations = set()       # 存储所有关系类型
    relation_freq = {}

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')

            # 输入格式必须是三列：h r t
            if len(parts) != 3:
                print(f"Skipping invalid line: {line.strip()}")
                continue

            h, r, t = parts
            triples.append((h, r, t))

            # 实体集合：头实体、尾实体都算
            entities.add(h)
            entities.add(t)

            # 关系集合：只从中间列统计
            relations.add(r)
            relation_freq[r] = relation_freq.get(r, 0) + 1

    print(f"Found {len(triples)} triples, {len(entities)} entities, {len(relations)} relations.")
    if relation_freq:
        top_relations = sorted(relation_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        top_rel_str = ", ".join([f"{k}:{v}" for k, v in top_relations])
        print(f"Top relations: {top_rel_str}")

    # =========================
    # Step 2: 对实体、关系排序并分配稳定的 ID（保证可复现）
    # =========================
    # 排序后再编号：同一个数据集每次跑出来的ID一致（很重要！）
    sorted_entities = sorted(list(entities))
    sorted_relations = sorted(list(relations))

    entity2id = {e: i for i, e in enumerate(sorted_entities)}
    relation2id = {r: i for i, r in enumerate(sorted_relations)}

    # =========================
    # Step 3: 保存实体/关系字典文件（entities.dict / relations.dict）
    # =========================
    # 格式：ID\t原字符串
    print("Saving entities.dict and relations.dict...")

    with open(output_dir / 'entities.dict', 'w', encoding='utf-8') as f:
        for entity, eid in entity2id.items():
            f.write(f"{eid}\t{entity}\n")

    with open(output_dir / 'relations.dict', 'w', encoding='utf-8') as f:
        for relation, rid in relation2id.items():
            f.write(f"{rid}\t{relation}\n")

    entities_dict_path = (output_dir / "entities.dict").resolve()
    relations_dict_path = (output_dir / "relations.dict").resolve()
    entities_size_mb = _file_size_mb(entities_dict_path)
    relations_size_mb = _file_size_mb(relations_dict_path)
    if entities_size_mb is None:
        print(f"Generated: {entities_dict_path} (lines: {len(entity2id)}, size: N/A)")
    else:
        print(f"Generated: {entities_dict_path} (lines: {len(entity2id)}, size: {entities_size_mb:.2f} MB)")
    if relations_size_mb is None:
        print(f"Generated: {relations_dict_path} (lines: {len(relation2id)}, size: N/A)")
    else:
        print(f"Generated: {relations_dict_path} (lines: {len(relation2id)}, size: {relations_size_mb:.2f} MB)")

    # =========================
    # Step 4: 划分 train/valid/test
    # =========================
    total = train_ratio + valid_ratio + test_ratio
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"train_ratio + valid_ratio + test_ratio 必须等于 1.0，当前为 {total}")
    split_summaries = {}

    if split_mode in {"transductive", "both"}:
        print("Splitting data into train/valid/test (transductive stratified by relation)...")
        train_data, valid_data, test_data = _split_transductive(
            triples, train_ratio, valid_ratio, test_ratio, random_state
        )
        _save_triples(output_dir, train_data, 'train.tsv')
        _save_triples(output_dir, valid_data, 'valid.tsv')
        _save_triples(output_dir, test_data, 'test.tsv')
        split_summaries["transductive"] = {
            "train": _collect_split_stats("train", train_data),
            "valid": _collect_split_stats("valid", valid_data),
            "test": _collect_split_stats("test", test_data),
        }

    if split_mode in {"inductive", "both"}:
        print("Splitting data into train/valid/test (inductive by protein identity)...")
        train_data, valid_data, test_data, split_sets, meta = _split_inductive(
            triples, train_ratio, valid_ratio, test_ratio, random_state
        )
        _save_triples(output_dir, train_data, 'inductive_train.tsv')
        _save_triples(output_dir, valid_data, 'inductive_valid.tsv')
        _save_triples(output_dir, test_data, 'inductive_test.tsv')
        split_summaries["inductive"] = {
            "meta": meta,
            "train": _collect_split_stats("train", train_data, train_proteins=split_sets["train"]),
            "valid": _collect_split_stats("valid", valid_data, train_proteins=split_sets["train"]),
            "test": _collect_split_stats("test", test_data, train_proteins=split_sets["train"]),
        }
        _write_stats(
            output_dir,
            'inductive_protein_splits.json',
            {key: sorted(value) for key, value in split_sets.items()}
        )

    if split_summaries:
        _write_stats(output_dir, 'split_stats.json', split_summaries)

    for name in ["train.tsv", "valid.tsv", "test.tsv", "inductive_train.tsv", "inductive_valid.tsv", "inductive_test.tsv", "split_stats.json", "inductive_protein_splits.json"]:
        p = (output_dir / name).resolve()
        if not p.exists():
            continue
        size_mb = _file_size_mb(p)
        if size_mb is None:
            print(f"Generated: {p} (size: N/A)")
        else:
            print(f"Generated: {p} (size: {size_mb:.2f} MB)")

    # # =========================
    # # Step 6: 生成“占位用”的实体初始向量（随机噪声）
    # # =========================
    # # 说明：UniHPG/LLaGO 这类方法通常希望 entity_init_embeddings.npy 是“有语义的向量”，
    # # 例如用 LLM embedding 或 domain embedding 生成。
    # # 这里为了跑通流程，先生成随机噪声作为 dummy embedding。
    # print("Generating dummy entity embeddings (Random Noise)...")
    # print("WARNING: 建议将 'entity_init_embeddings.npy' 替换为真实 embedding（比如 LLM embedding），性能会明显更好。")

    # embedding_dim = 768  # 常见 embedding 维度（如 BERT 系列）；你也可以根据自己模型修改
    # dummy_embeddings = np.random.randn(len(entities), embedding_dim).astype(np.float32)

    # np.save(os.path.join(output_dir, 'entity_init_embeddings.npy'), dummy_embeddings)
    # print(f"Saved dummy embeddings to {os.path.join(output_dir, 'entity_init_embeddings.npy')}")


if __name__ == "__main__":
    # =========================
    # Step 7: 解析命令行参数
    # =========================
    parser = argparse.ArgumentParser(description="Prepare custom dataset for UniHPG")

    parser.add_argument(
        "--input_file",
        type=str,
        default=str(INPUT_FILE),
        help="包含所有三元组的文件路径，每行格式：Head\\tRelation\\tTail"
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(OUTPUT_DIR),
        help="输出目录，保存 train/valid/test 以及 entities.dict/relations.dict 等文件"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.8,
        help="训练集比例"
    )
    parser.add_argument(
        "--valid_ratio",
        type=float,
        default=0.1,
        help="验证集比例"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.1,
        help="测试集比例"
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        default="both",
        choices=["transductive", "inductive", "both"],
        help="切分模式：图内、图外或同时输出"
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="随机种子"
    )
    # 解析参数
    args = parser.parse_args()

    # =========================
    # Step 8: 执行数据处理主流程
    # =========================
    process_data(
        args.input_file,
        args.output_dir,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
        test_ratio=args.test_ratio,
        split_mode=args.split_mode,
        random_state=args.random_state,
    )
