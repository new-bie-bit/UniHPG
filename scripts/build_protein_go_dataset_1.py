import pickle
import os
import json
from collections import defaultdict, deque
from pathlib import Path

def _file_size_mb(path):
    try:
        return os.path.getsize(path) / (1024 * 1024)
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
OUTPUT_DIR = PROJECT_ROOT / 'data/ProteinGO_Real'


def _write_json(path, payload):
    with open(path, 'w', encoding='utf-8') as fout:
        json.dump(payload, fout, ensure_ascii=True, indent=2, sort_keys=True)


def _build_namespace_map(namespace_terms):
    namespace_map = {}
    for namespace, go_terms in namespace_terms.items():
        for go_id in go_terms:
            namespace_map[str(go_id)] = namespace
    return namespace_map


def _build_go_ancestor_closure(go_parents):
    closure = {}
    for go_id in sorted(go_parents.keys()):
        visited = set()
        queue = deque(go_parents.get(go_id, []))
        while queue:
            parent = queue.popleft()
            if parent in visited:
                continue
            visited.add(parent)
            for next_parent in go_parents.get(parent, []):
                if next_parent not in visited:
                    queue.append(next_parent)
        closure[go_id] = sorted(visited)
    return closure


def build_dataset(output_dir):
    """
    功能：
    从 GOdata 的 pickle + go-basic.obo + PPI(jsonl) 构建一个“统一的KG三元组集合”，
    并输出到 output_dir/raw_triples.txt，格式为：
        Head \t Relation \t Tail

    最终三元组来源包括：
    1) Protein -> GO 的注释三元组（has_function）
    2) GO -> GO 的本体结构三元组（is_a / relationship / alt_id / obsolete）
    3) Protein -> Protein 的 PPI 互作三元组（STRING::interacts）

    参数：
    - output_dir: 输出目录，默认 data/ProteinGO_Real
    """

    # =========================
    # Step 0: 准备输出目录
    # =========================
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 数据源目录
    data_dir = PROJECT_ROOT / 'data/origin'
    namespace_terms_path = data_dir / 'namespace_terms.pkl'
    dataset_state_dict_path = data_dir / 'dataset_state_dict.pkl'
    obo_path = data_dir / 'go-basic.obo'
    ppi_file = data_dir / 'swiss_filtered_ppi_2204.json'

    # =========================
    # Step 1: 读取核心 pickle 文件（namespace_terms / dataset_state_dict）
    # =========================
    # namespace_terms.pkl:
    #   dict: {ontology_name -> list_of_GO_term_ids}
    # dataset_state_dict.pkl:
    #   dict: {'train'/'test'/... -> {ontology_name -> {'proteins':..., 'prop_annotations':...}}}
    print("Loading pickle files...")

    with open(namespace_terms_path, 'rb') as f:
        namespace_terms = pickle.load(f)

    with open(dataset_state_dict_path, 'rb') as f:
        dataset_state_dict = pickle.load(f)

    # =========================
    # Step 2: 打印数据统计信息（便于 sanity-check）
    # =========================
    # 目的：快速确认每个 ontology 的 GO term 数量，以及 train/test 的蛋白数量
    print("--- Statistics ---")
    for label, path in [
        ("namespace_terms.pkl", namespace_terms_path),
        ("dataset_state_dict.pkl", dataset_state_dict_path),
        ("go-basic.obo", obo_path),
        ("swiss_filtered_ppi_2204.json", ppi_file),
    ]:
        size_mb = _file_size_mb(path)
        if size_mb is None:
            print(f"Input file: {label} -> {path} (size: N/A)")
        else:
            print(f"Input file: {label} -> {path} (size: {size_mb:.2f} MB)")

    if isinstance(namespace_terms, dict):
        print(f"Ontologies in namespace_terms.pkl: {sorted(namespace_terms.keys())}")
        all_go_terms = set()
        for v in namespace_terms.values():
            if isinstance(v, (list, tuple, set)):
                all_go_terms.update(v)
        print(f"Unique GO Terms in namespace_terms.pkl: {len(all_go_terms)}")

    if isinstance(dataset_state_dict, dict):
        print(f"Splits in dataset_state_dict.pkl: {sorted(dataset_state_dict.keys())}")

    for ontology in ['cellular_component', 'molecular_function', 'biological_process']:
        if ontology in namespace_terms:
            print(f"GO Terms in {ontology}: {len(namespace_terms[ontology])}")

    # 统计 train/test 蛋白数（通过聚合三个 ontology 的 proteins）
    total_proteins_count = 0
    for split in ['train', 'test']:
        if split in dataset_state_dict:
            split_proteins = set()
            split_annotation_edges = 0
            for ontology in ['cellular_component', 'molecular_function', 'biological_process']:
                if ontology in dataset_state_dict[split]:
                    if 'proteins' in dataset_state_dict[split][ontology]:
                        split_proteins.update(dataset_state_dict[split][ontology]['proteins'])
                    if 'prop_annotations' in dataset_state_dict[split][ontology]:
                        for x in dataset_state_dict[split][ontology]['prop_annotations']:
                            try:
                                split_annotation_edges += len(x)
                            except TypeError:
                                split_annotation_edges += 1
            print(f"Proteins in {split}: {len(split_proteins)}")
            print(f"Protein-GO annotations in {split}: {split_annotation_edges}")
            total_proteins_count += len(split_proteins)
    print("------------------")

    # 最终汇总三元组列表（所有来源都 append 进来）
    triples = []
    go_parent_pairs = set()
    go_parents = defaultdict(set)
    go_namespace_map = _build_namespace_map(namespace_terms)

    # =========================
    # Step 3: 构建 Protein -> GO 注释三元组（Protein-GO triples）
    # =========================
    # 目标：把 prop_annotations（GO term index 列表）映射成真正的 GO ID，
    # 构造 (Protein::<id>, UniProt::has_function::Protein:GO, GO::<GO:xxxxxxx>)
    print("Building Protein-GO triples...")

    # 仅处理 train / test（如果你还有 valid，可改成自动遍历 split keys）
    for split in ['train', 'test']:
        if split not in dataset_state_dict:
            continue

        print(f"Processing split: {split}")
        split_data = dataset_state_dict[split]

        # 依次处理三个 namespace（CC/MF/BP）
        for ontology in ['cellular_component', 'molecular_function', 'biological_process']:
            if ontology not in split_data:
                continue

            ontology_data = split_data[ontology]

            # 必须同时存在 proteins 和 prop_annotations 才能构造标注
            if 'proteins' not in ontology_data or 'prop_annotations' not in ontology_data:
                continue

            proteins = ontology_data['proteins']              # 蛋白列表（长度 N）
            annotations = ontology_data['prop_annotations']   # 标注列表（长度 N，每个元素是 GO index 列表）

            # namespace_terms 中提供：ontology -> GO term id 列表（用于 index->GO ID 映射）
            if ontology not in namespace_terms:
                print(f"Warning: Ontology {ontology} not found in namespace_terms")
                continue

            ontology_go_terms = namespace_terms[ontology]     # list[str]，例如 ["GO:0008150", ...]

            # 安全检查：proteins 与 annotations 应该一一对应
            if len(proteins) != len(annotations):
                print(f"Warning: Mismatch in proteins and annotations count for {split}/{ontology}")
                continue

            # 固定关系名：这里你用的是 has_function
            # 注意：虽然叫 has_function，但 CC/BP 也用同一个关系名（这在 KG 语义上可能略粗糙，但不影响跑通）
            relation = "UniProt::has_function::Protein:GO"

            # 逐蛋白构造多标签 triples
            for i, protein in enumerate(proteins):
                go_indices = annotations[i]                  # 某个蛋白对应的 GO index 列表
                head = f"Protein::{protein}"

                for go_idx in go_indices:
                    # 注：你这里假设 go_idx 是 int 且代表 ontology_go_terms 的索引
                    if isinstance(go_idx, int):
                        if go_idx < len(ontology_go_terms):
                            go_id = ontology_go_terms[go_idx]    # 取到真实 GO ID（如 GO:000xxxx）
                            tail = f"GO::{go_id}"
                            triples.append((head, relation, tail))
                        else:
                            # index 越界的情况：直接跳过（避免报错）
                            pass

    # =========================
    # Step 4: 从 go-basic.obo 构建 GO -> GO 的本体结构三元组（GO-GO triples）
    # =========================
    # 解析 [Term] 块：提取
    # - is_a: parent 关系
    # - relationship: part_of / regulates 等关系
    # - alt_id: 作为 same_as 关系
    # - is_obsolete: 标记 obsolete
    print("Building GO-GO triples from OBO...")

    current_term = None   # 当前正在解析的 GO term（如 GO:0008150）
    is_typedef = False    # OBO 文件里 [Typedef] 是关系定义块，不是 term，本脚本忽略它
    obo_term_blocks = 0
    obo_typedef_blocks = 0
    obo_is_a_edges = 0
    obo_relationship_edges = 0
    obo_relationship_by_type = {}
    obo_alt_id_edges = 0
    obo_obsolete_terms = 0

    with open(obo_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            # 4.1 遇到新块开始：[Term] 或 [Typedef]
            if line == '[Term]':
                current_term = None
                is_typedef = False
                obo_term_blocks += 1
            elif line == '[Typedef]':
                current_term = None
                is_typedef = True
                obo_typedef_blocks += 1

            # 4.2 读取 term 的 id: 行（只有在 [Term] 块内才记录）
            elif line.startswith('id: '):
                if not is_typedef:
                    current_term = line[4:].strip()  # 例如 "GO:0008150"

            # 4.3 在当前 term 有效的情况下，解析它的结构字段
            if current_term and not is_typedef:
                # -------- is_a 关系 --------
                # 格式: is_a: GO:0048308 ! organelle inheritance
                if line.startswith('is_a: '):
                    parts = line[6:].split('!')
                    parent_term = parts[0].strip()   # 例如 "GO:0048308"
                    triples.append((
                        f"GO::{current_term}",
                        "GO::is_a::GO:GO",
                        f"GO::{parent_term}"
                    ))
                    go_parent_pairs.add((current_term, parent_term))
                    go_parents[current_term].add(parent_term)
                    obo_is_a_edges += 1

                # -------- relationship 关系 --------
                # 格式示例:
                # relationship: part_of GO:0005737 ! cytoplasm
                # relationship: regulates GO:0006355 ! ...
                elif line.startswith('relationship: '):
                    parts = line[14:].split('!')
                    rel_content = parts[0].strip()    # "part_of GO:0005737"
                    rel_parts = rel_content.split(' ')
                    if len(rel_parts) >= 2:
                        rel_type = rel_parts[0]       # part_of / regulates / positively_regulates ...
                        target_term = rel_parts[1]    # GO:xxxxxxx
                        triples.append((
                            f"GO::{current_term}",
                            f"GO::{rel_type}::GO:GO",
                            f"GO::{target_term}"
                        ))
                        obo_relationship_edges += 1
                        obo_relationship_by_type[rel_type] = obo_relationship_by_type.get(rel_type, 0) + 1

                # -------- alt_id 别名关系 --------
                # 格式: alt_id: GO:0000001
                # 语义：alt_id 是当前 term 的旧ID/别名，通常可视为 same_as
                elif line.startswith('alt_id: '):
                    alt_id = line[8:].strip()
                    triples.append((
                        f"GO::{alt_id}",
                        "GO::same_as::GO:GO",
                        f"GO::{current_term}"
                    ))
                    obo_alt_id_edges += 1

                # -------- obsolete 标记 --------
                # 格式: is_obsolete: true
                # 你这里将其转为 (term, has_status, obsolete) 的三元组
                elif line.startswith('is_obsolete: true'):
                    triples.append((
                        f"GO::{current_term}",
                        "GO::has_status::GO:Literal",
                        "obsolete"
                    ))
                    obo_obsolete_terms += 1

    print("--- OBO Statistics ---")
    print(f"OBO Term blocks: {obo_term_blocks}")
    print(f"OBO Typedef blocks: {obo_typedef_blocks}")
    print(f"OBO is_a edges: {obo_is_a_edges}")
    print(f"OBO relationship edges: {obo_relationship_edges} (types: {len(obo_relationship_by_type)})")
    if obo_relationship_by_type:
        top_rel_types = sorted(obo_relationship_by_type.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        top_rel_str = ", ".join([f"{k}:{v}" for k, v in top_rel_types])
        print(f"OBO top relationship types: {top_rel_str}")
    print(f"OBO alt_id edges: {obo_alt_id_edges}")
    print(f"OBO obsolete terms: {obo_obsolete_terms}")
    print("----------------------")

    # =========================
    # Step 5: 处理 PPI 数据（Protein-Protein triples）
    # =========================
    # 输入: swiss_filtered_ppi_2204.json（看起来是 JSON Lines，每行一个 JSON）
    # 策略：
    #  - 读取 source/target/combined_score
    #  - 过滤 combined_score <= 900 的边（强互作才保留）
    #  - 去掉物种前缀（如 9606.P12345 -> P12345）
    #  - 构造 (Protein::<A>, STRING::interacts::Protein:Protein, Protein::<B>)
    print(f"Processing PPI data from {ppi_file}...")

    ppi_total_lines = 0
    ppi_invalid_json_lines = 0
    ppi_missing_endpoints = 0
    ppi_filtered_by_score = 0
    ppi_kept_interactions = 0
    ppi_unique_proteins = set()

    with open(ppi_file, 'r', encoding='utf-8') as f:
        for line in f:
            ppi_total_lines += 1
            try:
                data = json.loads(line)
                source_id = data.get("source")
                target_id = data.get("target")

                # 必须 source/target 都存在
                if source_id and target_id:
                    # 5.1 分数过滤：combined_score > 900 才保留
                    score = int(data.get("combined_score", 0))
                    if score <= 900:
                        ppi_filtered_by_score += 1
                        continue

                    # 5.2 构造蛋白实体名（默认保留原 id）
                    source_entity = f"Protein::{source_id}"
                    target_entity = f"Protein::{target_id}"

                    # 5.3 去除可能的物种前缀（例如 "9606.P12345"）
                    # 条件：有 '.' 且 '.' 前面是数字 => 认为是 taxid 前缀
                    if '.' in source_id and source_id.split('.')[0].isdigit():
                        source_id = source_id.split('.', 1)[1]
                        source_entity = f"Protein::{source_id}"
                    if '.' in target_id and target_id.split('.')[0].isdigit():
                        target_id = target_id.split('.', 1)[1]
                        target_entity = f"Protein::{target_id}"

                    relation = "STRING::interacts::Protein:Protein"
                    triples.append((source_entity, relation, target_entity))
                    ppi_kept_interactions += 1
                    ppi_unique_proteins.add(source_id)
                    ppi_unique_proteins.add(target_id)
                else:
                    ppi_missing_endpoints += 1

            except json.JSONDecodeError:
                # 该行不是合法 JSON，直接跳过
                ppi_invalid_json_lines += 1
                continue

    print("--- PPI Statistics ---")
    print(f"PPI total lines: {ppi_total_lines}")
    print(f"PPI invalid JSON lines: {ppi_invalid_json_lines}")
    print(f"PPI missing source/target: {ppi_missing_endpoints}")
    print(f"PPI filtered by combined_score<=900: {ppi_filtered_by_score}")
    print(f"PPI kept interactions (combined_score>900): {ppi_kept_interactions}")
    print(f"PPI unique proteins in kept interactions: {len(ppi_unique_proteins)}")
    print("----------------------")

    print(f"Total triples generated: {len(triples)}")

    # =========================
    # Step 6: 写出原始三元组文件 raw_triples.txt
    # =========================
    # 输出格式：Head \t Relation \t Tail
    output_path = Path(output_dir) / 'raw_triples.txt'
    parent_pairs_path = Path(output_dir) / 'go_parent_pairs.json'
    ancestor_closure_path = Path(output_dir) / 'go_ancestor_closure.json'
    namespace_map_path = Path(output_dir) / 'go_namespace_map.json'
    hierarchy_meta_path = Path(output_dir) / 'go_hierarchy_meta.json'

    print(f"Output directory: {Path(output_dir).resolve()}")
    print(f"Saving to {output_path.resolve()}...")

    with open(output_path, 'w', encoding='utf-8') as f:
        for h, r, t in triples:
            f.write(f"{h}\t{r}\t{t}\n")

    size_mb = _file_size_mb(output_path)
    if size_mb is None:
        print(f"Generated file: {output_path.resolve()} (size: N/A)")
    else:
        print(f"Generated file: {output_path.resolve()} (size: {size_mb:.2f} MB)")

    go_terms_in_graph = {
        item[4:]
        for triple in triples
        for item in (triple[0], triple[2])
        if item.startswith("GO::")
    }
    for go_id in go_terms_in_graph:
        go_parents.setdefault(go_id, set())

    go_parent_pairs_payload = [
        {"child": child, "parent": parent}
        for child, parent in sorted(go_parent_pairs)
    ]
    go_ancestor_closure = _build_go_ancestor_closure(go_parents)
    go_namespace_payload = {
        go_id: go_namespace_map[go_id]
        for go_id in sorted(go_terms_in_graph)
        if go_id in go_namespace_map
    }
    hierarchy_meta = {
        "num_go_terms_in_graph": len(go_terms_in_graph),
        "num_go_terms_with_namespace": len(go_namespace_payload),
        "num_parent_pairs": len(go_parent_pairs_payload),
        "num_terms_with_ancestors": sum(1 for ancestors in go_ancestor_closure.values() if ancestors),
        "ancestor_relation": "is_a",
    }

    _write_json(parent_pairs_path, go_parent_pairs_payload)
    _write_json(ancestor_closure_path, go_ancestor_closure)
    _write_json(namespace_map_path, go_namespace_payload)
    _write_json(hierarchy_meta_path, hierarchy_meta)

    print(f"Generated file: {parent_pairs_path.resolve()} (pairs: {len(go_parent_pairs_payload)})")
    print(f"Generated file: {ancestor_closure_path.resolve()} (terms: {len(go_ancestor_closure)})")
    print(f"Generated file: {namespace_map_path.resolve()} (mapped_terms: {len(go_namespace_payload)})")
    print(f"Generated file: {hierarchy_meta_path.resolve()}")
    print("Done!")


if __name__ == "__main__":
    # =========================
    # Step 7: 脚本入口：构建数据集
    # =========================
    build_dataset(OUTPUT_DIR)
