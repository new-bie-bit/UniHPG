import argparse
import json
import time
import os
import torch
import logging
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_curve, auc
try:
    from train.utils import *
    from train.model_common import *
    from train.dataloader import TrainDataset, TrainDatasetBCE, BidirectionalOneShotIterator
except ModuleNotFoundError:
    from utils import *
    from model_common import *
    from dataloader import TrainDataset, TrainDatasetBCE, BidirectionalOneShotIterator

try:
    import wandb  # type: ignore
except Exception:
    class _WandbStub:
        def init(self, *args, **kwargs):
            return None

        def log(self, *args, **kwargs):
            return None

    wandb = _WandbStub()

def construct_args():
    """
    构建并解析命令行参数。
    
    返回：
        args：解析后的参数对象
    """
    parser = argparse.ArgumentParser(description='UniHPG BCE Training')
    # 数据集路径
    parser.add_argument('--data_path', type=str, default='/data0/wengcchuang/LLaGO/data', help='数据集路径')
    parser.add_argument('--dataset', type=str, default='ProteinGO_Real', help='数据集名称')
    parser.add_argument('--log_file_path', type=str, default='./log_bce.txt', help='日志文件路径')
    parser.add_argument('--entity_struct_embeddings_path', type=str, default='', help='结构初始化嵌入（如ESM2）路径，形状[nentity, dim]')
    parser.add_argument('--entity_struct_mask_path', type=str, default='', help='结构初始化嵌入mask路径，形状[nentity]，bool或0/1')
    
    # BCE（Binary Cross-Entropy）相关设置
    parser.add_argument('--relation_id', type=int, default=8, help='has_function关系的ID')
    parser.add_argument('--pos_weight', type=float, default=100.0, help='BCE中正类的权重')
    parser.add_argument('--lambda_reg', type=float, default=0.1, help='KGE正则化损失的权重')
    parser.add_argument('--lambda_hier', type=float, default=0.0, help='GO层级一致性损失权重')
    parser.add_argument('--hier_margin', type=float, default=0.0, help='child-parent层级间隔')
    parser.add_argument('--lambda_hard_neg', type=float, default=0.0, help='困难负样本损失权重')
    parser.add_argument('--hard_neg_topk', type=int, default=64, help='每个protein选择的困难负样本数量')
    parser.add_argument('--hard_neg_mode', type=str, default='global', choices=['global', 'namespace'], help='困难负样本候选范围')
    parser.add_argument('--go_ancestor_path', type=str, default='', help='GO祖先闭包json路径')
    parser.add_argument('--go_namespace_map_path', type=str, default='', help='GO到namespace映射json路径')
    parser.add_argument('--train_file_name', type=str, default='train.tsv', help='训练三元组文件名')
    parser.add_argument('--valid_file_name', type=str, default='valid.tsv', help='验证三元组文件名')
    parser.add_argument('--namespace_split_mode', type=str, default='all', help='记录当前训练使用的切分模式标签')
    
    # 模型设置
    parser.add_argument('-de', '--double_entity_embedding', action='store_true', help='是否使用双重实体嵌入')
    parser.add_argument('-dr', '--double_relation_embedding', action='store_true', help='是否使用双重关系嵌入')
    parser.add_argument('-tr', '--triple_relation_embedding', action='store_true', help='是否使用三重关系嵌入')
    
    parser.add_argument('-n', '--negative_sample_size', default=128, type=int, help='负样本大小')
    parser.add_argument('-d', '--hidden_dim', default=1024, type=int, help='隐藏层维度')
    parser.add_argument('-g', '--gamma', default=12.0, type=float, help='模型中的gamma参数')
    parser.add_argument('-adv', '--negative_adversarial_sampling', action='store_true', help='是否启用负采样的对抗训练')
    parser.add_argument('-a', '--adversarial_temperature', default=1.0, type=float, help='对抗训练的温度参数')
    parser.add_argument('-b', '--batch_size', default=512, type=int, help='批处理大小')
    parser.add_argument('-r', '--regularization', default=0.0, type=float, help='正则化参数')
    parser.add_argument('--hake_p', default=0.5, type=float, help='HAKE模型的p参数')
    parser.add_argument('--hake_m', default=0.5, type=float, help='HAKE模型的m参数')
    parser.add_argument('--test_batch_size', default=16, type=int, help='测试时的批处理大小')
    
    parser.add_argument('--model', type=str, default='DistMult', help='使用的模型（如DistMult、TransE等）')
    parser.add_argument('--distance_metric', type=str, default='cosine', help='距离度量方式（如欧氏、余弦等）')
    
    # 超参数设置
    parser.add_argument('--rho', type=float, default=0.6, help='rho超参数')
    parser.add_argument('--zeta_2', type=float, default=0.5, help='zeta_2超参数')
    parser.add_argument('--zeta_3', type=float, default=1.8, help='zeta_3超参数')
    parser.add_argument('--text_dist_constraint', type=str, default="true", help='是否使用文本距离约束')
    parser.add_argument('--head_text_only_dropout', type=float, default=0.0, help='BCE分支中将部分head替换为text-only表示的概率（用于适配图外仅text推理）')
    parser.add_argument('--lambda_head_text_align', type=float, default=0.0, help='BCE分支中对齐head的融合表示与text表示的损失权重（cosine）')
    parser.add_argument('--bce_chunk_size', type=int, default=4096, help='BCE分支对全体entity打分时的chunk大小（避免显存爆炸）')
    
    # 训练设置
    parser.add_argument('--max_steps', default=100000, type=int, help='最大训练步数')
    parser.add_argument('--warm_up_steps', default=None, type=int, help='热身步数')
    parser.add_argument('--save_checkpoint_steps', default=5000, type=int, help='保存检查点的间隔步数')
    parser.add_argument('--log_steps', default=100, type=int, help='日志输出的间隔步数')
    parser.add_argument('--valid_steps', default=0, type=int, help='验证间隔，0表示仅在保存时验证')
    parser.add_argument('--valid_eval_batch_size', default=4, type=int, help='验证阶段的batch size，独立于训练batch避免OOM')
    parser.add_argument('--cuda', action='store_true', default=True, help='是否使用GPU')
    parser.add_argument('--uni_weight', action='store_true', help='是否使用统一权重')
    parser.add_argument('-lr', '--learning_rate', default=0.0001, type=float, help='学习率')
    parser.add_argument('-cpu', '--cpu_num', default=16, type=int, help='CPU核数')
    parser.add_argument('-init', '--init_checkpoint', default='', type=str, help='初始化模型的检查点路径')
    parser.add_argument('-save', '--save_path', default='./checkpoints_bce', type=str, help='保存模型的路径')
    
    parser.add_argument('--nentity', type=int, default=0, help='实体数量')
    parser.add_argument('--nrelation', type=int, default=0, help='关系数量')
    
    # 训练模式
    parser.add_argument('--do_train', action='store_true', default=True, help='是否进行训练')
    parser.add_argument('--do_valid', action='store_true', default=False, help='是否进行验证')
    parser.add_argument('--do_test', action='store_true', default=False, help='是否进行测试')
    
    args = parser.parse_args()
    args.data_path = f'{args.data_path}/{args.dataset}'
    
    return args


def _load_json_if_exists(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as fin:
        return json.load(fin)


def _resolve_optional_path(data_path, user_path, fallback_name):
    if user_path:
        return user_path
    candidate = os.path.join(data_path, fallback_name)
    return candidate if os.path.exists(candidate) else ''


def _build_go_training_assets(entity2id, go_namespace_map, go_ancestor_map):
    go_entity_mask = torch.zeros(len(entity2id), dtype=torch.bool)
    namespace_to_entity_ids = {}
    if go_namespace_map:
        grouped = {}
        for go_id, namespace in go_namespace_map.items():
            entity_name = f"GO::{go_id}"
            eid = entity2id.get(entity_name)
            if eid is None:
                continue
            go_entity_mask[eid] = True
            grouped.setdefault(namespace, []).append(eid)
        namespace_to_entity_ids = {ns: sorted(ids) for ns, ids in grouped.items()}
    else:
        for entity_name, eid in entity2id.items():
            if entity_name.startswith("GO::"):
                go_entity_mask[eid] = True

    namespace_names = sorted(namespace_to_entity_ids.keys())
    namespace_overlap_mask = None
    if namespace_names:
        namespace_overlap_mask = torch.zeros((len(namespace_names), len(entity2id)), dtype=torch.bool)
        for row, namespace in enumerate(namespace_names):
            namespace_overlap_mask[row, namespace_to_entity_ids[namespace]] = True

    child_ids = []
    parent_ids = []
    if go_ancestor_map:
        for child_go, ancestors in go_ancestor_map.items():
            child_eid = entity2id.get(f"GO::{child_go}")
            if child_eid is None:
                continue
            for parent_go in ancestors:
                parent_eid = entity2id.get(f"GO::{parent_go}")
                if parent_eid is None:
                    continue
                child_ids.append(child_eid)
                parent_ids.append(parent_eid)

    return {
        "go_entity_mask": go_entity_mask,
        "go_child_ids": torch.as_tensor(child_ids, dtype=torch.long),
        "go_parent_ids": torch.as_tensor(parent_ids, dtype=torch.long),
        "go_namespace_overlap_mask": namespace_overlap_mask,
        "namespace_to_entity_ids": namespace_to_entity_ids,
    }


def _group_bce_labels(triples, relation_id, candidate_entity_ids=None):
    grouped = {}
    for h, r, t in triples:
        if r != relation_id:
            continue
        grouped.setdefault(h, []).append(t)
    heads = sorted(grouped.keys())
    if candidate_entity_ids is None:
        candidate_entity_ids = sorted({tail for tails in grouped.values() for tail in tails})
    candidate_entity_ids = [int(x) for x in candidate_entity_ids]
    entity_to_col = {eid: idx for idx, eid in enumerate(candidate_entity_ids)}
    labels = np.zeros((len(heads), len(candidate_entity_ids)), dtype=np.uint8)
    for row, head in enumerate(heads):
        for tail in grouped[head]:
            col = entity_to_col.get(int(tail))
            if col is not None:
                labels[row, col] = 1
    return heads, labels, candidate_entity_ids


def _compute_fmax_aupr(preds, labels):
    if preds.size == 0 or labels.size == 0 or labels.sum() <= 0:
        return 0.0, 0.0, 0.0
    precision, recall, thresholds = precision_recall_curve(labels.ravel(), preds.ravel())
    f_scores = (2 * precision * recall) / np.clip(precision + recall, 1e-8, None)
    best_idx = int(np.argmax(f_scores))
    fmax = float(f_scores[best_idx])
    threshold = float(thresholds[min(best_idx, max(len(thresholds) - 1, 0))]) if len(thresholds) > 0 else 0.5
    return fmax, threshold, float(auc(recall, precision))


def evaluate_bce_split(model, triples, args, namespace_to_entity_ids):
    if not triples:
        return {}
    base_model = model.module if hasattr(model, 'module') else model
    eval_entity_ids = getattr(args, "go_eval_entity_ids", None)
    heads, labels, eval_entity_ids = _group_bce_labels(triples, args.relation_id, eval_entity_ids)
    if not heads:
        return {}

    device = next(base_model.parameters()).device
    head_tensor = torch.as_tensor(heads, dtype=torch.long, device=device)
    eval_entity_ids_t = torch.as_tensor(eval_entity_ids, dtype=torch.long, device=device)
    preds = []
    base_model.eval()
    with torch.no_grad():
        batch_size = max(1, int(getattr(args, "valid_eval_batch_size", 4)))
        for start in range(0, head_tensor.size(0), batch_size):
            batch_heads = head_tensor[start:start + batch_size]
            logits = base_model.score_all_tails(batch_heads, args.relation_id)
            logits = logits.index_select(1, eval_entity_ids_t)
            preds.append(torch.sigmoid(logits).cpu())
    pred_matrix = torch.cat(preds, dim=0).numpy()
    label_matrix = labels.astype(np.float32, copy=False)

    metrics = {}
    fmax, threshold, auprc = _compute_fmax_aupr(pred_matrix, label_matrix)
    metrics["valid_fmax_micro"] = fmax
    metrics["valid_auprc_micro"] = auprc
    metrics["valid_best_threshold"] = threshold
    eval_entity_to_col = {eid: idx for idx, eid in enumerate(eval_entity_ids)}
    for namespace, entity_ids in namespace_to_entity_ids.items():
        if not entity_ids:
            continue
        ns_cols = [eval_entity_to_col[eid] for eid in entity_ids if eid in eval_entity_to_col]
        if not ns_cols:
            continue
        ns_preds = pred_matrix[:, ns_cols]
        ns_labels = label_matrix[:, ns_cols]
        if ns_labels.sum() <= 0:
            continue
        ns_fmax, _, ns_auprc = _compute_fmax_aupr(ns_preds, ns_labels)
        short_name = namespace.replace("biological_process", "bp").replace("molecular_function", "mf").replace("cellular_component", "cc")
        metrics[f"valid_{short_name}_fmax"] = ns_fmax
        metrics[f"valid_{short_name}_auprc"] = ns_auprc
    return metrics


def _summarize_bce_triples(triples, relation_id, tail_to_namespace=None):
    pos = [(h, t) for h, r, t in triples if r == relation_id]
    if not pos:
        return {
            "num_pos": 0,
            "num_proteins": 0,
            "num_go_terms": 0,
            "avg_labels_per_protein": 0.0,
            "ns_num_pos": {},
        }
    heads = [h for h, _ in pos]
    tails = [t for _, t in pos]
    unique_heads = set(heads)
    unique_tails = set(tails)
    ns_counts = {}
    if tail_to_namespace:
        for _, t in pos:
            ns = tail_to_namespace.get(int(t))
            if ns is None:
                continue
            ns_counts[ns] = ns_counts.get(ns, 0) + 1
    return {
        "num_pos": len(pos),
        "num_proteins": len(unique_heads),
        "num_go_terms": len(unique_tails),
        "avg_labels_per_protein": float(len(pos)) / max(1, len(unique_heads)),
        "ns_num_pos": ns_counts,
        "protein_ids": unique_heads,
        "go_ids": unique_tails,
    }

def one_shot_iterator(dataloader):
    """
    将PyTorch数据加载器转换为Python迭代器。
    
    参数：
        dataloader: PyTorch的数据加载器
        
    返回：
        数据生成器
    """
    while True:
        for data in dataloader:
            yield data

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

def main(args):
    """
    训练主函数，负责初始化分布式训练、模型、数据加载等。
    
    参数：
        args：命令行解析后的参数对象
    """
    # Step 1: 获取当前进程的 local_rank，判断是否使用分布式训练（DDP）。
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_ddp = local_rank != -1  # 是否使用分布式训练

    # Step 2: 如果使用分布式训练，初始化分布式环境并设置每个GPU的设备ID。
    if is_ddp:
        dist.init_process_group(backend="nccl")  # 使用NCCL后端初始化进程组
        import atexit
        atexit.register(lambda: dist.is_initialized() and dist.destroy_process_group())  # 确保退出时销毁进程组
        n_gpus = torch.cuda.device_count()  # 获取可用GPU的数量
        if local_rank >= n_gpus:
            raise ValueError(f"Local rank {local_rank} exceeds available GPUs {n_gpus}")  # 确保local_rank不超过GPU数量
        torch.cuda.set_device(local_rank)  # 设置当前进程使用的GPU设备
        device = torch.device("cuda", local_rank)  # 将设备设置为对应的GPU
        args.batch_size = args.batch_size // dist.get_world_size()  # 在分布式训练中，调整批处理大小
    else:
        device = torch.device("cuda" if args.cuda else "cpu")  # 如果不使用分布式训练，直接选择CUDA或CPU

    # Step 3: 初始化WandB（仅在rank 0上初始化，避免多个进程同时初始化WandB）
    use_wandb = False
    if not is_ddp or local_rank == 0:
        try:
            wandb.init(project="LLaGO", config=args, name=f"BCE-{args.model}-{args.lambda_reg}--{args.namespace_split_mode}")
            use_wandb = True
        except Exception as e:
            print(f"wandb.init failed, continue without wandb: {e}")
        if not os.path.exists(args.save_path):
            os.makedirs(args.save_path)  # 创建保存模型的目录
    
    # Step 4: 初始化日志（仅在rank 0上初始化，避免多个进程同时写日志）
    if not is_ddp or local_rank == 0:
        set_logger(args)
    
    # Step 5: 加载实体和关系字典（并在DDP环境下进行广播）
    entity_dict_path = os.path.join(args.data_path, 'entities.dict')
    if not os.path.exists(entity_dict_path):
        entity_dict_path = os.path.join(os.path.dirname(args.data_path.rstrip('/')), 'entities.dict')
        
    with open(entity_dict_path) as fin:
        entity2id = dict()
        for line in fin:
            eid, entity = line.strip().split('\t')
            entity2id[entity] = int(eid)
    
    relation_dict_path = os.path.join(args.data_path, 'relations.dict')
    if not os.path.exists(relation_dict_path):
        relation_dict_path = os.path.join(os.path.dirname(args.data_path.rstrip('/')), 'relations.dict')
        
    with open(relation_dict_path) as fin:
        relation2id = dict()
        for line in fin:
            rid, relation = line.strip().split('\t')
            relation2id[relation] = int(rid)
    
    args.nentity = len(entity2id)  # 计算实体数量
    args.nrelation = len(relation2id)  # 计算关系数量
    
    if not is_ddp or local_rank == 0:
        logging.info(f"#entity: {args.nentity}, #relation: {args.nrelation}")
    
    # Step 6: 加载三元组数据并按关系ID分配到BCE（Binary Cross-Entropy）和正则化数据集
    train_file = os.path.join(args.data_path, args.train_file_name)
    if not os.path.exists(train_file):
        legacy_train = os.path.join(args.data_path, 'train.txt')
        train_file = legacy_train if os.path.exists(legacy_train) else os.path.join(args.data_path, 'train.tsv')
    train_triples = read_triple(train_file, entity2id, relation2id)
    valid_file = os.path.join(args.data_path, args.valid_file_name)
    valid_triples = read_triple(valid_file, entity2id, relation2id) if os.path.exists(valid_file) else []
    
    triples_bce = []  # 存储BCE数据集的三元组
    triples_reg = []  # 存储正则化数据集的三元组
    
    for h, r, t in train_triples:
        if r == args.relation_id:
            triples_bce.append((h, r, t))  # 将属于BCE的数据存储到triples_bce
        else:
            triples_reg.append((h, r, t))  # 将其他关系的数据存储到triples_reg
            
    if not is_ddp or local_rank == 0:
        logging.info(f"BCE Triples (Protein-GO): {len(triples_bce)}")
        logging.info(f"Reg Triples (PPI/Ontology): {len(triples_reg)}")

    go_ancestor_path = _resolve_optional_path(args.data_path, args.go_ancestor_path, 'go_ancestor_closure.json')
    go_namespace_map_path = _resolve_optional_path(args.data_path, args.go_namespace_map_path, 'go_namespace_map.json')
    go_ancestor_map = _load_json_if_exists(go_ancestor_path)
    go_namespace_map = _load_json_if_exists(go_namespace_map_path)
    assets = _build_go_training_assets(entity2id, go_namespace_map, go_ancestor_map)
    args.go_entity_mask = assets["go_entity_mask"]
    args.go_child_ids = assets["go_child_ids"]
    args.go_parent_ids = assets["go_parent_ids"]
    args.go_namespace_overlap_mask = assets["go_namespace_overlap_mask"]
    args.namespace_to_entity_ids = assets["namespace_to_entity_ids"]
    args.go_eval_entity_ids = sorted({eid for entity_ids in args.namespace_to_entity_ids.values() for eid in entity_ids})
    if not is_ddp or local_rank == 0:
        logging.info(
            "Loaded GO hierarchy assets: child_parent_pairs=%d, go_entities=%d, namespaces=%d",
            int(args.go_child_ids.numel()),
            int(args.go_entity_mask.sum().item()),
            len(args.namespace_to_entity_ids),
        )

        tail_to_ns = {}
        for ns, entity_ids in args.namespace_to_entity_ids.items():
            for eid in entity_ids:
                tail_to_ns[int(eid)] = ns

        train_stats = _summarize_bce_triples(train_triples, args.relation_id, tail_to_ns)
        valid_stats = _summarize_bce_triples(valid_triples, args.relation_id, tail_to_ns) if valid_triples else {}
        train_proteins = train_stats.pop("protein_ids", set())
        train_gos = train_stats.pop("go_ids", set())
        valid_proteins = valid_stats.pop("protein_ids", set()) if valid_stats else set()
        valid_gos = valid_stats.pop("go_ids", set()) if valid_stats else set()
        overlap_protein = len(train_proteins & valid_proteins) if valid_stats else 0
        overlap_go = len(train_gos & valid_gos) if valid_stats else 0

        logging.info(
            "Split summary: mode=%s, train=%s, valid=%s",
            args.namespace_split_mode,
            args.train_file_name,
            args.valid_file_name,
        )
        logging.info("Train has_function summary: %s", train_stats)
        if valid_stats:
            logging.info("Valid has_function summary: %s", valid_stats)
            logging.info(
                "Train/valid overlap: proteins=%d, go_terms=%d",
                overlap_protein,
                overlap_go,
            )
    
    # Step 7: 创建模型，使用不同的嵌入和超参数初始化
    entity_text_embeddings = read_entity_initial_embedding(args)
    entity_struct_embeddings = None
    entity_struct_mask = None

    # 处理结构初始化嵌入
    entity_struct_embeddings_path = args.entity_struct_embeddings_path
    if not entity_struct_embeddings_path:
        candidate = os.path.join(args.data_path, 'entity_struct_embeddings.npy')
        if os.path.exists(candidate):
            entity_struct_embeddings_path = candidate

    if entity_struct_embeddings_path and os.path.exists(entity_struct_embeddings_path):
        entity_struct_embeddings = torch.from_numpy(np.load(entity_struct_embeddings_path))
        
        entity_struct_mask_path = args.entity_struct_mask_path
        if not entity_struct_mask_path:
            candidate_mask = os.path.join(args.data_path, 'entity_struct_mask.npy')
            if os.path.exists(candidate_mask):
                entity_struct_mask_path = candidate_mask

        if entity_struct_mask_path and os.path.exists(entity_struct_mask_path):
            entity_struct_mask = torch.from_numpy(np.load(entity_struct_mask_path)).bool()
        if not is_ddp or local_rank == 0:
            mask_cnt = int(entity_struct_mask.sum().item()) if entity_struct_mask is not None else -1
            logging.info(f"Loaded struct embeddings: {entity_struct_embeddings_path} (mask_true={mask_cnt})")

    # Step 8: 创建模型实例并将其移动到设备上
    model = UniHPG(
        base_model=args.model,
        nentity=args.nentity,
        nrelation=args.nrelation,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        double_entity_embedding=args.double_entity_embedding,
        double_relation_embedding=args.double_relation_embedding,
        triple_relation_embedding=args.triple_relation_embedding,
        entity_text_embeddings=entity_text_embeddings,
        entity_struct_embeddings=entity_struct_embeddings,
        entity_struct_mask=entity_struct_mask,
        rho=args.rho,
        zeta_2=args.zeta_2,
        zeta_3=args.zeta_3,
        hake_m=args.hake_m,
        hake_p=args.hake_p,
        distance_metric=args.distance_metric,
        text_dist_constraint=args.text_dist_constraint
    )
    
    model.to(device)  # 将模型移到指定的设备（GPU/CPU）

    # Step 9: 如果使用分布式训练，将模型包装成分布式并行模型
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    # Step 10: 初始化优化器（Adam优化器）
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.learning_rate
    )
    
    # Step 11: 加载检查点（如果提供了初始化检查点路径）
    init_step = 0
    if args.init_checkpoint:
        if not is_ddp or local_rank == 0:
            logging.info(f"加载检查点 {args.init_checkpoint}")
        checkpoint = torch.load(os.path.join(args.init_checkpoint, 'checkpoints'), map_location=device)
        init_step = checkpoint['step']
        
        # 处理DDP加载
        state_dict = checkpoint['model_state_dict']
        if is_ddp:
            if not list(state_dict.keys())[0].startswith('module.'):
                state_dict = {f'module.{k}': v for k, v in state_dict.items()}
        else:
            if list(state_dict.keys())[0].startswith('module.'):
                state_dict = {k[7:]: v for k, v in state_dict.items()}
                
        model.load_state_dict(state_dict)
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Step 12: 创建数据加载器并开始训练循环
    ds_bce = TrainDatasetBCE(triples_bce, args.nentity, args.nrelation, args.relation_id)
    sampler_bce = DistributedSampler(ds_bce) if is_ddp else None
    dl_bce = DataLoader(ds_bce, batch_size=args.batch_size, shuffle=(sampler_bce is None), 
                        sampler=sampler_bce, num_workers=4, collate_fn=TrainDatasetBCE.collate_fn)
    iter_bce = one_shot_iterator(dl_bce)  # 创建数据迭代器

    # 处理正则化数据
    ds_reg_head = TrainDataset(triples_reg, args.nentity, args.nrelation, args.negative_sample_size, 'head-batch')
    ds_reg_tail = TrainDataset(triples_reg, args.nentity, args.nrelation, args.negative_sample_size, 'tail-batch')
    
    sampler_reg_head = DistributedSampler(ds_reg_head) if is_ddp else None
    sampler_reg_tail = DistributedSampler(ds_reg_tail) if is_ddp else None
    
    dl_reg_head = DataLoader(ds_reg_head, batch_size=args.batch_size, shuffle=(sampler_reg_head is None), 
                             sampler=sampler_reg_head, num_workers=4, collate_fn=TrainDataset.collate_fn)
    dl_reg_tail = DataLoader(ds_reg_tail, batch_size=args.batch_size, shuffle=(sampler_reg_tail is None), 
                             sampler=sampler_reg_tail, num_workers=4, collate_fn=TrainDataset.collate_fn)
    
    iter_reg = BidirectionalOneShotIterator(dl_reg_head, dl_reg_tail)  # 双向数据迭代器

    # Step 13: 开始训练循环，执行每个训练步骤
    if not is_ddp or local_rank == 0:
        logging.info("开始训练 BCE...")
    training_logs = []
    best_valid_metric = None
    best_valid_step = None
    
    for step in range(init_step, args.max_steps):
        # Step 14: 更新epoch并进行分布式采样器的epoch设置
        if is_ddp:
            epoch = step // (len(ds_bce) // args.batch_size + 1)
            sampler_bce.set_epoch(epoch)
            sampler_reg_head.set_epoch(epoch)
            sampler_reg_tail.set_epoch(epoch)

        batch_bce = next(iter_bce)
        batch_reg = next(iter_reg)
        
        # Step 15: 执行训练步骤
        if is_ddp:
            log = model.module.train_step_bce(model.module, optimizer, batch_bce, batch_reg, args)
        else:
            log = model.train_step_bce(model, optimizer, batch_bce, batch_reg, args)
            
        training_logs.append(log)
        
        # Step 16: 每log_steps步输出一次日志信息
        if step % args.log_steps == 0:
            metrics = {}
            for k in training_logs[0].keys():
                metrics[k] = sum([x[k] for x in training_logs]) / len(training_logs)
            
            if not is_ddp or local_rank == 0:
                logging.info(f"Step {step}: {metrics}")
                if use_wandb:
                    wandb.log(metrics, step=step)
            training_logs = []
            
        # Step 17: 每save_checkpoint_steps步保存一次模型检查点
        should_checkpoint = (
            args.save_checkpoint_steps > 0
            and (step + 1) % args.save_checkpoint_steps == 0
        )
        if should_checkpoint:
            if not is_ddp or local_rank == 0:
                save_variable_list = {
                    'step': step, 
                    'current_learning_rate': args.learning_rate,
                    'warm_up_steps': args.warm_up_steps
                }
                # 保存模型
                model_to_save = model.module if is_ddp else model
                save_model(model_to_save, optimizer, save_variable_list, args)

        should_validate = args.do_valid and valid_triples and (
            (args.valid_steps > 0 and (step + 1) % args.valid_steps == 0) or
            (args.valid_steps <= 0 and should_checkpoint)
        )
        if should_validate and (not is_ddp or local_rank == 0):
            valid_metrics = evaluate_bce_split(model, valid_triples, args, args.namespace_to_entity_ids)
            if valid_metrics:
                logging.info(f"Validation Step {step}: {valid_metrics}")
                if use_wandb:
                    wandb.log(valid_metrics, step=step)

                metric_key = "valid_auprc_micro" if "valid_auprc_micro" in valid_metrics else "valid_fmax_micro"
                current = float(valid_metrics.get(metric_key, 0.0))
                if best_valid_metric is None or current > best_valid_metric:
                    best_valid_metric = current
                    best_valid_step = step
                    best_dir = os.path.join(args.save_path, "best_checkpoint")
                    os.makedirs(best_dir, exist_ok=True)
                    old_save_path = args.save_path
                    try:
                        args.save_path = best_dir
                        save_variable_list = {
                            'step': step,
                            'best_metric_key': metric_key,
                            'best_metric_value': best_valid_metric,
                            'current_learning_rate': args.learning_rate,
                            'warm_up_steps': args.warm_up_steps
                        }
                        model_to_save = model.module if is_ddp else model
                        save_model(model_to_save, optimizer, save_variable_list, args)
                    finally:
                        args.save_path = old_save_path
                    logging.info(
                        "Saved best checkpoint: step=%d, %s=%.6f",
                        int(best_valid_step),
                        metric_key,
                        float(best_valid_metric),
                    )
    
    # Step 18: 训练结束后销毁分布式进程组
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    args = construct_args()
    main(args)
