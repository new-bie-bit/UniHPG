import argparse
import json
import logging
import os
import pickle
import shutil
import subprocess
import sys
import copy

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve, auc
from tqdm import tqdm
try:
    import pred_ensemble
except ImportError:
    pred_ensemble = None

from train.model_common import UniHPG
from train.utils import read_entity_initial_embedding, read_triple

try:
    from compute_smin import SminComputer
except ImportError:
    SminComputer = None

EPS = 1e-8

try:
    from mmseqs.cached_search import cached_search_to_tsv as _mmseqs_cached_search_to_tsv
except Exception:
    _mmseqs_cached_search_to_tsv = None

# 设计对齐说明：
# 本方法是 HGAT-style inductive inference，通过
# Query–Anchor 语义注意力（text） -> Anchor–Anchor 结构传播（PPI） -> Anchor–Query 二阶聚合
# 实现无训练的局部推断（local inference），不进行任何参数更新。


class AnchorRetrieval:
    def __init__(self, args, id2entity, train_entity_ids, train_label_matrix, anchor_text_embs,
                 anchor_text_names, meme_preds_by_category, esm_index, esm_id_map,
                 esm_query_embs_by_category, esm_query_index_by_category, mmseqs_hits_by_category=None, esmc_hits_by_category=None):
        self.args = args
        self.id2entity = id2entity
        self.train_entity_ids = train_entity_ids
        self.train_label_matrix = train_label_matrix
        self.anchor_text_embs = anchor_text_embs
        self.anchor_text_names = anchor_text_names
        self.meme_preds_by_category = meme_preds_by_category
        self.esm_index = esm_index
        self.esm_id_map = esm_id_map
        self.esm_query_embs_by_category = esm_query_embs_by_category
        self.esm_query_index_by_category = esm_query_index_by_category
        self.mmseqs_hits_by_category = mmseqs_hits_by_category if mmseqs_hits_by_category is not None else {}
        self.esmc_hits_by_category = esmc_hits_by_category if esmc_hits_by_category is not None else {}
        self.esm2_hits_by_category = getattr(args, "_esm2_hits_by_category", {}) if getattr(args, "_esm2_hits_by_category", None) is not None else {}
        self.meme_pred_faiss_by_category = getattr(args, "_meme_pred_faiss_by_category", {}) if getattr(args, "_meme_pred_faiss_by_category", None) is not None else {}
        self.meme_pred_faiss_eids_by_category = getattr(args, "_meme_pred_faiss_eids_by_category", {}) if getattr(args, "_meme_pred_faiss_eids_by_category", None) is not None else {}
        self.meme_pred_faiss_pca_by_category = getattr(args, "_meme_pred_faiss_pca_by_category", {}) if getattr(args, "_meme_pred_faiss_pca_by_category", None) is not None else {}
        # entity_id -> row index in train_label_matrix
        self.train_eid_to_row = {int(eid): i for i, eid in enumerate(self.train_entity_ids.tolist() if hasattr(self.train_entity_ids, "tolist") else self.train_entity_ids)}

        self.qwen_cache = {}
        
    def _rerank_meme_on_candidates(self, meme_pred, candidate_ids):
        """
        meme_pred: (|namespace_go|,) float
        candidate_ids: iterable of KG entity_id
        return: dict[eid] = meme_sim_score  (only for candidates that exist in train_label_matrix)
        """
        if meme_pred is None:
            return {}

        # map candidates -> row indices in train_label_matrix
        row_ids = []
        eids = []
        for eid in candidate_ids:
            eid = int(eid)
            rid = self.train_eid_to_row.get(eid, None)
            if rid is None:
                continue
            row_ids.append(rid)
            eids.append(eid)

        if not eids:
            return {}

        query = torch.as_tensor(meme_pred, dtype=torch.float32)  # (D,)
        labels = torch.as_tensor(self.train_label_matrix[row_ids], dtype=query.dtype)  # (Ncand, D)

        if self.args.retrieval_meme_similarity == 'cosine':
            query_norm = torch.norm(query, p=2, dim=0).clamp_min(EPS)
            label_norm = torch.norm(labels, p=2, dim=1).clamp_min(EPS)
            sims = torch.matmul(labels, query) / (label_norm * query_norm)
        elif self.args.retrieval_meme_similarity == 'soft_jaccard':
            inter = torch.matmul(labels, query)
            sum_query = query.sum()
            sum_labels = labels.sum(dim=1)
            union = (sum_query + sum_labels - inter).clamp_min(EPS)
            sims = inter / union
        else:  # soft_f1
            inter = torch.matmul(labels, query)
            sum_query = query.sum()
            sum_labels = labels.sum(dim=1)
            denom = (sum_query + sum_labels).clamp_min(EPS)
            sims = 2.0 * inter / denom

        sims = sims.detach().cpu().numpy().tolist()
        return {eid: float(s) for eid, s in zip(eids, sims)}


    def retrieve(self, query, category):
        scores_esm = {}
        scores_meme = {}
        scores_meme_pred = {}
        scores_qwen = {}
        scores_mmseqs = {}
        scores_esmc = {}
        scores_esm2 = {}

        use_two_stage = bool(getattr(self.args, "retrieval_two_stage_esm_meme", False))
        w_esmc = float(getattr(self.args, "retrieval_w_esmc", 0.0))
        w_esm2 = float(getattr(self.args, "retrieval_w_esm2", 0.0))
        w_meme_pred = float(getattr(self.args, "retrieval_w_meme_pred", 0.0))

        # ----------------------------
        # Stage-1: ESM recall
        # ----------------------------
        if self.args.retrieval_use_esm:
            scores_esm = self._retrieve_esm(query, category)
        if getattr(self.args, "retrieval_use_mmseqs", False):
            scores_mmseqs = self._retrieve_mmseqs(query, category)
        if getattr(self.args, "retrieval_use_esmc", False) and w_esmc != 0.0:
            scores_esmc = self._retrieve_esmc(query, category)
        if getattr(self.args, "retrieval_use_esm2", False) and w_esm2 != 0.0:
            scores_esm2 = self._retrieve_esm2(query, category)
        if getattr(self.args, "retrieval_use_meme_pred", False) and w_meme_pred != 0.0:
            scores_meme_pred = self._retrieve_meme_pred(query, category)

        # Candidate pool
        if use_two_stage:
            # two-stage必须优先用ESM产生候选；如果ESM没有结果，再fallback到旧逻辑
            candidate_ids = list(set(scores_esm.keys()) | set(scores_mmseqs.keys()) | set(scores_esmc.keys()) | set(scores_esm2.keys()) | set(scores_meme_pred.keys()))
            if not candidate_ids:
                # fallback: 如果ESM没候选，就退化为原来的 MEME 全库检索（或空）
                if self.args.retrieval_use_meme and query.get("meme_pred") is not None:
                    scores_meme = self._retrieve_meme(query["meme_pred"])
                    candidate_ids = list(scores_meme.keys())
                else:
                    candidate_ids = []
        else:
            # 原逻辑：候选来自 MEME 或 ESM 的并集
            if self.args.retrieval_use_meme and query.get("meme_pred") is not None:
                scores_meme = self._retrieve_meme(query["meme_pred"])
            candidate_ids = list(set(scores_esm.keys()) | set(scores_meme.keys()) | set(scores_mmseqs.keys()) | set(scores_esmc.keys()) | set(scores_esm2.keys()) | set(scores_meme_pred.keys()))

        # ----------------------------
        # Stage-2: MEME rerank on candidates (GO-aware)
        # ----------------------------
        if use_two_stage:
            if self.args.retrieval_use_meme and query.get("meme_pred") is not None and candidate_ids:
                # 只在候选集合上做 MEME 相似度
                scores_meme = self._rerank_meme_on_candidates(query["meme_pred"], candidate_ids)
            else:
                scores_meme = {}

        # ----------------------------
        # Optional: Qwen rerank (on candidate pool)
        # ----------------------------
        if self.args.retrieval_use_qwen:
            if not candidate_ids:
                candidate_ids = self._candidate_pool_from_text(query["text_embedding"])
            scores_qwen = self._rerank_qwen(query, list(candidate_ids))

        # ----------------------------
        # Fuse scores
        # 注意：two-stage时，建议 w_meme 主导；w_esm 作为 tie-breaker
        # ----------------------------
        final_scores = {}
        all_ids = set(candidate_ids) | set(scores_qwen.keys()) | set(scores_meme.keys()) | set(scores_esm.keys()) | set(scores_mmseqs.keys()) | set(scores_esmc.keys()) | set(scores_esm2.keys()) | set(scores_meme_pred.keys())
        for pid in all_ids:
            pid = int(pid)
            final_scores[pid] = (
                self.args.retrieval_w_meme * scores_meme.get(pid, 0.0)
                + float(getattr(self.args, "retrieval_w_meme_pred", 0.0)) * scores_meme_pred.get(pid, 0.0)
                + self.args.retrieval_w_qwen * scores_qwen.get(pid, 0.0)
                + self.args.retrieval_w_esm * scores_esm.get(pid, 0.0)
                + float(getattr(self.args, "retrieval_w_mmseqs", 0.0)) * scores_mmseqs.get(pid, 0.0)
                + float(getattr(self.args, "retrieval_w_esmc", 0.0)) * scores_esmc.get(pid, 0.0)
                + float(getattr(self.args, "retrieval_w_esm2", 0.0)) * scores_esm2.get(pid, 0.0)
            )       

        if not final_scores:
            return []
        sorted_items = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        r_topk = int(getattr(self.args, "retrieval_topk", 0))
        if r_topk <= 0:
            topk = len(sorted_items)
        else:
            topk = min(r_topk, len(sorted_items))
        top_items = sorted_items[:topk]
        scores = torch.tensor([item[1] for item in top_items], dtype=torch.float32)
        weights = torch.softmax(scores / float(self.args.retrieval_temp), dim=0).tolist()

        anchors = []
        for (pid, score), weight in zip(top_items, weights):
            anchors.append({
                "entity_id": pid,
                "name": self.id2entity.get(pid, str(pid)),
                "score": float(score),
                "weight": float(weight),
                "score_meme": float(scores_meme.get(pid, 0.0)),
                "score_meme_pred": float(scores_meme_pred.get(pid, 0.0)),
                "score_qwen": float(scores_qwen.get(pid, 0.0)),
                "score_esm": float(scores_esm.get(pid, 0.0)),
                "score_mmseqs": float(scores_mmseqs.get(pid, 0.0)),
                "score_esmc": float(scores_esmc.get(pid, 0.0)),
                "score_esm2": float(scores_esm2.get(pid, 0.0)),
            })
        return anchors


    def _retrieve_meme(self, meme_pred):
        query = torch.as_tensor(meme_pred, dtype=torch.float32)
        labels = torch.as_tensor(self.train_label_matrix, dtype=query.dtype)
        if self.args.retrieval_meme_similarity == 'cosine':
            query_norm = torch.norm(query, p=2, dim=0).clamp_min(EPS)
            label_norm = torch.norm(labels, p=2, dim=1).clamp_min(EPS)
            sims = torch.matmul(labels, query) / (label_norm * query_norm)
        elif self.args.retrieval_meme_similarity == 'soft_jaccard':
            inter = torch.matmul(labels, query)
            sum_query = query.sum()
            sum_labels = labels.sum(dim=1)
            union = (sum_query + sum_labels - inter).clamp_min(EPS)
            sims = inter / union
        else:
            inter = torch.matmul(labels, query)
            sum_query = query.sum()
            sum_labels = labels.sum(dim=1)
            denom = (sum_query + sum_labels).clamp_min(EPS)
            sims = 2.0 * inter / denom
        topk = min(self.args.retrieval_meme_topk, sims.size(0))
        top_s, top_i = torch.topk(sims, k=topk, largest=True)
        return {int(self.train_entity_ids[i]): float(score) for i, score in zip(top_i.tolist(), top_s.tolist())}

    def _candidate_pool_from_text(self, query_text_emb):
        sims = torch.matmul(self.anchor_text_embs, query_text_emb)
        topk = min(self.args.retrieval_qwen_candidate_topk, sims.size(0))
        _, top_i = torch.topk(sims, k=topk, largest=True)
        return [int(self.train_entity_ids[i]) for i in top_i.tolist()]

    def _rerank_qwen(self, query, candidate_ids):
        # 仅对候选集合做 rerank，需外部模型支持；此处保留接口与缓存结构。
        # 如果没有提供 qwen 相关资源，则跳过并返回空分数。
        if not self.args.retrieval_use_qwen:
            return {}
        if not self.args.retrieval_qwen_enable:
            return {}
        scores = {}
        for cid in candidate_ids:
            key = (query["name"], cid)
            if key in self.qwen_cache:
                scores[cid] = self.qwen_cache[key]
                continue
            scores[cid] = 0.0
            self.qwen_cache[key] = scores[cid]
        return scores

    def _retrieve_esm(self, query, category):
        if self.esm_index is None or self.esm_id_map is None:
            return {}
        if category not in self.esm_query_embs_by_category:
            return {}
        q_index = self.esm_query_index_by_category.get(category, {}).get(query["name"])
        if q_index is None:
            return {}
        q_emb = self.esm_query_embs_by_category[category][q_index].astype(np.float32)
        q_emb = q_emb / (np.linalg.norm(q_emb) + EPS)
        scores, indices = self.esm_index.search(q_emb[None, :], self.args.retrieval_esm_topk)
        scores = scores.flatten().tolist()
        indices = indices.flatten().tolist()
        results = {}
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self.esm_id_map):
                continue
            pid = int(self.esm_id_map[idx])
            results[pid] = float(score)
        return results

    def _retrieve_mmseqs(self, query, category):
        if not self.mmseqs_hits_by_category:
            return {}
        cat_hits = self.mmseqs_hits_by_category.get(category, None)
        if cat_hits is None:
            cat_hits = self.mmseqs_hits_by_category.get("", {})
        hits = cat_hits.get(query["name"], None)
        if hits is None:
            return {}
        return hits

    def _retrieve_esmc(self, query, category):
        if not self.esmc_hits_by_category:
            return {}
        cat_hits = self.esmc_hits_by_category.get(category, None)
        if cat_hits is None:
            cat_hits = self.esmc_hits_by_category.get("", {})
        hits = cat_hits.get(query["name"], None)
        if hits is None:
            return {}
        return hits

    def _retrieve_esm2(self, query, category):
        cat_hits = self.esm2_hits_by_category.get(category, None)
        if cat_hits is None:
            cat_hits = self.esm2_hits_by_category.get("", {})
        hits = cat_hits.get(query["name"], None)
        if hits is None:
            return {}
        return hits

    def _retrieve_meme_pred(self, query, category):
        meme_pred = query.get("meme_pred", None)
        if meme_pred is None:
            return {}
        index = self.meme_pred_faiss_by_category.get(category, None)
        eids = self.meme_pred_faiss_eids_by_category.get(category, None)
        pca = self.meme_pred_faiss_pca_by_category.get(category, None)
        if index is None or eids is None or pca is None:
            return {}
        try:
            import faiss
        except Exception:
            return {}
        q = np.asarray(meme_pred, dtype=np.float32).reshape(1, -1)
        q_p = pca.apply_py(q)
        faiss.normalize_L2(q_p)
        topk = int(getattr(self.args, "retrieval_meme_pred_topk", 256))
        D, I = index.search(q_p, topk)
        out = {}
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx < 0:
                continue
            out[int(eids[int(idx)])] = float(score)
        return out


def construct_args():
    parser = argparse.ArgumentParser(description='LLaGO_MMseq2 BCE Evaluation (HGAT-style inductive inference)')
    parser.add_argument('--data_path', type=str, default='/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/data/ProteinGO_Real')
    parser.add_argument('--init_checkpoint', required=True, type=str)
    parser.add_argument('--dataset_pkl', type=str, default='/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/data/GOdata/data/dataset_state_dict.pkl')
    parser.add_argument('--retrieval_anchor_dataset_pkl', type=str, default='',
                        help='Optional: use a different dataset_pkl for retrieval anchor train split')
    parser.add_argument('--retrieval_anchor_extra_splits', type=str, default='')
    parser.add_argument('--retrieval_anchor_extra_use_labels', action='store_true')
    parser.add_argument('--namespace_pkl', type=str, default='/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/data/GOdata/data/namespace_terms.pkl')
    parser.add_argument('--split_key', type=str, default='ind_test')
    parser.add_argument('--inductive_embeddings_npy', type=str, default='')
    parser.add_argument('--inductive_index_json', type=str, default='')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--model', type=str, default='DistMult')
    parser.add_argument('--hidden_dim', default=1024, type=int)

    parser.add_argument('--anchor_topk', type=int, default=64)
    parser.add_argument('--anchor_temp', type=float, default=0.07)
    parser.add_argument('--prop_hops', type=int, default=1)
    
    parser.add_argument('--meme_alpha', type=float, default=1.0,
                    help='scale for struct_hat before mixing into final embedding')

    parser.add_argument('--meme_pred_bp', type=str, default='')
    parser.add_argument('--meme_pred_mf', type=str, default='')
    parser.add_argument('--meme_pred_cc', type=str, default='')

    parser.add_argument('--retrieval_use_meme', action='store_true')
    parser.add_argument('--retrieval_use_meme_pred', action='store_true')
    parser.add_argument('--retrieval_use_qwen', action='store_true')
    parser.add_argument('--retrieval_use_esm', action='store_true')
    parser.add_argument('--retrieval_use_mmseqs', action='store_true')
    parser.add_argument('--retrieval_use_esmc', action='store_true')
    parser.add_argument('--retrieval_use_esm2', action='store_true')
    parser.add_argument('--retrieval_w_meme', type=float, default=0.5)
    parser.add_argument('--retrieval_w_meme_pred', type=float, default=0.2)
    parser.add_argument('--retrieval_w_qwen', type=float, default=0.3)
    parser.add_argument('--retrieval_w_esm', type=float, default=0.2)
    parser.add_argument('--retrieval_w_mmseqs', type=float, default=0.2)
    parser.add_argument('--retrieval_w_esmc', type=float, default=0.2)
    parser.add_argument('--retrieval_w_esm2', type=float, default=0.2)
    parser.add_argument('--retrieval_topk', type=int, default=64)
    parser.add_argument('--retrieval_temp', type=float, default=0.07)
    parser.add_argument('--retrieval_meme_topk', type=int, default=128)
    parser.add_argument('--retrieval_meme_temp', type=float, default=0.07)
    parser.add_argument('--retrieval_meme_similarity', type=str, default='soft_f1',
                        choices=['soft_f1', 'soft_jaccard', 'cosine'])
    parser.add_argument('--retrieval_qwen_candidate_topk', type=int, default=256)
    parser.add_argument('--retrieval_qwen_enable', action='store_true')
    parser.add_argument('--retrieval_esm_index', type=str, default='')
    parser.add_argument('--retrieval_esm_id_map', type=str, default='')
    parser.add_argument('--retrieval_esm_query_npy', type=str, default='')
    parser.add_argument('--retrieval_esm_query_index_json', type=str, default='')
    parser.add_argument('--retrieval_esm_topk', type=int, default=256)
    parser.add_argument('--retrieval_esmc_features_pt', type=str, default='')
    parser.add_argument('--retrieval_esmc_protein_list', type=str, default='')
    parser.add_argument('--retrieval_esmc_topk', type=int, default=256)
    parser.add_argument('--retrieval_esmc_batch', type=int, default=64)
    parser.add_argument('--retrieval_esm2_train_pt', type=str, default='')
    parser.add_argument('--retrieval_esm2_query_pt', type=str, default='')
    parser.add_argument('--retrieval_esm2_topk', type=int, default=256)
    parser.add_argument('--retrieval_esm2_batch', type=int, default=64)
    parser.add_argument('--retrieval_mmseqs_bin', type=str, default='mmseqs')
    parser.add_argument('--retrieval_mmseqs_target_fasta', type=str, default='')
    parser.add_argument('--retrieval_mmseqs_query_fasta', type=str, default='')
    parser.add_argument('--retrieval_mmseqs_db_root', type=str, default='')
    parser.add_argument('--retrieval_mmseqs_result_tsv', type=str, default='')
    parser.add_argument('--retrieval_mmseqs_topk', type=int, default=256)
    parser.add_argument('--retrieval_mmseqs_min_fident', type=float, default=0.0)
    parser.add_argument('--retrieval_mmseqs_threads', type=int, default=8)
    parser.add_argument('--retrieval_mmseqs_min_seq_id', type=float, default=-1.0)
    parser.add_argument('--retrieval_mmseqs_sensitivity', type=float, default=-1.0)
    parser.add_argument('--retrieval_mmseqs_max_seqs', type=int, default=-1)
    parser.add_argument('--retrieval_mmseqs_evalue', type=float, default=-1.0) 
    parser.add_argument('--retrieval_mmseqs_verbose', type=int, default=0)
    # evalue 1e-4 1e-3 ...
    # Topk 取消 所有序列  检索范围 (Test 集)
    # mmseqs 检索的数据库 

    parser.add_argument('--relation_id', type=int, default=8)
    parser.add_argument('--rho', type=float, default=0.6)
    parser.add_argument('--inductive_text_mix', type=str, default='one_minus_rho',
                        choices=['one_minus_rho', 'text_only'])
    parser.add_argument('--inductive_pred_mode', type=str, default='embed',
                        choices=['embed', 'anchor_score'])
    parser.add_argument('--go_ancestor_path', type=str, default='')
    parser.add_argument('--hierarchy_post_mode', type=str, default='none', choices=['none', 'max'])
    parser.add_argument('--fusion_w_retrieval', type=float, default=0.0)
    parser.add_argument('--fusion_w_propagation', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cuda', action='store_true', default=True)
    parser.add_argument('--gamma', default=12.0, type=float)
    parser.add_argument('--zeta_2', type=float, default=0.5)
    parser.add_argument('--zeta_3', type=float, default=1.8)
    parser.add_argument('--hake_m', default=0.5, type=float)
    parser.add_argument('--hake_p', default=0.5, type=float)
    parser.add_argument('--distance_metric', default='cosine')
    parser.add_argument('--text_dist_constraint', default='true')
    parser.add_argument('-de', '--double_entity_embedding', action='store_true')
    parser.add_argument('-dr', '--double_relation_embedding', action='store_true')
    parser.add_argument('-tr', '--triple_relation_embedding', action='store_true')

    parser.add_argument('--nentity', type=int, default=0)
    parser.add_argument('--nrelation', type=int, default=0)
    
    ## debug
    parser.add_argument('--dump_anchors', action='store_true')
    parser.add_argument('--dump_anchors_topn', type=int, default=5)
    parser.add_argument('--dump_anchors_tsv', type=str, default='')
    parser.add_argument('--dump_anchors_max_queries', type=int, default=50)
    parser.add_argument('--refine_outer_tqdm', type=str, default='true', choices=['true', 'false'])
    parser.add_argument('--retrieval_two_stage_esm_meme', action='store_true',
                    help='Two-stage retrieval: ESM recall -> MEME rerank on ESM candidates')
    parser.add_argument('--metrics_style', type=str, default='notebook',
                        choices=['notebook', 'sklearn_micro'])
    parser.add_argument('--predict_only', action='store_true')
    parser.add_argument('--pred_output_dir', type=str, default='')
    parser.add_argument('--pred_output_prefix', type=str, default='')
    parser.add_argument('--pred_save_npz', action='store_true')
    parser.add_argument('--metrics_output_tsv', type=str, default='')
    parser.add_argument('--metrics_output_jsonl', type=str, default='')
    parser.add_argument('--compute_smin', action='store_true',
                        help='Compute Smin (minimum semantic distance) metric per namespace')
    parser.add_argument('--run_tag', type=str, default='')
    parser.add_argument('--predict_fasta', type=str, default='')
    parser.add_argument('--ppi_debug', action='store_true')
    parser.add_argument('--ppi_debug_n', type=int, default=5)
    parser.add_argument('--ppi_debug_delta_eps', type=float, default=1e-6)
    parser.add_argument('--pred_ensemble', type=str, default='none',
                        choices=[
                            'none',
                            'mmseqs_esm2_avg',
                            'mmseqs_esm2_logit',
                            'mmseqs_esm2_meme_avg',
                            'mmseqs_esm2_meme_logit',
                            'mmseqs_esm2_meme_logit_sum',
                            'mmseqs_esm2_meme_logit_mean',
                        ])
    parser.add_argument('--pred_ensemble_lambda', type=float, default=0.5)
    parser.add_argument('--pred_ensemble_w_mmseqs', type=float, default=0.3333333333)
    parser.add_argument('--pred_ensemble_w_esm2', type=float, default=0.3333333333)
    parser.add_argument('--pred_ensemble_w_meme', type=float, default=0.3333333333)
    parser.add_argument('--pred_ensemble_norm', type=str, default='none',
                        choices=['none', 'minmax'])

    parser.add_argument('--retrieval_meme_pred_train_dir', type=str, default='/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/meme')
    parser.add_argument('--retrieval_meme_pred_query_dir', type=str, default='/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/meme')
    parser.add_argument('--retrieval_meme_pred_topk', type=int, default=256)
    parser.add_argument('--retrieval_meme_pred_faiss_dir', type=str, default='/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/meme/faiss_cache')
    parser.add_argument('--retrieval_meme_pred_pca_dim', type=int, default=256)
    parser.add_argument('--retrieval_meme_pred_faiss_nlist', type=int, default=1024)
    parser.add_argument('--retrieval_meme_pred_faiss_m', type=int, default=32)
    parser.add_argument('--retrieval_meme_pred_faiss_nbits', type=int, default=8)
    parser.add_argument('--retrieval_meme_pred_faiss_nprobe', type=int, default=16)
    parser.add_argument('--retrieval_meme_pred_faiss_rebuild', action='store_true')

    return parser.parse_args()


def _strip_protein_prefix(name: str) -> str:
    if not isinstance(name, str):
        name = str(name)
    if name.startswith("Protein::"):
        return name.split("Protein::", 1)[1]
    return name


def _save_predictions(
    *,
    args,
    category: str,
    prot_names_included,
    go_ids_in_order,
    preds,
    labels=None,
):
    import json as _json

    out_dir = str(getattr(args, "pred_output_dir", "") or "").strip()
    if not out_dir:
        out_dir = os.path.join(os.getcwd(), "pred_outputs")
    os.makedirs(out_dir, exist_ok=True)

    prefix = str(getattr(args, "pred_output_prefix", "") or "").strip()
    if prefix:
        base = f"{prefix}_{args.split_key}_{category}"
    else:
        base = f"{args.split_key}_{category}"

    proteins_out = [_strip_protein_prefix(x) for x in (prot_names_included or [])]
    meta = {
        "split_key": getattr(args, "split_key", ""),
        "category": category,
        "n_proteins": int(len(proteins_out)),
        "n_go_terms": int(len(go_ids_in_order)),
        "inductive_pred_mode": getattr(args, "inductive_pred_mode", ""),
        "pred_ensemble": getattr(args, "pred_ensemble", ""),
    }

    with open(os.path.join(out_dir, f"{base}.proteins.json"), "w", encoding="utf-8") as f:
        _json.dump(proteins_out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, f"{base}.go_ids.json"), "w", encoding="utf-8") as f:
        _json.dump(list(go_ids_in_order), f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, f"{base}.meta.json"), "w", encoding="utf-8") as f:
        _json.dump(meta, f, ensure_ascii=False, indent=2)

    preds = np.asarray(preds, dtype=np.float32)
    save_dict = {"preds": preds}
    if labels is not None:
        save_dict["labels"] = np.asarray(labels, dtype=np.float32)
    if bool(getattr(args, "pred_save_npz", False)):
        np.savez_compressed(os.path.join(out_dir, f"{base}.preds.npz"), **save_dict)
    else:
        np.save(os.path.join(out_dir, f"{base}.preds.npy"), preds)
        if labels is not None:
            np.save(os.path.join(out_dir, f"{base}.labels.npy"), np.asarray(labels, dtype=np.float32))


def _append_metrics_record(args, category, metrics):
    out_path = str(getattr(args, "metrics_output_tsv", "") or "").strip()
    jsonl_path = str(getattr(args, "metrics_output_jsonl", "") or "").strip()
    if not out_path and not jsonl_path:
        return

    record = {
        "run_tag": str(getattr(args, "run_tag", "") or "").strip(),
        "split_key": str(getattr(args, "split_key", "") or "").strip(),
        "category": category,
        "model": str(getattr(args, "model", "") or "").strip(),
        "inductive_pred_mode": str(getattr(args, "inductive_pred_mode", "") or "").strip(),
        "pred_ensemble": str(getattr(args, "pred_ensemble", "") or "").strip(),
        "hierarchy_post_mode": str(getattr(args, "hierarchy_post_mode", "") or "").strip(),
        "fusion_w_retrieval": float(getattr(args, "fusion_w_retrieval", 0.0)),
        "fusion_w_propagation": float(getattr(args, "fusion_w_propagation", 0.0)),
        "fmax": float(metrics.get("fmax", 0.0)),
        "threshold": float(metrics.get("threshold", 0.0)),
        "auprc": float(metrics.get("auprc", 0.0)),
        "n_proteins": int(metrics.get("n_proteins", 0)),
        "n_go_terms": int(metrics.get("n_go_terms", 0)),
    }

    if out_path:
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        header = list(record.keys())
        write_header = (not os.path.exists(out_path)) or os.path.getsize(out_path) == 0
        with open(out_path, "a", encoding="utf-8") as f:
            if write_header:
                f.write("\t".join(header) + "\n")
            f.write("\t".join(str(record[key]) for key in header) + "\n")

    if jsonl_path:
        out_dir = os.path.dirname(jsonl_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def load_fasta_sequences(fasta_path):
    seqs = {}
    if not fasta_path or not os.path.exists(fasta_path):
        return seqs
    current_id = None
    current_chunks = []
    with open(fasta_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if current_id is not None:
                    seqs[current_id] = ''.join(current_chunks)
                header = line[1:].strip()
                tok = header.split()[0]
                if tok.startswith('Protein::'):
                    tok = tok.split('Protein::', 1)[1]
                current_id = tok
                current_chunks = []
            else:
                if current_id is None:
                    continue
                current_chunks.append(line)
    if current_id is not None:
        seqs[current_id] = ''.join(current_chunks)
    return seqs

def _write_fasta_subset(out_path, names, seq_map):
    written = 0
    with open(out_path, 'w', encoding='utf-8') as f:
        for name in names:
            seq = seq_map.get(name, None)
            if not seq:
                continue
            f.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i + 80] + "\n")
            written += 1
    return written

def _parse_mmseqs_tsv(tsv_path, allowed_target_eids, entity2id, topk, min_fident):
    by_query = {}
    if not tsv_path or not os.path.exists(tsv_path):
        return by_query
    allowed_target_eids = set(int(x) for x in allowed_target_eids)
    with open(tsv_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            q, t, bits_s, evalue_s, fident_s = parts[:5]
            try:
                bits = float(bits_s)
                fident = float(fident_s)
            except Exception:
                continue
            if fident < float(min_fident):
                continue
            t0 = t.split()[0]
            pid = None
            if t0 in entity2id:
                pid = entity2id[t0]
            elif f"Protein::{t0}" in entity2id:
                pid = entity2id[f"Protein::{t0}"]
            if pid is None:
                continue
            if pid not in allowed_target_eids:
                continue
            by_query.setdefault(q, []).append((pid, bits))
    normalized = {}
    for q, items in by_query.items():
        items.sort(key=lambda x: x[1], reverse=True)
        if int(topk) > 0:
            items = items[:int(topk)]
        if not items:
            continue
        scores = [s for _, s in items]
        s_max = max(scores)
        s_min = min(scores)
        denom = (s_max - s_min) + EPS
        q_scores = {}
        for pid, s in items:
            q_scores[int(pid)] = float((s - s_min) / denom)
        normalized[q] = q_scores
    return normalized


def _extend_anchor_pool(
    train_entity_ids,
    train_label_matrix,
    retrieval_gt_data,
    extra_split_keys,
    category,
    namespace_terms,
    entity2id,
    include_extra_labels,
):
    if not extra_split_keys:
        return train_entity_ids, train_label_matrix

    ns_go_list = namespace_terms.get(category, [])
    base_ids = train_entity_ids.tolist() if hasattr(train_entity_ids, "tolist") else list(train_entity_ids)
    if train_label_matrix is None:
        base_labels = np.zeros((len(base_ids), len(ns_go_list)), dtype=np.float32)
    else:
        base_labels = np.asarray(train_label_matrix, dtype=np.float32)

    id_set = set(int(x) for x in base_ids)
    out_ids = list(int(x) for x in base_ids)
    out_labels = [base_labels[i].copy() for i in range(base_labels.shape[0])]

    for split_key in extra_split_keys:
        split_key = str(split_key).strip()
        if not split_key:
            continue
        split_data = retrieval_gt_data.get(split_key, {})
        cat_data = split_data.get(category, {}) if isinstance(split_data, dict) else {}
        proteins_list = cat_data.get("proteins", []) if isinstance(cat_data, dict) else []
        annotations_list = cat_data.get("prop_annotations", []) if isinstance(cat_data, dict) else []
        if not proteins_list:
            continue

        for i, p_name in enumerate(proteins_list):
            pid = None
            if p_name in entity2id:
                pid = entity2id[p_name]
            elif f"Protein::{p_name}" in entity2id:
                pid = entity2id[f"Protein::{p_name}"]
            if pid is None:
                continue
            pid = int(pid)
            if pid in id_set:
                continue

            row = np.zeros(len(ns_go_list), dtype=np.float32)
            if include_extra_labels and i < len(annotations_list):
                annos = annotations_list[i]
                for ns_idx in annos:
                    if 0 <= int(ns_idx) < len(ns_go_list):
                        row[int(ns_idx)] = 1.0

            id_set.add(pid)
            out_ids.append(pid)
            out_labels.append(row)

    return np.asarray(out_ids, dtype=np.int64), np.asarray(out_labels, dtype=np.float32)

def _maybe_run_mmseqs_cached_search(args, query_fasta, target_fasta, out_tsv):
    if _mmseqs_cached_search_to_tsv is None:
        raise RuntimeError("mmseqs cached_search module not available")
    db_root = getattr(args, "retrieval_mmseqs_db_root", "")
    if not db_root:
        raise RuntimeError("retrieval_mmseqs_db_root is empty")
    params = {}
    if float(getattr(args, "retrieval_mmseqs_min_seq_id", -1.0)) >= 0:
        params["--min-seq-id"] = float(args.retrieval_mmseqs_min_seq_id)
    if float(getattr(args, "retrieval_mmseqs_sensitivity", -1.0)) > 0:
        params["-s"] = float(args.retrieval_mmseqs_sensitivity)
    if int(getattr(args, "retrieval_mmseqs_max_seqs", -1)) > 0:
        params["--max-seqs"] = int(args.retrieval_mmseqs_max_seqs)
    if float(getattr(args, "retrieval_mmseqs_evalue", -1.0)) > 0:
        params["-e"] = float(args.retrieval_mmseqs_evalue)
    threads = int(getattr(args, "retrieval_mmseqs_threads", 8))
    return _mmseqs_cached_search_to_tsv(
        db_root=db_root,
        target_fasta=target_fasta,
        query_fasta=query_fasta,
        mmseqs_bin=getattr(args, "retrieval_mmseqs_bin", "mmseqs"),
        threads=threads,
        search_params=params,
        mmseqs_verbose=(
            int(args.retrieval_mmseqs_verbose) if getattr(args, "retrieval_mmseqs_verbose", None) is not None else None
        ),
        format_output="query,target,bits,evalue,fident",
        out_tsv=out_tsv,
        force=False,
    )


def _format_mmseqs_result_tsv_arg(args, category):
    raw = str(getattr(args, "retrieval_mmseqs_result_tsv", "") or "").strip()
    if not raw:
        return ""
    split_key = str(getattr(args, "split_key", "") or "")
    return raw.replace("{category}", category).replace("{split_key}", split_key)


def _find_precomputed_mmseqs_result_tsv(args, category):
    candidates = []

    formatted = _format_mmseqs_result_tsv_arg(args, category)
    if formatted:
        candidates.append(formatted)

    db_root = str(getattr(args, "retrieval_mmseqs_db_root", "") or "").strip()
    split_key = str(getattr(args, "split_key", "") or "").strip()
    if db_root:
        tmp_dir = os.path.join(db_root, "tmp")
        candidates.extend([
            os.path.join(tmp_dir, f"v5_mmseqs_hits_{split_key}_{category}.tsv"),
            os.path.join(tmp_dir, f"mmseqs_hits_{split_key}_{category}.tsv"),
        ])

    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        if os.path.exists(path):
            return path
    return ""


def _has_mmseqs_precomputed_results(args):
    categories = (
        "biological_process",
        "molecular_function",
        "cellular_component",
    )
    return all(_find_precomputed_mmseqs_result_tsv(args, category) for category in categories)


def _load_meme_pack_for_category(args, category):
    if category == 'biological_process' and args.meme_pred_bp:
        return args.meme_pred_bp
    if category == 'molecular_function' and args.meme_pred_mf:
        return args.meme_pred_mf
    if category == 'cellular_component' and args.meme_pred_cc:
        return args.meme_pred_cc
    return ''

def _build_train_label_matrix(train_split, category, namespace_terms, entity2id):
    """
    返回:
      train_entity_ids: np.int64 [N_train_prot]
      train_label_matrix: np.float32 [N_train_prot, |namespace_go_list|]
    其中 label_matrix 的列索引对应 namespace_terms[category] 的顺序（你的 prop_annotations 是这个 namespace 内的 index）
    """
    if category not in train_split:
        return None, None

    cat_data = train_split[category]
    proteins_list = cat_data.get('proteins', [])
    annotations_list = cat_data.get('prop_annotations', [])
    namespace_go_list = namespace_terms.get(category, [])

    valid_entity_ids = []
    label_rows = []

    for prot_name, annos in zip(proteins_list, annotations_list):
        pid = None
        if prot_name in entity2id:
            pid = entity2id[prot_name]
        elif f"Protein::{prot_name}" in entity2id:
            pid = entity2id[f"Protein::{prot_name}"]

        if pid is None:
            continue

        row = np.zeros(len(namespace_go_list), dtype=np.float32)
        for ns_idx in annos:
            if 0 <= ns_idx < len(namespace_go_list):
                row[ns_idx] = 1.0

        valid_entity_ids.append(pid)
        label_rows.append(row)

    if not valid_entity_ids:
        return None, None

    label_matrix = np.stack(label_rows, axis=0)
    return np.asarray(valid_entity_ids, dtype=np.int64), label_matrix

def _project_inductive_text_embedding(raw_vec, entity_dim, mode):
    raw_vec = np.asarray(raw_vec, dtype=np.float32)
    if raw_vec.ndim != 1:
        raw_vec = raw_vec.reshape(-1)
    if mode == 'final':
        if raw_vec.shape[0] != entity_dim:
            if raw_vec.shape[0] >= entity_dim:
                return raw_vec[:entity_dim]
            pad = np.zeros((entity_dim - raw_vec.shape[0],), dtype=np.float32)
            return np.concatenate([raw_vec, pad], axis=0)
        return raw_vec

    if mode == 'single':
        if raw_vec.shape[0] == entity_dim:
            return raw_vec
        half_take = entity_dim // 2
        if raw_vec.shape[0] >= half_take:
            head = raw_vec[:half_take]
        else:
            pad = np.zeros((half_take - raw_vec.shape[0],), dtype=np.float32)
            head = np.concatenate([raw_vec, pad], axis=0)
        return np.concatenate([head, head], axis=0)

    if mode == 'concat':
        if raw_vec.shape[0] == entity_dim:
            return raw_vec
        half = raw_vec.shape[0] // 2
        a = raw_vec[:half]
        b = raw_vec[half:half * 2]
        take = entity_dim // 2
        if a.shape[0] < take:
            a = np.concatenate([a, np.zeros((take - a.shape[0],), dtype=np.float32)], axis=0)
        if b.shape[0] < take:
            b = np.concatenate([b, np.zeros((take - b.shape[0],), dtype=np.float32)], axis=0)
        return np.concatenate([a[:take], b[:take]], axis=0)

    if raw_vec.shape[0] == entity_dim:
        return raw_vec
    if raw_vec.shape[0] >= entity_dim * 2:
        return _project_inductive_text_embedding(raw_vec, entity_dim, 'concat')
    return _project_inductive_text_embedding(raw_vec, entity_dim, 'single')


def _get_protein_ids(entity2id):
    return sorted([eid for name, eid in entity2id.items() if name.startswith('Protein::') or name.startswith('Protein:')])


def _build_ppi_adjacency(triples, relation_id, id2entity):
    adjacency = {}
    for h, r, t in triples:
        if r != relation_id:
            continue
        if not id2entity.get(h, '').startswith('Protein::'):
            continue
        if not id2entity.get(t, '').startswith('Protein::'):
            continue
        adjacency.setdefault(h, set()).add(t)
        adjacency.setdefault(t, set()).add(h)
    return adjacency


def _ppi_debug_adjacency_stats(adjacency, all_protein_ids=None):
    nodes = list(adjacency.keys())
    n_nodes = len(nodes)
    degs = [len(adjacency.get(n, ())) for n in nodes]
    deg_gt0 = sum(1 for d in degs if d > 0)
    undirected_edges = int(sum(degs) // 2)
    ratio_in_all = None
    if all_protein_ids is not None and len(all_protein_ids) > 0:
        ratio_in_all = float(n_nodes) / float(len(all_protein_ids))
    return {
        "n_nodes": int(n_nodes),
        "undirected_edges": int(undirected_edges),
        "deg_gt0_ratio_in_adjacency": float(deg_gt0 / n_nodes) if n_nodes > 0 else 0.0,
        "nodes_ratio_in_all_proteins": ratio_in_all,
    }


def _ppi_debug_anchor_subgraph_stats(anchor_ids, adjacency):
    anchor_ids = [int(x) for x in anchor_ids]
    anchor_set = set(anchor_ids)
    degs = []
    edges = 0
    for u in anchor_ids:
        neigh = adjacency.get(u, set())
        du = 0
        for v in neigh:
            if v in anchor_set:
                du += 1
                if int(v) > int(u):
                    edges += 1
        degs.append(du)
    n = len(anchor_ids)
    deg_gt0 = sum(1 for d in degs if d > 0)
    avg_deg = float(sum(degs) / n) if n > 0 else 0.0
    return {
        "num_anchors": int(n),
        "num_edges_in_anchor_subgraph": int(edges),
        "num_anchors_with_degree_gt0": int(deg_gt0),
        "avg_degree_in_anchor_subgraph": float(avg_deg),
    }


def _propagate_anchor_struct(anchor_ids, struct_embs, adjacency, hops):
    anchor_set = set(anchor_ids)
    current = {aid: struct_embs[aid] for aid in anchor_ids}
    for _ in range(hops):
        next_state = {}
        for aid in anchor_ids:
            neigh = [nid for nid in adjacency.get(aid, set()) if nid in anchor_set]
            if neigh:
                neigh_embs = torch.stack([current[nid] for nid in neigh], dim=0)
                agg = torch.mean(neigh_embs, dim=0)
                next_state[aid] = (current[aid] + agg) / 2.0
            else:
                next_state[aid] = current[aid]
        current = next_state
    stacked = torch.stack([current[aid] for aid in anchor_ids], dim=0)
    return stacked


def _normalize_protein_token(name):
    if name is None:
        return None
    name = str(name)
    if name.startswith("Protein::"):
        name = name.split("Protein::", 1)[1]
    if name.startswith("Protein:"):
        name = name.split("Protein:", 1)[1]
    return name


def _load_esmc_name_to_row(protein_list_path):
    name_to_row = {}
    with open(protein_list_path, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            name = line.strip()
            if not name:
                continue
            name_to_row[name] = i
    return name_to_row


def _build_esmc_hits_for_queries(
    *,
    category,
    query_names,
    anchor_entity_ids,
    id2entity,
    esmc_features,
    esmc_name_to_row,
    topk,
    batch_size,
    device,
):
    hits = {}
    if not query_names or esmc_features is None or esmc_name_to_row is None:
        return hits

    anchor_rows = []
    anchor_eids = []
    for eid in anchor_entity_ids:
        base = _normalize_protein_token(id2entity.get(int(eid), ""))
        if not base:
            continue
        row = esmc_name_to_row.get(base, None)
        if row is None:
            continue
        anchor_rows.append(int(row))
        anchor_eids.append(int(eid))

    if not anchor_rows:
        return hits

    anchor_rows_t = torch.as_tensor(anchor_rows, dtype=torch.long, device="cpu")
    anchor_mat = esmc_features.index_select(0, anchor_rows_t).to(device=device, dtype=torch.float32, non_blocking=True)
    anchor_mat = F.normalize(anchor_mat, p=2, dim=1)

    q_rows = []
    q_names_ok = []
    for qn in query_names:
        qn0 = _normalize_protein_token(qn)
        row = esmc_name_to_row.get(qn0, None)
        if row is None:
            continue
        q_rows.append(int(row))
        q_names_ok.append(qn)

    if not q_rows:
        return hits

    q_rows_t = torch.as_tensor(q_rows, dtype=torch.long, device="cpu")
    q_mat_all = esmc_features.index_select(0, q_rows_t).to(device=device, dtype=torch.float32, non_blocking=True)
    q_mat_all = F.normalize(q_mat_all, p=2, dim=1)

    a_topk = int(min(int(topk), anchor_mat.size(0)))
    if a_topk <= 0:
        a_topk = int(anchor_mat.size(0))

    for start in range(0, q_mat_all.size(0), int(batch_size)):
        end = min(start + int(batch_size), q_mat_all.size(0))
        q_mat = q_mat_all[start:end]
        sims = torch.matmul(q_mat, anchor_mat.t())
        top_s, top_i = torch.topk(sims, k=a_topk, dim=1, largest=True)
        top_s = top_s.detach().cpu().numpy()
        top_i = top_i.detach().cpu().numpy()
        for bi in range(end - start):
            qname = q_names_ok[start + bi]
            out = {}
            for score, idx in zip(top_s[bi].tolist(), top_i[bi].tolist()):
                out[int(anchor_eids[int(idx)])] = float(score)
            hits[qname] = out

    return hits


def _build_esm2_hits_for_queries(
    *,
    category,
    query_names,
    anchor_entity_ids,
    id2entity,
    esm2_anchor_dict,
    esm2_query_dict,
    topk,
    batch_size,
    device,
):
    hits = {}
    if not query_names or esm2_anchor_dict is None or esm2_query_dict is None:
        return hits

    anchor_vecs = []
    anchor_eids = []
    for eid in anchor_entity_ids:
        base = _normalize_protein_token(id2entity.get(int(eid), ""))
        if not base:
            continue
        vec = esm2_anchor_dict.get(base, None)
        if vec is None:
            continue
        if not torch.is_tensor(vec):
            vec = torch.as_tensor(vec)
        anchor_vecs.append(vec.to(dtype=torch.float32).view(1, -1))
        anchor_eids.append(int(eid))

    if not anchor_vecs:
        return hits

    anchor_mat = torch.cat(anchor_vecs, dim=0).to(device=device, dtype=torch.float32, non_blocking=True)
    anchor_mat = F.normalize(anchor_mat, p=2, dim=1)

    q_vecs = []
    q_names_ok = []
    for qn in query_names:
        qn0 = _normalize_protein_token(qn)
        vec = esm2_query_dict.get(qn0, None)
        if vec is None:
            continue
        if not torch.is_tensor(vec):
            vec = torch.as_tensor(vec)
        q_vecs.append(vec.to(dtype=torch.float32).view(1, -1))
        q_names_ok.append(qn)

    if not q_vecs:
        return hits

    q_mat_all = torch.cat(q_vecs, dim=0).to(device=device, dtype=torch.float32, non_blocking=True)
    q_mat_all = F.normalize(q_mat_all, p=2, dim=1)

    a_topk = int(min(int(topk), anchor_mat.size(0)))
    if a_topk <= 0:
        a_topk = int(anchor_mat.size(0))

    for start in range(0, q_mat_all.size(0), int(batch_size)):
        end = min(start + int(batch_size), q_mat_all.size(0))
        q_mat = q_mat_all[start:end]
        sims = torch.matmul(q_mat, anchor_mat.t())
        top_s, top_i = torch.topk(sims, k=a_topk, dim=1, largest=True)
        top_s = top_s.detach().cpu().numpy()
        top_i = top_i.detach().cpu().numpy()
        for bi in range(end - start):
            qname = q_names_ok[start + bi]
            out = {}
            for score, idx in zip(top_s[bi].tolist(), top_i[bi].tolist()):
                out[int(anchor_eids[int(idx)])] = float(score)
            hits[qname] = out

    return hits


def _category_to_meme_prefix(category):
    if category == "biological_process":
        return "biological_process", "bp"
    if category == "molecular_function":
        return "molecular_function", "mf"
    if category == "cellular_component":
        return "cellular_component", "cc"
    return category, category


def _load_meme_query_pred_array(args, category, split_key):
    full, short = _category_to_meme_prefix(category)
    base = str(getattr(args, "retrieval_meme_pred_query_dir", "") or "").strip() or "/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/meme"
    if "ind_test" in str(split_key):
        path = os.path.join(base, f"{short}_ind_pred1.npy")
    else:
        path = os.path.join(base, f"{full}_ind_pred_valid.npy")
    if not os.path.exists(path):
        return None
    return np.load(path, mmap_mode="r")


def _load_meme_anchor_pred_arrays(args, category):
    full, _ = _category_to_meme_prefix(category)
    base = str(getattr(args, "retrieval_meme_pred_train_dir", "") or "").strip() or "/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/meme"
    train_path = os.path.join(base, f"{full}_ind_pred_train.npy")
    test_path = os.path.join(base, f"{full}_ind_pred_valid.npy")
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        return None, None
    train_arr = np.load(train_path, mmap_mode="r")
    test_arr = np.load(test_path, mmap_mode="r")
    return train_arr, test_arr


def _build_meme_faiss_index_for_category(
    *,
    args,
    category,
    anchor_ids,
    base_train_count,
    train_pred_arr,
    test_pred_arr,
):
    try:
        import faiss
    except Exception as exc:
        logging.warning("MEME/FAISS retrieval disabled (faiss import failed): %s", exc)
        return None, None, None

    cache_dir = str(getattr(args, "retrieval_meme_pred_faiss_dir", "") or "").strip()
    if not cache_dir:
        cache_dir = "/home/dataset-local/data_local/wengchuangchuang/LLaGO_MMseq2/meme/faiss_cache"
    os.makedirs(cache_dir, exist_ok=True)

    pca_dim = int(getattr(args, "retrieval_meme_pred_pca_dim", 256))
    nlist = int(getattr(args, "retrieval_meme_pred_faiss_nlist", 1024))
    m = int(getattr(args, "retrieval_meme_pred_faiss_m", 32))
    nbits = int(getattr(args, "retrieval_meme_pred_faiss_nbits", 8))
    nprobe = int(getattr(args, "retrieval_meme_pred_faiss_nprobe", 16))

    d_in = int(train_pred_arr.shape[-1])
    d_out = int(min(pca_dim, d_in))
    index_path = os.path.join(cache_dir, f"meme_pred_{category}_pca{d_out}_ivfpq_nlist{nlist}_m{m}_nb{nbits}.index")
    meta_path = index_path + ".meta.npy"
    pca_path = index_path + ".pca"

    if os.path.exists(index_path) and os.path.exists(meta_path) and os.path.exists(pca_path) and not bool(getattr(args, "retrieval_meme_pred_faiss_rebuild", False)):
        index = faiss.read_index(index_path)
        index.nprobe = nprobe
        eids = np.load(meta_path, allow_pickle=True)
        pca = faiss.read_VectorTransform(pca_path)
        return index, eids, pca

    total = int(len(anchor_ids))
    if total <= 0:
        return None, None, None

    train_mat = train_pred_arr[1]
    test_mat = test_pred_arr[1] if test_pred_arr is not None else None

    sample_n = int(min(20000, total))
    sample = np.empty((sample_n, d_in), dtype=np.float32)
    take_train = min(sample_n, int(base_train_count))
    sample[:take_train] = train_mat[:take_train].astype(np.float32, copy=False)
    if sample_n > take_train and test_mat is not None:
        rest = sample_n - take_train
        sample[take_train:sample_n] = test_mat[:rest].astype(np.float32, copy=False)

    pca = faiss.PCAMatrix(d_in, d_out, eigen_power=-0.5)
    quantizer = faiss.IndexFlatIP(d_out)
    index = faiss.IndexIVFPQ(quantizer, d_out, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
    pca.train(sample.astype(np.float32, copy=False))
    sample_p = pca.apply_py(sample.astype(np.float32, copy=False))
    faiss.normalize_L2(sample_p)
    index.train(sample_p)

    batch = 512
    eids = np.asarray([int(x) for x in anchor_ids], dtype=np.int64)

    for start in range(0, total, batch):
        end = min(start + batch, total)
        n = end - start
        xb = np.empty((n, d_in), dtype=np.float32)
        if start < base_train_count:
            t_end = min(end, base_train_count)
            xb[: t_end - start] = train_mat[start:t_end].astype(np.float32, copy=False)
            if t_end < end and test_mat is not None:
                xb[t_end - start : n] = test_mat[0 : end - t_end].astype(np.float32, copy=False)
        else:
            if test_mat is not None:
                xb[:] = test_mat[start - base_train_count : end - base_train_count].astype(np.float32, copy=False)
            else:
                continue
        xb_p = pca.apply_py(xb.astype(np.float32, copy=False))
        faiss.normalize_L2(xb_p)
        index.add(xb_p)

    index.nprobe = nprobe
    faiss.write_index(index, index_path)
    np.save(meta_path, eids, allow_pickle=True)
    faiss.write_VectorTransform(pca, pca_path)
    return index, eids, pca


def score_query_vs_all_go(head_emb, relation_emb, tail_embs, model, chunk_size=4096):
    scores = []
    bsz = head_emb.size(0)
    relation = relation_emb.view(1, 1, -1).expand(bsz, 1, -1)
    for start in range(0, tail_embs.size(0), chunk_size):
        end = min(start + chunk_size, tail_embs.size(0))
        tail = tail_embs[start:end].unsqueeze(0).expand(bsz, -1, -1)
        head = head_emb.unsqueeze(1).expand(bsz, tail.size(1), -1)
        score = model.score_func(head, relation, tail, mode='single')
        scores.append(score)
    return torch.cat(scores, dim=1)


def _aggregate_anchor_go_probs(anchor_ids, anchor_weights, all_entity_embs, relation_emb, target_go_embs, model):
    anchor_ids_t = torch.as_tensor([int(x) for x in anchor_ids], device=target_go_embs.device, dtype=torch.long)
    anchor_embs = all_entity_embs[anchor_ids_t]
    logits = score_query_vs_all_go(anchor_embs, relation_emb.squeeze(0), target_go_embs, model)
    #probs = torch.sigmoid(logits)
    probs = logits
    w = anchor_weights.view(-1, 1).to(device=probs.device, dtype=probs.dtype)
    out = torch.sum(probs * w, dim=0)
    out = torch.sigmoid(out)
    return out


def _compute_combined_from_anchors(anchors, text_vec, struct_embs, adjacency, hops, rho, alpha, inductive_text_mix):
    if not anchors:
        return text_vec
    anchor_ids = [a["entity_id"] for a in anchors]
    anchor_weights = torch.tensor([a["weight"] for a in anchors], device=text_vec.device, dtype=struct_embs.dtype)
    anchor_struct = _propagate_anchor_struct(anchor_ids, struct_embs, adjacency, hops)
    struct_hat = torch.sum(anchor_struct * anchor_weights.unsqueeze(-1), dim=0)
    if inductive_text_mix == "text_only":
        return text_vec
    return rho * (float(alpha) * struct_hat) + (1.0 - rho) * text_vec


def _build_hierarchy_index(namespace_go_list):
    go_to_idx = {go_id: idx for idx, go_id in enumerate(namespace_go_list)}
    parent_pairs = []
    return go_to_idx, parent_pairs


def _apply_hierarchy_correction(preds, namespace_go_list, ancestor_closure, mode="none"):
    if mode == "none" or preds.size == 0 or not ancestor_closure:
        return preds
    corrected = preds.copy()
    go_to_idx, _ = _build_hierarchy_index(namespace_go_list)
    for child_go, ancestors in ancestor_closure.items():
        child_idx = go_to_idx.get(child_go)
        if child_idx is None:
            continue
        for parent_go in ancestors:
            parent_idx = go_to_idx.get(parent_go)
            if parent_idx is None:
                continue
            corrected[:, parent_idx] = np.maximum(corrected[:, parent_idx], corrected[:, child_idx])
    return corrected


def _fuse_prediction_sources(model_probs, retrieval_probs=None, propagated_probs=None, args=None):
    out = np.asarray(model_probs, dtype=np.float32)
    if retrieval_probs is not None:
        out = out + float(getattr(args, "fusion_w_retrieval", 0.0)) * np.asarray(retrieval_probs, dtype=np.float32)
    if propagated_probs is not None:
        out = out + float(getattr(args, "fusion_w_propagation", 0.0)) * np.asarray(propagated_probs, dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def calculate_fmax_sklearn_micro(preds, labels):
    n = 100
    fmax_score = 0.0
    best_thresh = 0.0

    idx = np.where(labels.sum(1) != 0)[0]
    if len(idx) != len(labels):
        labels = labels[idx]
        preds = preds[idx]

    if len(labels) == 0:
        return 0.0, 0.0, 0.0

    for t in range(n + 1):
        threshold = t / n
        preds_bin = (preds > threshold).astype(int)

        tp = (preds_bin * labels).sum(axis=1)
        tp_fp = preds_bin.sum(axis=1)
        tp_fn = labels.sum(axis=1)

        with np.errstate(divide='ignore', invalid='ignore'):
            precision = np.divide(tp, tp_fp)
            precision[tp_fp == 0] = 0.0
            avg_precision = np.mean(precision)

            recall = np.divide(tp, tp_fn)
            avg_recall = np.mean(recall)

        denom = avg_precision + avg_recall
        if denom == 0:
            score = 0.0
        else:
            score = 2 * avg_precision * avg_recall / denom

        if score > fmax_score:
            fmax_score = score
            best_thresh = threshold

    precision_micro, recall_micro, _ = precision_recall_curve(labels.ravel(), preds.ravel())
    auprc = auc(recall_micro, precision_micro)
    return fmax_score, best_thresh, auprc


def calculate_fmax_notebook_style(preds, labels, n=100):
    preds = np.asarray(preds)
    labels = np.asarray(labels)

    idx = np.where(labels.sum(1) != 0)
    labels = labels[idx]
    preds = preds[idx]

    if len(labels) == 0:
        return 0.0, 0.0, 0.0

    fmax_value = 0.0
    max_thres = 0.0

    pr = []
    rc = []
    for t in range(int(n) + 1):
        threshold = t / float(n)
        preds_label = (preds > threshold).astype(np.int32)

        tp = (preds_label * labels).sum(1)
        tp_fp = preds_label.sum(1)
        tp_fn = labels.sum(1)

        idx = np.where(tp_fp != 0)
        tp_fp_nonzero = tp_fp[idx]
        precision = (tp[idx] / tp_fp_nonzero if tp_fp_nonzero.shape[0] != 0 else np.array([0.0])).mean()

        idx = np.where(tp_fn != 0)
        tp_fn_nonzero = tp_fn[idx]
        recall = (tp[idx] / tp_fn_nonzero if tp_fn_nonzero.shape[0] != 0 else np.array([0.0])).mean()

        denom = precision + recall
        if denom == 0.0:
            denom = 1.0
        score = 2 * precision * recall / denom

        if score > fmax_value:
            fmax_value = float(score)
            max_thres = float(threshold)

        if t == 0:
            pr.append(0.0)
        elif t < n:
            pr.append(float(precision))

        if t == n:
            rc.append(0.0)
            pr.append(1.0)
        elif pr[-1] <= 0:
            rc.append(1.0)
        else:
            rc.append(float(recall))

    pr = np.asarray(pr, dtype=np.float64)
    rc = np.asarray(rc, dtype=np.float64)
    index = np.argsort(rc)
    _trapz = getattr(np, "trapz", None)
    if _trapz is None:
        _trapz = getattr(np, "trapezoid")
    auprc_value = float(_trapz(pr[index], rc[index]))

    return fmax_value, max_thres, auprc_value


def run_evaluation(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device('cuda' if args.cuda and torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    entities_path = os.path.join(args.data_path, 'entities.dict')
    if not os.path.exists(entities_path):
        entities_path = os.path.join(os.path.dirname(args.data_path.rstrip('/')), 'entities.dict')

    entity2id = {}
    with open(entities_path) as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                entity2id[parts[1]] = int(parts[0])
    args.nentity = len(entity2id)
    id2entity = {v: k for k, v in entity2id.items()}

    relations_path = os.path.join(args.data_path, 'relations.dict')
    if not os.path.exists(relations_path):
        relations_path = os.path.join(os.path.dirname(args.data_path.rstrip('/')), 'relations.dict')
    relation2id = {}
    if os.path.exists(relations_path):
        with open(relations_path) as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    relation2id[parts[1]] = int(parts[0])

    logging.info(f"Loading Ground Truth from {args.dataset_pkl}")
    gt_data = load_pickle(args.dataset_pkl)
    logging.info(f"Loading Namespace Terms from {args.namespace_pkl}")
    namespace_terms = load_pickle(args.namespace_pkl)
    go_ancestor_path = str(getattr(args, "go_ancestor_path", "") or "").strip()
    go_ancestor_map = {}
    if not go_ancestor_path:
        candidate = os.path.join(args.data_path, "go_ancestor_closure.json")
        if os.path.exists(candidate):
            go_ancestor_path = candidate
    if go_ancestor_path and os.path.exists(go_ancestor_path):
        with open(go_ancestor_path, 'r', encoding='utf-8') as f:
            go_ancestor_map = json.load(f)
        logging.info("Loaded GO ancestor closure: %s", go_ancestor_path)

    if args.split_key not in gt_data:
        if str(getattr(args, "predict_fasta", "") or "").strip():
            split_data = {}
        else:
            logging.error(f"Split '{args.split_key}' not found in pickle file. Available: {list(gt_data.keys())}")
            return
    else:
        split_data = gt_data[args.split_key]
        if not isinstance(split_data, dict):
            logging.error(f"Split '{args.split_key}' is not a dict.")
            return
    retrieval_gt_data = gt_data
    if getattr(args, "retrieval_anchor_dataset_pkl", ""):
        if os.path.exists(args.retrieval_anchor_dataset_pkl):
            retrieval_gt_data = load_pickle(args.retrieval_anchor_dataset_pkl)
        else:
            logging.warning("retrieval_anchor_dataset_pkl not found: %s", args.retrieval_anchor_dataset_pkl)

    checkpoint_path = os.path.join(args.init_checkpoint, 'checkpoints')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict']
    new_state_dict = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}

    if relation2id:
        args.nrelation = len(relation2id)
    elif 'relation_embedding' in new_state_dict:
        args.nrelation = new_state_dict['relation_embedding'].size(0)
    else:
        args.nrelation = 1

    entity_text_embeddings = read_entity_initial_embedding(args)
    kge_model = UniHPG(
        base_model=args.model, nentity=args.nentity, nrelation=args.nrelation,
        hidden_dim=args.hidden_dim, gamma=args.gamma,
        double_entity_embedding=args.double_entity_embedding,
        double_relation_embedding=args.double_relation_embedding,
        triple_relation_embedding=args.triple_relation_embedding,
        entity_text_embeddings=entity_text_embeddings,
        rho=args.rho, zeta_2=args.zeta_2, zeta_3=args.zeta_3,
        hake_m=args.hake_m, hake_p=args.hake_p,
        distance_metric=args.distance_metric, text_dist_constraint=args.text_dist_constraint,
    )

    if 'relation_embedding' in new_state_dict:
        ckpt_nrel = new_state_dict['relation_embedding'].size(0)
        if ckpt_nrel != args.nrelation:
            kge_model.relation_embedding = torch.nn.Parameter(torch.zeros(ckpt_nrel, kge_model.relation_dim))
            kge_model.nrelation = ckpt_nrel

    kge_model.load_state_dict(new_state_dict, strict=False)
    kge_model.to(device).eval()
    for p in kge_model.parameters():
        p.requires_grad = False

    with torch.no_grad():
        all_entity_embs = kge_model.get_entity_embedding().detach()
        relation_emb = kge_model.relation_embedding[args.relation_id].detach().unsqueeze(0)
        struct_embs = kge_model.entity_embedding_init.detach()
        text_embs = kge_model.entity_text_embeddings_buffer.detach()

    inductive_embeddings = None
    inductive_index = None
    if args.inductive_embeddings_npy and args.inductive_index_json:
        if os.path.exists(args.inductive_embeddings_npy) and os.path.exists(args.inductive_index_json):
            import json as _json
            inductive_embeddings = np.load(args.inductive_embeddings_npy)
            with open(args.inductive_index_json, 'r') as f:
                inductive_index = _json.load(f)
            logging.info(f"Loaded inductive embeddings: {args.inductive_embeddings_npy} shape={inductive_embeddings.shape}")
            logging.info(f"Loaded inductive index: {args.inductive_index_json} size={len(inductive_index)}")
        else:
            logging.warning("Inductive embedding files not found; inductive proteins outside KG will be skipped.")

    protein_ids = _get_protein_ids(entity2id)
    protein_ids_t = torch.as_tensor(protein_ids, device=device)

    train_file = os.path.join(args.data_path, 'train.tsv')
    if not os.path.exists(train_file):
        train_file = os.path.join(args.data_path, 'train.txt')
    triples = None
    if relation2id and os.path.exists(train_file):
        triples = read_triple(train_file, entity2id, relation2id)
    #修改 ppi_relation_id = relation2id.get('interacts_with') if relation2id else None 2026 1.31
    #ppi_relation_id = relation2id.get('interacts_with') if relation2id else None
    ppi_relation_id = relation2id.get('STRING::interacts::Protein:Protein') if relation2id else None
    adjacency = _build_ppi_adjacency(triples or [], ppi_relation_id or args.relation_id, id2entity)
    if getattr(args, "ppi_debug", False):
        stats = _ppi_debug_adjacency_stats(adjacency, all_protein_ids=protein_ids)
        print(
            "[PPI-DEBUG][adjacency] "
            f"nodes={stats['n_nodes']}, undirected_edges={stats['undirected_edges']}, "
            f"deg>0_ratio_in_adjacency={stats['deg_gt0_ratio_in_adjacency']:.4f}, "
            f"nodes_ratio_in_all_proteins={(stats['nodes_ratio_in_all_proteins'] if stats['nodes_ratio_in_all_proteins'] is not None else 'NA')}"
        )
        if stats["undirected_edges"] <= 0 or stats["n_nodes"] <= 0:
            print("[PPI-DEBUG][adjacency][WARNING] adjacency seems empty; check ppi_relation_id / relations.dict mapping.")
        if stats["nodes_ratio_in_all_proteins"] is not None and stats["nodes_ratio_in_all_proteins"] < 0.01:
            print("[PPI-DEBUG][adjacency][WARNING] adjacency covers <1% proteins; check relation_id selection.")
    categories = ['biological_process', 'molecular_function', 'cellular_component']
    rho = float(getattr(kge_model, 'rho', args.rho))

    predict_names = None
    predict_fa = str(getattr(args, "predict_fasta", "") or "").strip()
    if predict_fa:
        seqs = load_fasta_sequences(predict_fa)
        if not seqs:
            raise FileNotFoundError(f"Empty or missing FASTA: {predict_fa}")
        predict_names = list(seqs.keys())

    meme_preds_by_category = {}
    if args.retrieval_use_meme:
        for category in categories:
            meme_path = _load_meme_pack_for_category(args, category)
            if not meme_path:
                continue
            pack = np.load(meme_path, allow_pickle=True)
            if pack.ndim == 3 and pack.shape[0] == 2:
                meme_preds_by_category[category] = pack[1]

    esm_index = None
    esm_id_map = None
    esm_query_embs_by_category = {}
    esm_query_index_by_category = {}
    if args.retrieval_use_esm and args.retrieval_esm_index and args.retrieval_esm_id_map:
        try:
            import faiss
            esm_index = faiss.read_index(args.retrieval_esm_index)
            esm_id_map = np.load(args.retrieval_esm_id_map, allow_pickle=True)
            if args.retrieval_esm_query_npy and args.retrieval_esm_query_index_json:
                import json as _json
                esm_query_embs = np.load(args.retrieval_esm_query_npy)
                with open(args.retrieval_esm_query_index_json, 'r') as f:
                    esm_query_index = _json.load(f)
                for category in categories:
                    esm_query_embs_by_category[category] = esm_query_embs
                    esm_query_index_by_category[category] = esm_query_index
        except Exception as exc:
            logging.warning("ESM/FAISS retrieval disabled: %s", exc)
            esm_index = None
            esm_id_map = None

    mmseqs_hits_by_category = {}
    esmc_features = None
    esmc_name_to_row = None
    esmc_hits_by_category = {}
    esm2_anchor_dict = None
    esm2_query_dict = None
    esm2_hits_by_category = {}
    args._esm2_hits_by_category = esm2_hits_by_category
    meme_pred_faiss_by_category = {}
    meme_pred_faiss_eids_by_category = {}
    meme_pred_faiss_pca_by_category = {}
    args._meme_pred_faiss_by_category = meme_pred_faiss_by_category
    args._meme_pred_faiss_eids_by_category = meme_pred_faiss_eids_by_category
    args._meme_pred_faiss_pca_by_category = meme_pred_faiss_pca_by_category
    if getattr(args, "retrieval_use_mmseqs", False):
        if not getattr(args, "retrieval_mmseqs_db_root", ""):
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            args.retrieval_mmseqs_db_root = os.path.join(repo_root, "mmseqs")
        if not getattr(args, "retrieval_mmseqs_target_fasta", ""):
            base_dir = os.path.dirname(args.dataset_pkl)
            guess = os.path.join(base_dir, "train_data.fasta")
            if os.path.exists(guess):
                args.retrieval_mmseqs_target_fasta = guess
        if not getattr(args, "retrieval_mmseqs_query_fasta", ""):
            base_dir = os.path.dirname(args.dataset_pkl)
            if "ind" in str(args.split_key):
                guess = os.path.join(base_dir, "ind_test_data.fasta")
            else:
                guess = os.path.join(base_dir, "test_data.fasta")
            if os.path.exists(guess):
                args.retrieval_mmseqs_query_fasta = guess

        if not args.retrieval_mmseqs_target_fasta or not os.path.exists(args.retrieval_mmseqs_target_fasta):
            logging.warning("MMseqs retrieval disabled (target fasta missing): %s", getattr(args, "retrieval_mmseqs_target_fasta", ""))
            args.retrieval_use_mmseqs = False
        elif not args.retrieval_mmseqs_query_fasta or not os.path.exists(args.retrieval_mmseqs_query_fasta):
            logging.warning("MMseqs retrieval disabled (query fasta missing): %s", getattr(args, "retrieval_mmseqs_query_fasta", ""))
            args.retrieval_use_mmseqs = False
        elif _mmseqs_cached_search_to_tsv is None and not _has_mmseqs_precomputed_results(args):
            logging.warning("MMseqs cached search not available; provide retrieval_mmseqs_result_tsv or ensure mmseqs module importable.")
            args.retrieval_use_mmseqs = False

    if getattr(args, "retrieval_use_esmc", False):
        if not getattr(args, "retrieval_esmc_features_pt", ""):
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            guess = os.path.join(repo_root, "data", "GOdata", "data", "esmc_600m_features.pt")
            if os.path.exists(guess):
                args.retrieval_esmc_features_pt = guess
        if not getattr(args, "retrieval_esmc_protein_list", ""):
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            guess = os.path.join(repo_root, "data", "GOdata", "data", "protein_list.txt")
            if os.path.exists(guess):
                args.retrieval_esmc_protein_list = guess

        if not args.retrieval_esmc_features_pt or not os.path.exists(args.retrieval_esmc_features_pt):
            logging.warning("ESMC retrieval disabled (features pt missing): %s", getattr(args, "retrieval_esmc_features_pt", ""))
            args.retrieval_use_esmc = False
        elif not args.retrieval_esmc_protein_list or not os.path.exists(args.retrieval_esmc_protein_list):
            logging.warning("ESMC retrieval disabled (protein_list missing): %s", getattr(args, "retrieval_esmc_protein_list", ""))
            args.retrieval_use_esmc = False
        else:
            try:
                esmc_features = torch.load(args.retrieval_esmc_features_pt, map_location="cpu")
                if not torch.is_tensor(esmc_features) or esmc_features.ndim != 2:
                    raise RuntimeError("esmc_features must be a 2D torch.Tensor")
                esmc_name_to_row = _load_esmc_name_to_row(args.retrieval_esmc_protein_list)
                if len(esmc_name_to_row) != int(esmc_features.size(0)):
                    logging.warning(
                        "ESMC protein_list length (%d) != features rows (%d); continue",
                        len(esmc_name_to_row),
                        int(esmc_features.size(0)),
                    )
            except Exception as exc:
                logging.warning("ESMC retrieval disabled (load failed): %s", exc)
                args.retrieval_use_esmc = False

    if getattr(args, "retrieval_use_esm2", False):
        if not getattr(args, "retrieval_esm2_train_pt", ""):
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            guess = os.path.join(repo_root, "outputs", "projector", "esm_embeddings", "esm_embeddings_train.pt")
            if os.path.exists(guess):
                args.retrieval_esm2_train_pt = guess
        if not getattr(args, "retrieval_esm2_query_pt", ""):
            repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            guess = os.path.join(repo_root, "outputs", "projector", "esm_embeddings", f"esm_embeddings_{args.split_key}.pt")
            if os.path.exists(guess):
                args.retrieval_esm2_query_pt = guess

        if not args.retrieval_esm2_train_pt or not os.path.exists(args.retrieval_esm2_train_pt):
            logging.warning("ESM2 retrieval disabled (train pt missing): %s", getattr(args, "retrieval_esm2_train_pt", ""))
            args.retrieval_use_esm2 = False
        elif not args.retrieval_esm2_query_pt or not os.path.exists(args.retrieval_esm2_query_pt):
            logging.warning("ESM2 retrieval disabled (query pt missing): %s", getattr(args, "retrieval_esm2_query_pt", ""))
            args.retrieval_use_esm2 = False
        else:
            try:
                esm2_anchor_dict = torch.load(args.retrieval_esm2_train_pt, map_location="cpu")
                esm2_query_dict = torch.load(args.retrieval_esm2_query_pt, map_location="cpu")
                if not isinstance(esm2_anchor_dict, dict) or not isinstance(esm2_query_dict, dict):
                    raise RuntimeError("esm2_train_pt / esm2_query_pt must be dict[str, embedding]")
            except Exception as exc:
                logging.warning("ESM2 retrieval disabled (load failed): %s", exc)
                args.retrieval_use_esm2 = False

    for category in categories:
        if predict_names is None and category not in split_data:
            continue

        logging.info(f"\nEvaluating Category: {category}")
        if predict_names is not None:
            proteins_list = list(predict_names)
            annotations_list = [[] for _ in range(len(proteins_list))]
        else:
            cat_data = split_data[category]
            proteins_list = cat_data['proteins']
            annotations_list = cat_data['prop_annotations']

        namespace_go_list = namespace_terms.get(category, [])
        go_str_to_kg_id = {}
        for name, eid in entity2id.items():
            if "GO::GO:" in name:
                go_str = name.split("GO::")[1]
                go_str_to_kg_id[go_str] = eid
            elif name.startswith("GO:"):
                go_str_to_kg_id[name] = eid
        target_kg_go_ids = []
        target_ns_indices = []
        for i, go_str in enumerate(namespace_go_list):
            if go_str in go_str_to_kg_id:
                target_kg_go_ids.append(go_str_to_kg_id[go_str]) # bp len(namespace_go_list) 21312
                target_ns_indices.append(i)
        if not target_kg_go_ids:
            logging.warning("  No GO terms found in KG for this namespace. Skipping.")
            continue

        target_go_embs = all_entity_embs[torch.LongTensor(target_kg_go_ids).to(device)]

        train_entity_ids, train_label_matrix = _build_train_label_matrix(
            retrieval_gt_data.get('train', {}), category, namespace_terms, entity2id
        )

        if train_entity_ids is None:
            train_entity_ids = np.asarray(protein_ids, dtype=np.int64)
            train_label_matrix = np.zeros((len(train_entity_ids), len(namespace_go_list)), dtype=np.float32)
        base_train_count = int(len(train_entity_ids))
        extra_splits_raw = str(getattr(args, "retrieval_anchor_extra_splits", "") or "").strip()
        if extra_splits_raw:
            extra_split_keys = [s.strip() for s in extra_splits_raw.split(",") if s.strip()]
            train_entity_ids, train_label_matrix = _extend_anchor_pool(
                train_entity_ids,
                train_label_matrix,
                retrieval_gt_data,
                extra_split_keys,
                category,
                namespace_terms,
                entity2id,
                bool(getattr(args, "retrieval_anchor_extra_use_labels", False)),
            )

        anchor_text = text_embs[torch.as_tensor(train_entity_ids, device=device)]
        anchor_text = F.normalize(anchor_text, p=2, dim=1)
        anchor_names = [id2entity.get(pid, str(pid)) for pid in train_entity_ids]

        pred_mode = str(getattr(args, "pred_ensemble", "none"))
        need_meme_pred = bool(getattr(args, "retrieval_use_meme_pred", False)) or pred_mode in ("mmseqs_esm2_meme_avg", "mmseqs_esm2_meme_logit")
        meme_query_arr = None
        if need_meme_pred:
            meme_query_arr = _load_meme_query_pred_array(args, category, args.split_key)
            meme_train_arr, meme_test_arr = _load_meme_anchor_pred_arrays(args, category)
            if meme_query_arr is None or meme_train_arr is None or meme_test_arr is None:
                logging.warning("MEME pred retrieval disabled (missing npy under meme dir).")
            else:
                try:
                    index, eids, pca = _build_meme_faiss_index_for_category(
                        args=args,
                        category=category,
                        anchor_ids=(train_entity_ids.tolist() if hasattr(train_entity_ids, "tolist") else list(train_entity_ids)),
                        base_train_count=base_train_count,
                        train_pred_arr=meme_train_arr,
                        test_pred_arr=meme_test_arr,
                    )
                    if index is not None and eids is not None and pca is not None:
                        meme_pred_faiss_by_category[category] = index
                        meme_pred_faiss_eids_by_category[category] = eids
                        meme_pred_faiss_pca_by_category[category] = pca
                except Exception as exc:
                    logging.warning("MEME pred retrieval disabled (build faiss failed): %s", exc)
        
        #step 2                   
        retrieval = AnchorRetrieval(
            args,
            id2entity,  
            train_entity_ids,
            train_label_matrix,
            anchor_text,
            anchor_names,
            meme_preds_by_category,
            esm_index,
            esm_id_map,
            esm_query_embs_by_category,
            esm_query_index_by_category,
            mmseqs_hits_by_category,
            esmc_hits_by_category,
        )

        valid_indices = []
        prot_names_included = []
        prot_embs_list = []
        inductive_positions = []
        inductive_text_vecs = []
        inductive_go_probs = {}
        prot_embs_list_mm = None
        prot_embs_list_e2 = None
        prot_embs_list_me = None
        inductive_go_probs_mm = None
        inductive_go_probs_e2 = None
        inductive_go_probs_me = None
        missing = 0
        missing_inductive = 0

        for i, p_name in enumerate(proteins_list): # ind_test protein 1800
            pid = None
            if p_name in entity2id:
                pid = entity2id[p_name]
            elif f"Protein::{p_name}" in entity2id:
                pid = entity2id[f"Protein::{p_name}"]

            if pid is not None:
                valid_indices.append(i)
                prot_names_included.append(id2entity.get(pid, f"Protein::{p_name}"))
                prot_embs_list.append(all_entity_embs[pid])
                continue

            text_vec = None
            if inductive_embeddings is not None and inductive_index is not None:
                if p_name in inductive_index:
                    row = inductive_index[p_name]
                    if 0 <= row < len(inductive_embeddings):
                        raw_vec = inductive_embeddings[row]
                        text_vec = _project_inductive_text_embedding(raw_vec, kge_model.entity_dim, 'concat')
                        text_vec = torch.from_numpy(text_vec).to(device=device, dtype=all_entity_embs.dtype)

            if text_vec is None:
                # If no text embedding provided, check if we can proceed with retrieval (e.g. mmseqs)
                # We use a zero vector as placeholder for text embedding
                if getattr(args, "retrieval_use_mmseqs", False) or getattr(args, "retrieval_use_esm", False):
                     text_vec = torch.zeros(kge_model.entity_dim, device=device, dtype=all_entity_embs.dtype)
                else:
                    missing += 1
                    missing_inductive += 1
                    continue

            valid_indices.append(i)
            prot_names_included.append(p_name)
            prot_embs_list.append(None)
            inductive_positions.append(len(prot_embs_list) - 1)
            inductive_text_vecs.append(text_vec)
        if getattr(args, "retrieval_use_mmseqs", False) and inductive_positions:
            query_names = [prot_names_included[pos] for pos in inductive_positions]
            query_seq_map = load_fasta_sequences(args.retrieval_mmseqs_query_fasta)
            tmp_dir = os.path.join(args.retrieval_mmseqs_db_root, "tmp")
            os.makedirs(tmp_dir, exist_ok=True)
            query_subset_fa = os.path.join(tmp_dir, f"mmseqs_queries_{args.split_key}_{category}.fasta")
            written = _write_fasta_subset(query_subset_fa, query_names, query_seq_map)
            if written <= 0:
                logging.warning("MMseqs queries not found in fasta for category=%s; disabled", category)
            else:
                precomputed_out_tsv = _find_precomputed_mmseqs_result_tsv(args, category)
                out_tsv = _format_mmseqs_result_tsv_arg(args, category)
                if precomputed_out_tsv:
                    out_tsv_use = precomputed_out_tsv
                else:
                    if str(getattr(args, "predict_fasta", "") or "").strip():
                        out_tsv_use = ""
                    else:
                        out_tsv_use = os.path.join(args.retrieval_mmseqs_db_root, "tmp", f"mmseqs_hits_{args.split_key}_{category}.tsv")
                    if out_tsv:
                        out_tsv_use = out_tsv
                    try:
                        out_tsv_use = _maybe_run_mmseqs_cached_search(args, query_subset_fa, args.retrieval_mmseqs_target_fasta, out_tsv_use)
                    except Exception as exc:
                        logging.warning("MMseqs retrieval disabled: %s", exc)
                        out_tsv_use = ""
                hits = _parse_mmseqs_tsv(
                    out_tsv_use,
                    allowed_target_eids=set(train_entity_ids.tolist() if hasattr(train_entity_ids, "tolist") else train_entity_ids),
                    entity2id=entity2id,
                    topk=int(getattr(args, "retrieval_mmseqs_topk", 256)),
                    min_fident=float(getattr(args, "retrieval_mmseqs_min_fident", 0.0)),
                )
                mmseqs_hits_by_category[category] = hits

        if getattr(args, "retrieval_use_esmc", False) and inductive_positions:
            query_names = [prot_names_included[pos] for pos in inductive_positions]
            hits = _build_esmc_hits_for_queries(
                category=category,
                query_names=query_names,
                anchor_entity_ids=(train_entity_ids.tolist() if hasattr(train_entity_ids, "tolist") else list(train_entity_ids)),
                id2entity=id2entity,
                esmc_features=esmc_features,
                esmc_name_to_row=esmc_name_to_row,
                topk=int(getattr(args, "retrieval_esmc_topk", 256)),
                batch_size=int(getattr(args, "retrieval_esmc_batch", 64)),
                device=device,
            )
            esmc_hits_by_category[category] = hits

        if getattr(args, "retrieval_use_esm2", False) and inductive_positions:
            query_names = [prot_names_included[pos] for pos in inductive_positions]
            hits = _build_esm2_hits_for_queries(
                category=category,
                query_names=query_names,
                anchor_entity_ids=(train_entity_ids.tolist() if hasattr(train_entity_ids, "tolist") else list(train_entity_ids)),
                id2entity=id2entity,
                esm2_anchor_dict=esm2_anchor_dict,
                esm2_query_dict=esm2_query_dict,
                topk=int(getattr(args, "retrieval_esm2_topk", 256)),
                batch_size=int(getattr(args, "retrieval_esm2_batch", 64)),
                device=device,
            )
            esm2_hits_by_category[category] = hits

        if inductive_positions:
            text_batch = torch.stack(inductive_text_vecs, dim=0)
            pred_ens_mode = str(getattr(args, "pred_ensemble", "none"))
            use_pred_ensemble = pred_ens_mode in (
                "mmseqs_esm2_avg",
                "mmseqs_esm2_logit",
                "mmseqs_esm2_meme_avg",
                "mmseqs_esm2_meme_logit",
                "mmseqs_esm2_meme_logit_sum",
                "mmseqs_esm2_meme_logit_mean",
            )
            if use_pred_ensemble:
                args_mm = copy.copy(args)
                args_mm.retrieval_use_mmseqs = True
                args_mm.retrieval_use_esm2 = False
                args_mm.retrieval_use_meme_pred = False
                args_mm.retrieval_w_mmseqs = 1.0
                args_mm.retrieval_w_esm2 = 0.0
                args_mm.retrieval_w_meme_pred = 0.0

                args_e2 = copy.copy(args)
                args_e2.retrieval_use_mmseqs = False
                args_e2.retrieval_use_esm2 = True
                args_e2.retrieval_use_meme_pred = False
                args_e2.retrieval_w_mmseqs = 0.0
                args_e2.retrieval_w_esm2 = 1.0
                args_e2.retrieval_w_meme_pred = 0.0

                args_me = copy.copy(args)
                args_me.retrieval_use_mmseqs = False
                args_me.retrieval_use_esm2 = False
                args_me.retrieval_use_meme_pred = True
                args_me.retrieval_w_mmseqs = 0.0
                args_me.retrieval_w_esm2 = 0.0
                args_me.retrieval_w_meme_pred = 1.0

                retrieval_mm = AnchorRetrieval(
                    args_mm,
                    id2entity,
                    train_entity_ids,
                    train_label_matrix,
                    anchor_text,
                    anchor_names,
                    meme_preds_by_category,
                    esm_index,
                    esm_id_map,
                    esm_query_embs_by_category,
                    esm_query_index_by_category,
                    mmseqs_hits_by_category,
                    esmc_hits_by_category,
                )
                retrieval_e2 = AnchorRetrieval(
                    args_e2,
                    id2entity,
                    train_entity_ids,
                    train_label_matrix,
                    anchor_text,
                    anchor_names,
                    meme_preds_by_category,
                    esm_index,
                    esm_id_map,
                    esm_query_embs_by_category,
                    esm_query_index_by_category,
                    mmseqs_hits_by_category,
                    esmc_hits_by_category,
                )
                retrieval_me = AnchorRetrieval(
                    args_me,
                    id2entity,
                    train_entity_ids,
                    train_label_matrix,
                    anchor_text,
                    anchor_names,
                    meme_preds_by_category,
                    esm_index,
                    esm_id_map,
                    esm_query_embs_by_category,
                    esm_query_index_by_category,
                    mmseqs_hits_by_category,
                    esmc_hits_by_category,
                )

                prot_embs_list_mm = list(prot_embs_list)
                prot_embs_list_e2 = list(prot_embs_list)
                prot_embs_list_me = list(prot_embs_list)
                inductive_go_probs_mm = {}
                inductive_go_probs_e2 = {}
                inductive_go_probs_me = {}

            if args.dump_anchors_tsv:
                tsv_path = args.dump_anchors_tsv
                if os.path.dirname(tsv_path):
                    os.makedirs(os.path.dirname(tsv_path), exist_ok=True)
                tsv_f = open(tsv_path, 'a', encoding='utf-8')
                if tsv_f.tell() == 0:
                    tsv_f.write("category\tquery_name\tqi\trank\tanchor_entity_id\tanchor_name\tscore_meme\tscore_meme_pred\tscore_qwen\tscore_esm\tscore_mmseqs\tscore_esmc\tscore_esm2\tfinal_score\tweight\n")
            else:
                tsv_f = None

            outer_iter = range(len(inductive_positions))
            if args.refine_outer_tqdm == 'true':
                outer_iter = tqdm(outer_iter, desc=f"Propagate {category} queries")
            for qi in outer_iter:
                query_name = prot_names_included[inductive_positions[qi]]
                query = {
                    "name": query_name,
                    "text": "",
                    "text_embedding": text_batch[qi],
                    "meme_pred": None,
                }
                if meme_query_arr is not None:
                    try:
                        query["meme_pred"] = meme_query_arr[0, valid_indices[inductive_positions[qi]]]
                    except Exception:
                        query["meme_pred"] = None
                elif category in meme_preds_by_category:
                    query["meme_pred"] = meme_preds_by_category[category][valid_indices[inductive_positions[qi]]]

                if use_pred_ensemble:
                    anchors_mm = retrieval_mm.retrieve(query, category)
                    anchors_e2 = retrieval_e2.retrieve(query, category)
                    anchors_me = retrieval_me.retrieve(query, category)
                    if str(getattr(args, "inductive_pred_mode", "embed")) == "anchor_score":
                        if anchors_mm:
                            a_ids = [a["entity_id"] for a in anchors_mm]
                            a_w = torch.tensor([a["weight"] for a in anchors_mm], device=device, dtype=struct_embs.dtype)
                            with torch.no_grad():
                                probs = _aggregate_anchor_go_probs(a_ids, a_w, all_entity_embs, relation_emb, target_go_embs, kge_model)
                            inductive_go_probs_mm[inductive_positions[qi]] = probs.detach().cpu().numpy().astype(np.float32)
                        else:
                            with torch.no_grad():
                                logits = score_query_vs_all_go(text_batch[qi].unsqueeze(0), relation_emb.squeeze(0), target_go_embs, kge_model)
                                probs = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy().astype(np.float32)
                            inductive_go_probs_mm[inductive_positions[qi]] = probs

                        if anchors_e2:
                            a_ids = [a["entity_id"] for a in anchors_e2]
                            a_w = torch.tensor([a["weight"] for a in anchors_e2], device=device, dtype=struct_embs.dtype)
                            with torch.no_grad():
                                probs = _aggregate_anchor_go_probs(a_ids, a_w, all_entity_embs, relation_emb, target_go_embs, kge_model)
                            inductive_go_probs_e2[inductive_positions[qi]] = probs.detach().cpu().numpy().astype(np.float32)
                        else:
                            with torch.no_grad():
                                logits = score_query_vs_all_go(text_batch[qi].unsqueeze(0), relation_emb.squeeze(0), target_go_embs, kge_model)
                                probs = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy().astype(np.float32)
                            inductive_go_probs_e2[inductive_positions[qi]] = probs

                        if anchors_me:
                            a_ids = [a["entity_id"] for a in anchors_me]
                            a_w = torch.tensor([a["weight"] for a in anchors_me], device=device, dtype=struct_embs.dtype)
                            with torch.no_grad():
                                probs = _aggregate_anchor_go_probs(a_ids, a_w, all_entity_embs, relation_emb, target_go_embs, kge_model)
                            inductive_go_probs_me[inductive_positions[qi]] = probs.detach().cpu().numpy().astype(np.float32)
                        else:
                            with torch.no_grad():
                                logits = score_query_vs_all_go(text_batch[qi].unsqueeze(0), relation_emb.squeeze(0), target_go_embs, kge_model)
                                probs = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy().astype(np.float32)
                            inductive_go_probs_me[inductive_positions[qi]] = probs

                        prot_embs_list[inductive_positions[qi]] = None
                        continue

                    with torch.no_grad():
                        combined_mm = _compute_combined_from_anchors(
                            anchors_mm,
                            text_batch[qi],
                            struct_embs,
                            adjacency,
                            args.prop_hops,
                            rho,
                            args.meme_alpha,
                            args.inductive_text_mix,
                        )
                        combined_e2 = _compute_combined_from_anchors(
                            anchors_e2,
                            text_batch[qi],
                            struct_embs,
                            adjacency,
                            args.prop_hops,
                            rho,
                            args.meme_alpha,
                            args.inductive_text_mix,
                        )
                        combined_me = _compute_combined_from_anchors(
                            anchors_me,
                            text_batch[qi],
                            struct_embs,
                            adjacency,
                            args.prop_hops,
                            rho,
                            args.meme_alpha,
                            args.inductive_text_mix,
                        )
                    prot_embs_list_mm[inductive_positions[qi]] = combined_mm
                    prot_embs_list_e2[inductive_positions[qi]] = combined_e2
                    prot_embs_list_me[inductive_positions[qi]] = combined_me
                    prot_embs_list[inductive_positions[qi]] = None
                    continue

                anchors = retrieval.retrieve(query, category)
                if not anchors:
                    if str(getattr(args, "inductive_pred_mode", "embed")) == "anchor_score":
                        with torch.no_grad():
                            logits = score_query_vs_all_go(text_batch[qi].unsqueeze(0), relation_emb.squeeze(0), target_go_embs, kge_model)
                            probs = torch.sigmoid(logits).squeeze(0).detach().cpu().numpy().astype(np.float32)
                        inductive_go_probs[inductive_positions[qi]] = probs
                        prot_embs_list[inductive_positions[qi]] = None
                    else:
                        prot_embs_list[inductive_positions[qi]] = text_batch[qi]
                    continue
                if args.dump_anchors:
                    topn = min(args.dump_anchors_topn, len(anchors))
                    for rank_idx in range(topn):
                        a = anchors[rank_idx]
                        print(
                            f"[ANCHOR] {category} query={query_name} rank={rank_idx} anchor={a['name']} "
                            f"meme={a['score_meme']:.6f} meme_pred={a.get('score_meme_pred', 0.0):.6f} qwen={a['score_qwen']:.6f} "
                            f"esm={a['score_esm']:.6f} mmseqs={a.get('score_mmseqs', 0.0):.6f} "
                            f"esmc={a.get('score_esmc', 0.0):.6f} esm2={a.get('score_esm2', 0.0):.6f} "
                            f"final={a['score']:.6f} w={a['weight']:.6f}"
                        )

                if tsv_f is not None and qi < args.dump_anchors_max_queries:
                    for rank_idx, a in enumerate(anchors):
                        tsv_f.write(
                            f"{category}\t{query_name}\t{qi}\t{rank_idx}\t{a['entity_id']}\t{a['name']}\t"
                            f"{a['score_meme']:.6f}\t{a.get('score_meme_pred', 0.0):.6f}\t{a['score_qwen']:.6f}\t{a['score_esm']:.6f}\t"
                            f"{a.get('score_mmseqs', 0.0):.6f}\t"
                            f"{a.get('score_esmc', 0.0):.6f}\t{a.get('score_esm2', 0.0):.6f}\t"
                            f"{a['score']:.6f}\t{a['weight']:.6f}\n"
                        )

                anchor_ids = [a["entity_id"] for a in anchors]
                anchor_weights = torch.tensor([a["weight"] for a in anchors], device=device, dtype=struct_embs.dtype)
                do_ppi_debug = bool(getattr(args, "ppi_debug", False)) and int(qi) < int(getattr(args, "ppi_debug_n", 5))
                if do_ppi_debug:
                    sub_stats = _ppi_debug_anchor_subgraph_stats(anchor_ids, adjacency)
                    print(
                        f"[PPI-DEBUG][query={query_name}][{category}] "
                        f"anchors={sub_stats['num_anchors']}, edges={sub_stats['num_edges_in_anchor_subgraph']}, "
                        f"deg>0={sub_stats['num_anchors_with_degree_gt0']}, avg_deg={sub_stats['avg_degree_in_anchor_subgraph']:.4f}"
                    )
                    if sub_stats["num_edges_in_anchor_subgraph"] == 0:
                        print(f"[PPI-DEBUG][query={query_name}][WARNING] anchor induced subgraph has 0 edges (prop_hops likely no-op).")
                    with torch.no_grad():
                        anchor_struct_before = torch.stack([struct_embs[int(aid)] for aid in anchor_ids], dim=0)
                if str(getattr(args, "inductive_pred_mode", "embed")) == "anchor_score":
                    with torch.no_grad():
                        probs = _aggregate_anchor_go_probs(anchor_ids, anchor_weights, all_entity_embs, relation_emb, target_go_embs, kge_model)
                        probs = probs.detach().cpu().numpy().astype(np.float32)
                    inductive_go_probs[inductive_positions[qi]] = probs
                    if do_ppi_debug:
                        with torch.no_grad():
                            anchor_struct = _propagate_anchor_struct(anchor_ids, struct_embs, adjacency, args.prop_hops)
                            delta = torch.norm(anchor_struct - anchor_struct_before, p=2, dim=1)
                            mean_delta = float(delta.mean().item()) if delta.numel() > 0 else 0.0
                            max_delta = float(delta.max().item()) if delta.numel() > 0 else 0.0
                            eps = float(getattr(args, "ppi_debug_delta_eps", 1e-6))
                            nonzero_ratio = float((delta > eps).float().mean().item()) if delta.numel() > 0 else 0.0
                        print(
                            f"[PPI-DEBUG][query={query_name}][{category}] "
                            f"struct_delta: mean={mean_delta:.6g} max={max_delta:.6g} nonzero_ratio={nonzero_ratio:.4f}"
                        )
                        with torch.no_grad():
                            anchor_struct = _propagate_anchor_struct(anchor_ids, struct_embs, adjacency, args.prop_hops)
                            struct_hat = torch.sum(anchor_struct * anchor_weights.unsqueeze(-1), dim=0)
                            struct_norm = float(torch.norm(struct_hat, p=2).item())
                            text_norm = float(torch.norm(text_batch[qi], p=2).item())
                            combined = rho * (float(args.meme_alpha) * struct_hat) + (1.0 - rho) * text_batch[qi]
                            combined_norm = float(torch.norm(combined, p=2).item())
                        print(
                            f"[PPI-DEBUG][query={query_name}][{category}] "
                            f"norms: struct={struct_norm:.6g} text={text_norm:.6g} combined={combined_norm:.6g}"
                        )
                    prot_embs_list[inductive_positions[qi]] = None
                    continue

                anchor_struct = _propagate_anchor_struct(anchor_ids, struct_embs, adjacency, args.prop_hops)
                struct_hat = torch.sum(anchor_struct * anchor_weights.unsqueeze(-1), dim=0)
                if do_ppi_debug:
                    with torch.no_grad():
                        delta = torch.norm(anchor_struct - anchor_struct_before, p=2, dim=1)
                        mean_delta = float(delta.mean().item()) if delta.numel() > 0 else 0.0
                        max_delta = float(delta.max().item()) if delta.numel() > 0 else 0.0
                        eps = float(getattr(args, "ppi_debug_delta_eps", 1e-6))
                        nonzero_ratio = float((delta > eps).float().mean().item()) if delta.numel() > 0 else 0.0
                    print(
                        f"[PPI-DEBUG][query={query_name}][{category}] "
                        f"struct_delta: mean={mean_delta:.6g} max={max_delta:.6g} nonzero_ratio={nonzero_ratio:.4f}"
                    )

                if args.inductive_text_mix == 'text_only':
                    combined = text_batch[qi]
                else:
                    alpha = float(args.meme_alpha) # 1
                    combined = rho * (alpha * struct_hat) + (1.0 - rho) * text_batch[qi]
                if do_ppi_debug:
                    with torch.no_grad():
                        struct_norm = float(torch.norm(struct_hat, p=2).item())
                        text_norm = float(torch.norm(text_batch[qi], p=2).item())
                        combined_norm = float(torch.norm(combined, p=2).item())
                    print(
                        f"[PPI-DEBUG][query={query_name}][{category}] "
                        f"norms: struct={struct_norm:.6g} text={text_norm:.6g} combined={combined_norm:.6g}"
                    )

                prot_embs_list[inductive_positions[qi]] = combined

            if tsv_f is not None:
                tsv_f.close()

        if len(prot_embs_list) == 0:
            logging.warning(f"  No usable proteins for category={category} split={args.split_key}. skipped={missing}")
            continue

        logging.info(f"  Proteins used: {len(prot_embs_list)} / {len(proteins_list)} (skipped={missing}, skipped_inductive={missing_inductive})")
        use_pred_ensemble = str(getattr(args, "pred_ensemble", "none")) in (
            "mmseqs_esm2_avg",
            "mmseqs_esm2_logit",
            "mmseqs_esm2_meme_avg",
            "mmseqs_esm2_meme_logit",
            "mmseqs_esm2_meme_logit_sum",
            "mmseqs_esm2_meme_logit_mean",
        )
        embed_positions = [i for i, emb in enumerate(prot_embs_list) if emb is not None]
        prot_embs_tensor = torch.stack([prot_embs_list[i] for i in embed_positions], dim=0) if embed_positions else None
        ns_idx_to_col_idx = {ns_idx: col for col, ns_idx in enumerate(target_ns_indices)}
        batch_size = args.batch_size
        preds_list = []
        if prot_embs_tensor is None:
            num_batches = 0
        else:
            num_batches = (len(prot_embs_tensor) + batch_size - 1) // batch_size

        for i in tqdm(range(num_batches), desc=f"Eval {category}"):
            start = i * batch_size
            end = min((i + 1) * batch_size, len(prot_embs_tensor))
            p_embs = prot_embs_tensor[start:end]
            with torch.no_grad():
                logits = score_query_vs_all_go(p_embs, relation_emb.squeeze(0), target_go_embs, kge_model)
                probs = torch.sigmoid(logits)
            preds_list.append(probs.cpu().numpy())

        embed_preds = np.concatenate(preds_list, axis=0) if preds_list else np.zeros((0, len(target_kg_go_ids)), dtype=np.float32)
        all_preds = np.zeros((len(prot_embs_list), len(target_kg_go_ids)), dtype=np.float32)
        for row_i, pos in enumerate(embed_positions):
            all_preds[pos] = embed_preds[row_i]
        if use_pred_ensemble and inductive_positions:
            mode, norm_mode, is_three, w = pred_ensemble.parse_ensemble_config(args)
            w1, w2, w3 = w
            if str(getattr(args, "inductive_pred_mode", "embed")) == "anchor_score":
                eps = 1e-6
                for pos in inductive_positions:
                    p1 = inductive_go_probs_mm.get(int(pos), None) if inductive_go_probs_mm is not None else None
                    p2 = inductive_go_probs_e2.get(int(pos), None) if inductive_go_probs_e2 is not None else None
                    p3 = inductive_go_probs_me.get(int(pos), None) if is_three and inductive_go_probs_me is not None else None
                    if p1 is None or p2 is None or (is_three and p3 is None):
                        continue
                    out = pred_ensemble.fuse_probs_numpy(p1, p2, p3 if is_three else None, mode, norm_mode, w, eps=eps)
                    all_preds[int(pos)] = out
            else:
                epos = [int(p) for p in inductive_positions]
                ind_mm = torch.stack([prot_embs_list_mm[p] for p in epos], dim=0)
                ind_e2 = torch.stack([prot_embs_list_e2[p] for p in epos], dim=0)
                ind_me = torch.stack([prot_embs_list_me[p] for p in epos], dim=0) if is_three else None
                n = ind_mm.size(0)
                eps = 1e-6
                for start in range(0, n, int(batch_size)):
                    end = min(start + int(batch_size), n)
                    with torch.no_grad():
                        logits1 = score_query_vs_all_go(ind_mm[start:end], relation_emb.squeeze(0), target_go_embs, kge_model)
                        logits2 = score_query_vs_all_go(ind_e2[start:end], relation_emb.squeeze(0), target_go_embs, kge_model)
                        if is_three:
                            logits3 = score_query_vs_all_go(ind_me[start:end], relation_emb.squeeze(0), target_go_embs, kge_model)
                        out = pred_ensemble.fuse_logits_torch(logits1, logits2, logits3 if is_three else None, mode, norm_mode, w, eps=eps)
                    out_np = out.detach().cpu().numpy().astype(np.float32)
                    for bi, pos in enumerate(epos[start:end]):
                        all_preds[pos] = out_np[bi]
        else:
            for pos, probs in inductive_go_probs.items():
                all_preds[int(pos)] = probs
        go_ids_in_order = [namespace_go_list[i] for i in target_ns_indices]
        retrieval_only_preds = np.zeros_like(all_preds)
        propagation_only_preds = np.zeros_like(all_preds)
        for pos, probs in inductive_go_probs.items():
            propagation_only_preds[int(pos)] = probs
        all_preds = _fuse_prediction_sources(
            all_preds,
            retrieval_probs=retrieval_only_preds,
            propagated_probs=propagation_only_preds,
            args=args,
        )
        all_preds = _apply_hierarchy_correction(
            all_preds,
            go_ids_in_order,
            go_ancestor_map,
            mode=str(getattr(args, "hierarchy_post_mode", "none")),
        )
        if bool(getattr(args, "predict_only", False)):
            # Build gt_matrix even in predict_only mode so we can save labels
            gt_matrix_for_save = np.zeros((len(valid_indices), len(target_kg_go_ids)), dtype=np.float32)
            for i, list_idx in enumerate(valid_indices):
                annos = annotations_list[list_idx]
                for ns_idx in annos:
                    if ns_idx in ns_idx_to_col_idx:
                        gt_matrix_for_save[i, ns_idx_to_col_idx[ns_idx]] = 1.0
            _save_predictions(
                args=args,
                category=category,
                prot_names_included=prot_names_included,
                go_ids_in_order=go_ids_in_order,
                preds=all_preds,
                labels=gt_matrix_for_save,
            )
            print(f"  >>> Saved predictions for {category} (n_proteins={len(all_preds)}, n_go={len(go_ids_in_order)})")
            print("-" * 40)
            continue

        gt_matrix = np.zeros((len(valid_indices), len(target_kg_go_ids)), dtype=np.float32)
        for i, list_idx in enumerate(valid_indices):
            annos = annotations_list[list_idx]
            for ns_idx in annos:
                if ns_idx in ns_idx_to_col_idx:
                    gt_matrix[i, ns_idx_to_col_idx[ns_idx]] = 1.0

        if str(getattr(args, "metrics_style", "notebook")) == "sklearn_micro":
            fmax, threshold, auprc = calculate_fmax_sklearn_micro(all_preds, gt_matrix)
        else:
            fmax, threshold, auprc = calculate_fmax_notebook_style(all_preds, gt_matrix)

        # Compute Smin
        smin_val = None
        smin_thresh = None
        if SminComputer is not None and bool(getattr(args, "compute_smin", False)):
            try:
                if not hasattr(args, '_smin_computer'):
                    args._smin_computer = SminComputer(
                        dataset_pkl=args.dataset_pkl,
                        namespace_pkl=args.namespace_pkl,
                        go_ancestor_closure_path=str(getattr(args, "go_ancestor_path", "") or ""),
                    )
                smin_result = args._smin_computer.compute(
                    all_preds, gt_matrix, go_ids_in_order, category
                )
                smin_val = smin_result.smin
                smin_thresh = smin_result.best_threshold
            except Exception as e:
                logging.warning(f"Smin computation failed for {category}: {e}")

        metrics_record = {
            "fmax": fmax,
            "threshold": threshold,
            "auprc": auprc,
            "n_proteins": len(all_preds),
            "n_go_terms": len(go_ids_in_order),
        }
        if smin_val is not None:
            metrics_record["smin"] = smin_val
            metrics_record["smin_threshold"] = smin_thresh

        _append_metrics_record(args, category, metrics_record)

        print(f"  >>> {category.upper()} Results:")
        print(f"  Fmax: {fmax:.4f}")
        print(f"  Threshold: {threshold:.4f}")
        print(f"  AUPRC: {auprc:.4f}")
        if smin_val is not None:
            print(f"  Smin: {smin_val:.4f}")
            print(f"  Smin Threshold: {smin_thresh:.4f}")
        print("-" * 40)


def main():
    args = construct_args()
    if getattr(args, "pred_ensemble", "none") != "none" and pred_ensemble is None:
        raise ImportError(
            "pred_ensemble module is required when --pred_ensemble is enabled, "
            "but it was not found in the repository."
        )
    run_evaluation(args)


if __name__ == "__main__":
    main()
