import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
try:
    from train.utils import *
    from train.dataloader import *
except ModuleNotFoundError:
    from utils import *
    from dataloader import *
from tqdm import tqdm
from torch.utils.data import DataLoader

class UniHPG(nn.Module):
    def __init__(self, base_model, nentity, nrelation, hidden_dim, gamma, 
                 double_entity_embedding, double_relation_embedding, triple_relation_embedding=False,
                 entity_text_embeddings=None,
                 entity_struct_embeddings=None,
                 entity_struct_mask=None,
                 rho=0.4, zeta_2=0.3, zeta_3=0.5, distance_metric='cosine', 
                 text_dist_constraint="true", hake_p=0.5, hake_m=0.5, kwargs={}):
        """
        初始化 UniHPG 模型。
        
        参数：
        - base_model: 基础模型（如 'TransE'、'DistMult'、'ComplEx' 等）
        - nentity: 实体的数量
        - nrelation: 关系的数量
        - hidden_dim: 隐藏层的维度
        - gamma: 距离度量的超参数
        - double_entity_embedding: 是否使用双重实体嵌入
        - double_relation_embedding: 是否使用双重关系嵌入
        - triple_relation_embedding: 是否使用三重关系嵌入
        - entity_text_embeddings: 实体文本嵌入
        - rho, zeta_2, zeta_3, hake_p, hake_m: 各种超参数
        - distance_metric: 距离度量方式（如 'cosine'、'euclidean' 等）
        - text_dist_constraint: 是否使用文本距离约束
        """
        
        super(UniHPG, self).__init__()
        
        # Step 1: 设置模型的基本参数
        self.model_name = base_model
        self.nentity = nentity
        self.nrelation = nrelation
        self.hidden_dim = hidden_dim
        self.epsilon = 2.0  # epsilon用于嵌入范围的计算
        self.distance_metric = distance_metric
        self.text_dist_constraint = text_dist_constraint
        
        self.gamma = nn.Parameter(
            torch.Tensor([gamma]), 
            requires_grad=False
        )
        
        # Step 2: 计算实体嵌入的范围
        self.embedding_range = nn.Parameter(
            torch.Tensor([(self.gamma.item() + self.epsilon) / hidden_dim]), 
            requires_grad=False
        )
        
        # Step 3: 设置实体嵌入的维度
        self.entity_dim = hidden_dim*2 if double_entity_embedding else hidden_dim
        if double_relation_embedding:
            self.relation_dim = hidden_dim*2
        elif triple_relation_embedding:
            self.relation_dim = hidden_dim*3
        else:
            self.relation_dim = hidden_dim
        
        # Step 4: 初始化关系嵌入
        self.relation_embedding = nn.Parameter(torch.zeros(nrelation, self.relation_dim))
        nn.init.uniform_(
            tensor=self.relation_embedding, 
            a=-self.embedding_range.item(), 
            b=self.embedding_range.item()
        )
        
        # Step 5: 初始化实体嵌入
        self.entity_embedding_init = nn.Parameter(torch.zeros(nentity, self.entity_dim))
        nn.init.uniform_(
            tensor=self.entity_embedding_init, 
            a=-self.embedding_range.item(), 
            b=self.embedding_range.item()
        )

        # Step 6: 处理实体结构嵌入（如有提供）
        if entity_struct_embeddings is not None:
            struct = entity_struct_embeddings.to(dtype=self.entity_embedding_init.dtype, device=self.entity_embedding_init.device)
            if struct.dim() != 2 or struct.size(0) != nentity:
                raise ValueError(f"entity_struct_embeddings must be [nentity, dim], got {tuple(struct.shape)}")

            if struct.size(1) != self.entity_dim:
                if struct.size(1) > self.entity_dim:
                    struct = struct[:, :self.entity_dim]
                else:
                    pad = torch.zeros((nentity, self.entity_dim - struct.size(1)), device=struct.device, dtype=struct.dtype)
                    struct = torch.cat([struct, pad], dim=1)

            if entity_struct_mask is None:
                mask = torch.isfinite(struct).all(dim=1)
            else:
                mask = entity_struct_mask.to(device=struct.device)
                if mask.dim() != 1 or mask.numel() != nentity:
                    raise ValueError(f"entity_struct_mask must be [nentity], got {tuple(mask.shape)}")
                mask = mask.bool()

            struct = torch.nan_to_num(struct, nan=0.0, posinf=0.0, neginf=0.0)
            struct = F.normalize(struct, p=2, dim=1) * self.embedding_range.item()
            with torch.no_grad():
                self.entity_embedding_init.data[mask] = struct[mask]

        # Step 7: 处理实体文本嵌入
        ent_text_emb, ent_desc_emb = torch.chunk(entity_text_embeddings, 2, dim=1)
        
        # 合并实体的文本嵌入和描述嵌入
        self.entity_text_embeddings = torch.cat([ent_text_emb[:, :self.entity_dim//2], ent_desc_emb[:, :self.entity_dim//2]], dim=1)
        self.entity_text_embeddings.requires_grad = False
        
        # 将实体文本嵌入注册为buffer，以便在模型训练时随模型移动到GPU
        self.register_buffer('entity_text_embeddings_buffer', self.entity_text_embeddings)
        
        # Step 8: 根据模型类型进行初始化
        if base_model == 'pRotatE':
            self.modulus = nn.Parameter(torch.Tensor([[0.5 * self.embedding_range.item()]]))
        
        # 检查模型类型是否合法
        if base_model not in ['TransE', 'DistMult', 'ComplEx', 'RotatE', 'pRotatE', 'HAKE']:
            raise ValueError('模型 %s 不支持' % base_model)
            
        # 检查是否符合模型的嵌入要求
        if base_model == 'RotatE' and (not double_entity_embedding or double_relation_embedding):
            raise ValueError('RotatE 模型应使用 --double_entity_embedding')
        
        if base_model == 'ComplEx' and (not double_entity_embedding or not double_relation_embedding):
            raise ValueError('ComplEx 模型应使用 --double_entity_embedding 和 --double_relation_embedding')
        
        # Step 9: 超参数初始化
        self.rho = rho
        self.zeta_2 = zeta_2
        self.zeta_3 = zeta_3
        
        # Step 10: 针对HAKE模型特有的参数
        self.phase_weight = nn.Parameter(torch.Tensor([[hake_p * self.embedding_range.item()]]))
        self.modulus_weight = nn.Parameter(torch.Tensor([[hake_m]]))

    def get_entity_embedding(self):
        """
        获取实体的嵌入向量，结合初始化嵌入和文本嵌入。
        """
        return self.rho * self.entity_embedding_init + (1 - self.rho) * self.entity_text_embeddings_buffer

    def score_all_tails(self, head_indices, relation_id, entity_emb=None):
        """
        给定一批 head 实体和单个 relation，计算其对全部 tail 实体的打分。
        """
        if entity_emb is None:
            entity_emb = self.get_entity_embedding()
        rel = self.relation_embedding[relation_id]
        head_vec = entity_emb.index_select(0, head_indices)
        return self.score_all_tails_from_head(head_vec, rel, entity_emb)

    def score_all_tails_from_head(self, head_vec, relation_vec, entity_emb):
        """
        给定 head 表示和 relation 向量，统一返回对全体实体的 logits。
        """
        batch_size = head_vec.size(0)
        nentity = entity_emb.size(0)
        if self.model_name == "DistMult":
            # 处理double_entity_embedding的情况
            # entity_dim可能是hidden_dim*2，而relation_dim是hidden_dim
            # 需要将entity embedding拆分为head和tail两部分
            entity_dim = entity_emb.size(1)
            rel_dim = relation_vec.size(0)
            if entity_dim > rel_dim:
                # 拆分entity embedding为head和tail部分
                head_part = head_vec[:, :rel_dim]
                tail_part = entity_emb[:, :rel_dim]
                return (head_part * relation_vec).matmul(tail_part.transpose(0, 1))
            else:
                return (head_vec * relation_vec).matmul(entity_emb.transpose(0, 1))

        head_batch = head_vec.unsqueeze(1)
        rel_batch = relation_vec.view(1, 1, -1).expand(batch_size, 1, -1)
        tail_batch = entity_emb.unsqueeze(0).expand(batch_size, -1, -1)
        return self.score_func(head_batch, rel_batch, tail_batch, mode="tail-batch")


    def forward(self, sample, mode='single'):
        """
        前向传播方法，用于计算给定三元组的评分。

        参数：
        - sample: 输入的样本数据（正样本或负样本）
        - mode: 模式（'single', 'head-batch', 'tail-batch'）

        返回：
        - text_dist: 文本距离
        - link_pred_score: 预测的链接分数
        """
        # 处理entity_dim > rel_dim的情况（DistMult需要对齐维度）
        rel_dim = self.relation_dim
        need_slice = self.entity_dim > rel_dim

        # 单一模式下的计算
        if mode == 'single':
            relation = torch.index_select(self.relation_embedding, dim=0, index=sample[:, 1]).unsqueeze(1)
            head_init = torch.index_select(self.entity_embedding_init, dim=0, index=sample[:, 0]).unsqueeze(1)
            tail_init = torch.index_select(self.entity_embedding_init, dim=0, index=sample[:, 2]).unsqueeze(1)
            head_text = torch.index_select(self.entity_text_embeddings_buffer, dim=0, index=sample[:, 0]).unsqueeze(1)
            tail_text = torch.index_select(self.entity_text_embeddings_buffer, dim=0, index=sample[:, 2]).unsqueeze(1)

            head_combined = self.rho * head_init + (1 - self.rho) * head_text
            tail_combined = self.rho * tail_init + (1 - self.rho) * tail_text

            if need_slice:
                head_combined = head_combined[:, :, :rel_dim]
                tail_combined = tail_combined[:, :, :rel_dim]

            link_pred_score = self.score_func(head_combined, relation, tail_combined, mode)

            return link_pred_score

        # 针对批量计算的头实体模式
        elif mode == 'head-batch':
            tail_part, head_part = sample
            batch_size, negative_sample_size = head_part.size(0), head_part.size(1)

            relation  = torch.index_select(self.relation_embedding, dim=0, index=tail_part[:, 1]).unsqueeze(1)
            tail_init = torch.index_select(self.entity_embedding_init, dim=0, index=tail_part[:, 2]).unsqueeze(1)
            head_init = torch.index_select(self.entity_embedding_init, dim=0, index=head_part.reshape(-1)).reshape(batch_size, negative_sample_size, -1)
            tail_text = torch.index_select(self.entity_text_embeddings_buffer, dim=0, index=tail_part[:, 2]).unsqueeze(1)
            head_text = torch.index_select(self.entity_text_embeddings_buffer, dim=0, index=head_part.reshape(-1)).reshape(batch_size, negative_sample_size, -1)

            tail_combined = self.rho * tail_init + (1 - self.rho) * tail_text
            head_combined = self.rho * head_init + (1 - self.rho) * head_text

            if need_slice:
                head_combined = head_combined[:, :, :rel_dim]
                tail_combined = tail_combined[:, :, :rel_dim]

            if self.text_dist_constraint == "true":
                text_dist = self.distance(tail_combined, tail_text)
            else:
                text_dist = torch.zeros((batch_size, 1), dtype=tail_combined.dtype, device=tail_combined.device)

            link_pred_score = self.score_func(head_combined, relation, tail_combined, mode)

        # 针对批量计算的尾实体模式
        elif mode == 'tail-batch':
            head_part, tail_part = sample
            batch_size, negative_sample_size = tail_part.size(0), tail_part.size(1)

            relation  = torch.index_select(self.relation_embedding, dim=0, index=head_part[:, 1]).unsqueeze(1)
            head_init = torch.index_select(self.entity_embedding_init, dim=0, index=head_part[:, 0]).unsqueeze(1)
            tail_init = torch.index_select(self.entity_embedding_init, dim=0, index=tail_part.reshape(-1)).reshape(batch_size, negative_sample_size, -1)
            head_text = torch.index_select(self.entity_text_embeddings_buffer, dim=0, index=head_part[:, 0]).unsqueeze(1)
            tail_text = torch.index_select(self.entity_text_embeddings_buffer, dim=0, index=tail_part.reshape(-1)).reshape(batch_size, negative_sample_size, -1)

            head_combined = self.rho * head_init + (1 - self.rho) * head_text
            tail_combined = self.rho * tail_init + (1 - self.rho) * tail_text

            if need_slice:
                head_combined = head_combined[:, :, :rel_dim]
                tail_combined = tail_combined[:, :, :rel_dim]

            if self.text_dist_constraint == "true":
                text_dist = self.distance(head_combined, head_text)
            else:
                text_dist = torch.zeros((batch_size, 1), dtype=head_combined.dtype, device=head_combined.device)

            link_pred_score = self.score_func(head_combined, relation, tail_combined, mode)

        else:
            raise ValueError('不支持的模式 %s' % mode)

        return text_dist, link_pred_score


    @staticmethod
    def train_step_bce(model, optimizer, batch_bce, batch_reg, args):
        """
        使用BCE（Binary Cross-Entropy）计算训练步骤。
        
        参数：
        - model: 当前模型
        - optimizer: 优化器
        - batch_bce: BCE的批量数据
        - batch_reg: 正则化的批量数据
        - args: 参数对象
        
        返回：
        - 训练日志字典，包含总损失、BCE损失、正则化损失
        """
        device = next(model.parameters()).device
        model.train()
        optimizer.zero_grad(set_to_none=True)

        heads, labels = batch_bce
        heads = heads.to(device)
        labels = labels.to(device)

        entity_emb = model.get_entity_embedding()
        rel = model.relation_embedding[args.relation_id]

        head_vec = entity_emb.index_select(0, heads)
        head_vec_fused = head_vec
        head_text = None
        p_text_only = float(getattr(args, "head_text_only_dropout", 0.0))
        if p_text_only > 0:
            head_text = model.entity_text_embeddings_buffer.index_select(0, heads)
            if p_text_only >= 1.0:
                head_vec = head_text
            else:
                mask = torch.rand(head_vec.size(0), device=device) < p_text_only
                if mask.any():
                    head_vec = torch.where(mask.unsqueeze(1), head_text, head_vec)
        lambda_align = float(getattr(args, "lambda_head_text_align", 0.0))
        loss_head_text_align = head_vec.new_zeros(())
        if lambda_align > 0.0:
            if head_text is None:
                head_text = model.entity_text_embeddings_buffer.index_select(0, heads)
            fused_n = F.normalize(head_vec_fused, p=2, dim=1)
            text_n = F.normalize(head_text, p=2, dim=1)
            loss_head_text_align = (1.0 - (fused_n * text_n).sum(dim=1)).mean()
        pos_weight = torch.tensor(float(args.pos_weight), device=device, dtype=head_vec.dtype)
        bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="sum")

        logits = model.score_all_tails_from_head(head_vec, rel, entity_emb)
        loss_bce = bce_loss_fn(logits, labels) / float(labels.numel())

        loss_hier = logits.new_zeros(())
        lambda_hier = float(getattr(args, "lambda_hier", 0.0))
        go_child_ids = getattr(args, "go_child_ids", None)
        go_parent_ids = getattr(args, "go_parent_ids", None)
        if lambda_hier > 0.0 and go_child_ids is not None and go_parent_ids is not None and len(go_child_ids) > 0:
            child_ids = go_child_ids.to(device)
            parent_ids = go_parent_ids.to(device)
            child_scores = torch.sigmoid(logits.index_select(1, child_ids))
            parent_scores = torch.sigmoid(logits.index_select(1, parent_ids))
            hier_margin = float(getattr(args, "hier_margin", 0.0))
            loss_hier = F.relu(child_scores - parent_scores + hier_margin).mean()

        loss_hard_neg = logits.new_zeros(())
        lambda_hard_neg = float(getattr(args, "lambda_hard_neg", 0.0))
        go_entity_mask = getattr(args, "go_entity_mask", None)
        if lambda_hard_neg > 0.0 and go_entity_mask is not None:
            neg_mask = go_entity_mask.to(device).unsqueeze(0).expand_as(labels)
            if getattr(args, "hard_neg_mode", "global") == "namespace":
                namespace_mask = getattr(args, "go_namespace_overlap_mask", None)
                if namespace_mask is not None:
                    namespace_mask = namespace_mask.to(device).float()
                    pos_ns = (labels > 0).float() @ namespace_mask.transpose(0, 1)
                    allowed_ns = pos_ns > 0
                    neg_mask = neg_mask & (allowed_ns.float() @ namespace_mask > 0)

            neg_mask = neg_mask & (~labels.bool())
            masked_logits = logits.masked_fill(~neg_mask, float("-inf"))
            hard_neg_topk = max(1, int(getattr(args, "hard_neg_topk", 64)))
            available = int(neg_mask.any(dim=1).sum().item())
            if available > 0:
                topk = min(hard_neg_topk, masked_logits.size(1))
                topk_logits, _ = torch.topk(masked_logits, k=topk, dim=1)
                valid = torch.isfinite(topk_logits)
                if valid.any():
                    loss_hard_neg = F.softplus(topk_logits[valid]).mean()

        positive_sample, negative_sample, subsampling_weight, mode = batch_reg
        positive_sample = positive_sample.to(device)
        negative_sample = negative_sample.to(device)
        subsampling_weight = subsampling_weight.to(device)

        positive_score = model(positive_sample, mode="single")
        neg_out = model((positive_sample, negative_sample), mode=mode)
        if isinstance(neg_out, tuple):
            text_dist, negative_score = neg_out
        else:
            text_dist, negative_score = None, neg_out

        positive_score = F.logsigmoid(positive_score).squeeze(1)
        negative_score = F.logsigmoid(-negative_score).mean(dim=1)

        if getattr(args, "uni_weight", False):
            reg_loss = -(positive_score.mean() + negative_score.mean()) / 2
        else:
            weight = subsampling_weight / subsampling_weight.sum()
            reg_loss = -((weight * positive_score).sum() + (weight * negative_score).sum()) / 2

        if text_dist is not None and getattr(args, "text_dist_constraint", "true") == "true":
            reg_loss = reg_loss + float(getattr(args, "zeta_2", 0.0)) * text_dist.mean()

        total_loss = (
            loss_bce
            + float(args.lambda_reg) * reg_loss
            + lambda_hier * loss_hier
            + lambda_hard_neg * loss_hard_neg
            + lambda_align * loss_head_text_align
        )

        if float(getattr(args, "regularization", 0.0)) > 0:
            total_loss = total_loss + float(args.regularization) * (
                model.entity_embedding_init.norm(p=2) + model.relation_embedding.norm(p=2)
            )

        total_loss.backward()
        optimizer.step()

        return {
            "loss": total_loss.detach().item(),
            "loss_bce": loss_bce.detach().item(),
            "loss_reg": reg_loss.detach().item(),
            "loss_hier": loss_hier.detach().item(),
            "loss_hard_neg": loss_hard_neg.detach().item(),
            "loss_head_text_align": loss_head_text_align.detach().item(),
        }

    @staticmethod
    def train_step(model, optimizer, train_iterator, args):
        '''
        A single train step. Apply back-propation and return the loss
        '''

        model.train()

        optimizer.zero_grad()

        positive_sample, negative_sample, subsampling_weight, mode = next(train_iterator)

        if args.cuda:
            positive_sample = positive_sample.cuda()
            negative_sample = negative_sample.cuda()
            subsampling_weight = subsampling_weight.cuda()
        
        # ## Negative Samples
        text_dist_n, negative_score = model((positive_sample, negative_sample), mode=mode)

        if args.negative_adversarial_sampling:
            negative_score = (F.softmax(negative_score * args.adversarial_temperature, dim = 1).detach() 
                              * F.logsigmoid(-negative_score)).sum(dim = 1)
        else:
            negative_score = F.logsigmoid(-negative_score).mean(dim = 1)

        ## Positive Sample
        positive_score = model(positive_sample, mode='single')
        positive_score = F.logsigmoid(positive_score).squeeze(dim = 1)

        if args.uni_weight:
            positive_sample_loss = - positive_score.mean()
            negative_sample_loss = - negative_score.mean()
        else:
            positive_sample_loss = - (subsampling_weight * positive_score).sum()/subsampling_weight.sum()
            negative_sample_loss = - (subsampling_weight * negative_score).sum()/subsampling_weight.sum()

        ## Loss function
        loss = (positive_sample_loss + negative_sample_loss)/2
        
        # Handle DDP model wrapper
        if hasattr(model, 'module'):
            entity_embedding = model.module.get_entity_embedding()
            relation_embedding = model.module.relation_embedding
            zeta_3 = model.module.zeta_3
            zeta_2 = model.module.zeta_2
        else:
            entity_embedding = model.get_entity_embedding()
            relation_embedding = model.relation_embedding
            zeta_3 = model.zeta_3
            zeta_2 = model.zeta_2
        
        if args.regularization != 0.0:
            regularization = args.regularization * (
                entity_embedding.norm(p = 3)**3 + 
                relation_embedding.norm(p = 3).norm(p = 3)**3
            )
            loss = loss + regularization
            regularization_log = {'regularization': regularization.item()}
        else:
            regularization_log = {}
            
        loss = zeta_3 * loss + zeta_2 * (text_dist_n)
        
        loss = loss.mean()        
        loss.backward()

        optimizer.step()

        log = {
            **regularization_log,
            'positive_sample_loss': positive_sample_loss.item(),
            'negative_sample_loss': negative_sample_loss.item(),
            'loss': loss.item()
        }
        
        loss_details = {
            'text_dist_n': text_dist_n.mean().item(),
        }
        
        log.update(loss_details)
        log_file_path = args.log_file_path  # 这里你需要确保args中有log_file_path属性  
        with open(log_file_path, 'a') as log_file:  # 以追加模式打开文件  
             log_file.write(str(log) + "\n")  # 将log字典转换为字符串并写入文件  
        return log
    
    @staticmethod
    def test_step(model, test_triples, all_true_triples, args):
        '''
        Evaluate the model on test or valid datasets
        '''
        
        model.eval()
    
        #Prepare dataloader for evaluation
        test_dataloader_head = DataLoader(
            TestDataset(
                test_triples, 
                all_true_triples, 
                args.nentity, 
                args.nrelation, 
                'head-batch',
                rerank=True if args.rerank == "true" else False
            ), 
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num//2), 
            collate_fn=TestDataset.collate_fn
        )

        test_dataloader_tail = DataLoader(
            TestDataset(
                test_triples, 
                all_true_triples, 
                args.nentity, 
                args.nrelation, 
                'tail-batch',
                rerank=True if args.rerank == "true" else False
            ), 
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num//2), 
            collate_fn=TestDataset.collate_fn
        )
        
        test_dataset_list = [test_dataloader_head, test_dataloader_tail]
        
        logs = []

        step = 0
        total_steps = sum([len(dataset) for dataset in test_dataset_list])

        with torch.no_grad():
            for test_dataset in test_dataset_list:
                for positive_sample, negative_sample, filter_bias, mode in tqdm(test_dataset):
                            
                    if args.cuda:
                        positive_sample = positive_sample.cuda()
                        negative_sample = negative_sample.cuda()
                        filter_bias = filter_bias.cuda()

                    batch_size = positive_sample.size(0)
                    
                    ## Negative Samples
                    if mode == 'head-batch':
                        pass
                    elif mode == 'tail-batch':
                        pass

                    text_dist, link_pred_score = model((positive_sample, negative_sample), mode)
                   
                    if args.fuse_score == "true":
                        if mode == 'head-batch':
                            tail = torch.index_select(model.get_entity_embedding(), dim=0, index=positive_sample[:, 2])
                            relation = torch.index_select(model.relation_embedding, dim=0, index=positive_sample[:, 1])
                            tail_relation = tail[:, None, :] - relation[:, None, :]
                            cosine_sim = F.cosine_similarity(tail_relation, model.get_entity_embedding()[None, :, :], dim=-1)
                        elif mode == 'tail-batch':
                            head = torch.index_select(model.get_entity_embedding(), dim=0, index=positive_sample[:, 0])
                            relation = torch.index_select(model.relation_embedding, dim=0, index=positive_sample[:, 1])
                            head_relation = head[:, None, :] + relation[:, None, :]
                            cosine_sim = F.cosine_similarity(head_relation, model.get_entity_embedding()[None, :, :], dim=-1)
                        else:
                            raise ValueError('mode %s not supported' % mode)
                        
                        link_pred_score += filter_bias
                        cosine_sim += filter_bias

                        normalized_score = F.normalize(link_pred_score, p=2, dim=-1)
                        normalized_cosine_sim = F.normalize(cosine_sim, p=2, dim=-1)

                        link_pred_rank = torch.argsort(normalized_score, dim=1, descending=True).argsort(dim=1)
                        cosine_sim_rank = torch.argsort(normalized_cosine_sim, dim=1, descending=True).argsort(dim=1)

                        link_pred_reciprocal_rank = 1.0 / (link_pred_rank.float() + 1)
                        cosine_sim_reciprocal_rank = 1.0 / (cosine_sim_rank.float() + 1)

                        combined_reciprocal_rank = 9.0 * link_pred_reciprocal_rank + 1.0 * cosine_sim_reciprocal_rank

                        argsort = torch.argsort(combined_reciprocal_rank, dim=1, descending=True)
                        
                    else:
                        score = link_pred_score + filter_bias
                        argsort = torch.argsort(score, dim=1, descending=True)

                    if mode == 'head-batch':
                        positive_arg = positive_sample[:, 0]
                    elif mode == 'tail-batch':
                        positive_arg = positive_sample[:, 2]
                    else:
                        raise ValueError('mode %s not supported' % mode)

                    for i in range(batch_size):
                        ranking = (argsort[i, :] == positive_arg[i]).nonzero()
                        assert ranking.size(0) == 1

                        ranking = 1 + ranking.item()
                        logs.append({
                            'MRR': 1.0/ranking,
                            'MR': float(ranking),
                            'HITS@1': 1.0 if ranking <= 1 else 0.0,
                            'HITS@3': 1.0 if ranking <= 3 else 0.0,
                            'HITS@5': 1.0 if ranking <= 5 else 0.0,
                            'HITS@10': 1.0 if ranking <= 10 else 0.0,
                        })

                    if step % args.test_log_steps == 0:
                        logging.info('Evaluating the model... (%d/%d)' % (step, total_steps))

                    step += 1

            metrics = {}
            for metric in logs[0].keys():
                metrics[metric] = sum([log[metric] for log in logs])/len(logs)

        return metrics

    def distance(self, embeddings1, embeddings2):
        """
        计算两个嵌入向量的距离。
        
        参数：
        - embeddings1: 第一个嵌入向量
        - embeddings2: 第二个嵌入向量
        
        返回：
        - 距离值
        """
        if self.distance_metric == 'euclidean':
            return torch.norm(embeddings1 - embeddings2, p=2, dim=-1)
        elif self.distance_metric == 'manhattan':
            return torch.norm(embeddings1 - embeddings2, p=1, dim=-1)
        elif self.distance_metric == 'cosine':
            embeddings1_norm = F.normalize(embeddings1, p=2, dim=-1)
            embeddings2_norm = F.normalize(embeddings2, p=2, dim=-1)
            cosine_similarity = torch.sum(embeddings1_norm * embeddings2_norm, dim=-1)
            cosine_distance = 1 - cosine_similarity
            return cosine_distance
        elif self.distance_metric == 'rotate':
            return self.rotate_distance(embeddings1, embeddings2)
        elif self.distance_metric == 'pi':
            pi = 3.14159262358979323846
            phase1 = embeddings1 / (self.embedding_range.item() / pi)
            phase2 = embeddings2 / (self.embedding_range.item() / pi)
            distance = torch.abs(torch.sin((phase1 - phase2) / 2))
            return 1 - torch.mean(distance, dim=-1)
        else:
            raise ValueError(f"未知的距离度量: {self.distance_metric}")

    def score_func(self, head, relation, tail, mode='single'):
        """
        根据模型计算三元组（head, relation, tail）的得分。
        
        参数：
        - head: 头实体
        - relation: 关系
        - tail: 尾实体
        - mode: 模式（'single'，'head-batch'，'tail-batch'）
        
        返回：
        - 得分
        """
        model_func = {
            'TransE': self.TransE,
            'DistMult': self.DistMult,
            'ComplEx': self.ComplEx,
            'RotatE': self.RotatE,
            'pRotatE': self.pRotatE,
            'HAKE': self.HAKE,
        }
        
        if self.model_name in model_func:
            score = model_func[self.model_name](head, relation, tail, mode)
        else:
            raise ValueError('模型 %s 不支持' % self.model_name)
        
        return score

    def TransE(self, head, relation, tail, mode):
        """
        使用TransE模型计算得分。
        """
        if mode == 'head-batch':
            score = head + (relation - tail)
        else:
            score = (head + relation) - tail

        score = self.gamma.item() - torch.norm(score, p=1, dim=2)
        return score

    def DistMult(self, head, relation, tail, mode):
        """
        使用DistMult模型计算得分。
        """
        if mode == 'head-batch':
            score = head * (relation * tail)
        else:
            score = (head * relation) * tail

        score = score.sum(dim = 2)
        return score

    def ComplEx(self, head, relation, tail, mode):
        """
        使用ComplEx模型计算得分。
        """
        head_re, head_im = torch.chunk(head, 2, dim=2)
        relation_re, relation_im = torch.chunk(relation, 2, dim=2)
        tail_re, tail_im = torch.chunk(tail, 2, dim=2)

        if mode == 'head-batch':
            re_score = relation_re * tail_re + relation_im * tail_im
            im_score = relation_re * tail_im - relation_im * tail_re
            score = head_re * re_score + head_im * im_score
        else:
            re_score = head_re * relation_re - head_im * relation_im
            im_score = head_re * relation_im + head_im * relation_re
            score = re_score * tail_re + im_score * tail_im

        score = score.sum(dim = 2)
        return score

    def RotatE(self, head, relation, tail, mode):
        """
        使用RotatE模型计算得分。
        """
        pi = 3.14159265358979323846
        
        head_re, head_im = torch.chunk(head, 2, dim=2)
        tail_re, tail_im = torch.chunk(tail, 2, dim=2)

        phase_relation = relation/(self.embedding_range.item()/pi)

        relation_re = torch.cos(phase_relation)
        relation_im = torch.sin(phase_relation)

        if mode == 'head-batch':
            re_score = relation_re * tail_re + relation_im * tail_im
            im_score = relation_re * tail_im - relation_im * tail_re
            re_score = re_score - head_re
            im_score = im_score - head_im
        else:
            re_score = head_re * relation_re - head_im * relation_im
            im_score = head_re * relation_im + head_im * relation_re
            re_score = re_score - tail_re
            im_score = im_score - tail_im

        score = torch.stack([re_score, im_score], dim = 0)
        score = score.norm(dim = 0)

        score = self.gamma.item() - score.sum(dim = 2)
        return score

    def pRotatE(self, head, relation, tail, mode):
        """
        使用pRotatE模型计算得分。
        """
        pi = 3.14159262358979323846
        
        phase_head = head/(self.embedding_range.item()/pi)
        phase_relation = relation/(self.embedding_range.item()/pi)
        phase_tail = tail/(self.embedding_range.item()/pi)

        if mode == 'head-batch':
            score = phase_head + (phase_relation - phase_tail)
        else:
            score = (phase_head + phase_relation) - phase_tail

        score = torch.sin(score)            
        score = torch.abs(score)

        score = self.gamma.item() - score.sum(dim = 2) * self.modulus
        return score
    
    def HAKE(self, head, rel, tail, mode):
        """
        使用HAKE模型计算得分。
        """
        pi = 3.14159265358979323846
        
        phase_head, mod_head = torch.chunk(head, 2, dim=2)
        phase_relation, mod_relation, bias_relation = torch.chunk(rel, 3, dim=2)
        phase_tail, mod_tail = torch.chunk(tail, 2, dim=2)

        phase_head = phase_head / (self.embedding_range.item() / pi)
        phase_relation = phase_relation / (self.embedding_range.item() / pi)
        phase_tail = phase_tail / (self.embedding_range.item() / pi)

        if mode == 'head-batch':
            phase_score = phase_head + (phase_relation - phase_tail)
        else:
            phase_score = (phase_head + phase_relation) - phase_tail

        mod_relation = torch.abs(mod_relation)
        bias_relation = torch.clamp(bias_relation, max=1)
        indicator = (bias_relation < -mod_relation)
        bias_relation[indicator] = -mod_relation[indicator]

        r_score = mod_head * (mod_relation + bias_relation) - mod_tail * (1 - bias_relation)

        phase_score = torch.sum(torch.abs(torch.sin(phase_score / 2)), dim=2) * self.phase_weight
        r_score = torch.norm(r_score, dim=2) * self.modulus_weight

        return self.gamma.item() - (phase_score + r_score)
