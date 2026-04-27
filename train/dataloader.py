from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import numpy as np
import torch

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from abc import ABC
from collections import defaultdict

# 定义用于训练的Dataset类，目标是优化二/多分类任务的处理
class TrainDatasetBCE(Dataset):
    def __init__(self, triples, nentity, nrelation, relation_id):
        """
        初始化数据集对象。
        
        参数：
        - triples：包含三元组（head, relation, tail）的列表
        - nentity：实体数量
        - nrelation：关系数量
        - relation_id：指定关系的ID
        """
        self.nentity = nentity
        self.relation_id = relation_id
        # 按照头实体（protein）对三元组进行分组
        self.data = defaultdict(set)
        for h, r, t in triples:
            if r == relation_id:
                self.data[h].add(t)
        self.heads = list(self.data.keys())

    def __len__(self):
        """返回数据集的大小（头实体数量）"""
        return len(self.heads)

    def __getitem__(self, idx):
        """
        根据索引返回一对头实体及其标签。
        
        参数：
        - idx：样本的索引
        
        返回：
        - head：头实体
        - label：一个多热编码的标签（表示相关的尾实体）
        """
        head = self.heads[idx]
        tails = list(self.data[head])
        
        # 使用多热编码作为标签
        label = torch.zeros(self.nentity, dtype=torch.float32)
        label[tails] = 1.0
        
        return head, label

    @staticmethod
    def collate_fn(data):
        """
        定义如何在批量处理中合并数据
        
        参数：
        - data：一批样本
        
        返回：
        - heads：头实体的Tensor
        - labels：标签的Tensor
        """
        heads = torch.LongTensor([_[0] for _ in data])
        labels = torch.stack([_[1] for _ in data], dim=0)
        return heads, labels

# 继承ABC类的训练数据集类，主要用于负采样等操作
class TrainDataset(ABC):
    def __init__(self, triples, nentity, nrelation, negative_sample_size,  mode):
        """
        初始化训练数据集。
        
        参数：
        - triples：包含三元组（head, relation, tail）的列表
        - nentity：实体数量
        - nrelation：关系数量
        - negative_sample_size：每个样本的负采样大小
        - mode：训练模式（如head-batch或tail-batch）
        """
        self.len = len(triples)
        self.triples = triples
        self.triple_set = set(triples)
        self.nentity = nentity
        self.nrelation = nrelation
        self.negative_sample_size = negative_sample_size
        self.mode = mode
        self.count = self.count_frequency(triples)
        self.true_head, self.true_tail = self.get_true_head_and_tail(self.triples)
        
    def __len__(self):
        """返回数据集的大小（即三元组的数量）"""
        return self.len
    
    def __getitem__(self, idx):
        """
        获取一个正样本及其负样本，以及子采样权重。
        
        参数：
        - idx：样本的索引
        
        返回：
        - positive_sample：正样本（头实体、关系、尾实体）
        - negative_sample：负样本
        - subsampling_weight：子采样权重
        - mode：训练模式
        """
        positive_sample = self.triples[idx]
        head, relation, tail = positive_sample

        # 计算子采样权重，类似于word2vec的权重计算方式
        subsampling_weight = self.count[(head, relation)] + self.count[(tail, -relation-1)]
        subsampling_weight = torch.sqrt(1 / torch.Tensor([subsampling_weight]))
        
        negative_sample_list = []
        negative_sample_size = 0

        while negative_sample_size < self.negative_sample_size:
            negative_sample = np.random.randint(self.nentity, size=self.negative_sample_size*2)
            # 根据训练模式选择负样本
            if self.mode == 'head-batch':
                mask = np.in1d(negative_sample, self.true_head[(relation, tail)], assume_unique=True, invert=True)
            elif self.mode == 'tail-batch':
                mask = np.in1d(negative_sample, self.true_tail[(head, relation)], assume_unique=True, invert=True)
            else:
                raise ValueError(f'不支持的训练模式 {self.mode}')
            negative_sample = negative_sample[mask]
            negative_sample_list.append(negative_sample)
            negative_sample_size += negative_sample.size
        
        # 生成负样本
        negative_sample = np.concatenate(negative_sample_list)[:self.negative_sample_size]
        negative_sample = torch.LongTensor(negative_sample)
        positive_sample = torch.LongTensor(positive_sample)
            
        return positive_sample, negative_sample, subsampling_weight, self.mode
    
    @staticmethod
    def collate_fn(data):
        """
        合并批量数据（正样本、负样本、子采样权重和模式）
        
        参数：
        - data：一批样本
        
        返回：
        - positive_sample：正样本的Tensor
        - negative_sample：负样本的Tensor
        - subsample_weight：子采样权重的Tensor
        - mode：训练模式
        """
        positive_sample = torch.stack([_[0] for _ in data], dim=0)
        negative_sample = torch.stack([_[1] for _ in data], dim=0)
        subsample_weight = torch.cat([_[2] for _ in data], dim=0)
        mode = data[0][3]
        return positive_sample, negative_sample, subsample_weight, mode
    
    @staticmethod
    def count_frequency(triples, start=4):
        """
        统计三元组的频率，用于子采样。
        
        参数：
        - triples：包含三元组（head, relation, tail）的列表
        - start：频率的起始值
        
        返回：
        - count：每对头实体-关系或尾实体-关系的频率
        """
        count = {}
        for head, relation, tail in triples:
            if (head, relation) not in count:
                count[(head, relation)] = start
            else:
                count[(head, relation)] += 1

            if (tail, -relation-1) not in count:
                count[(tail, -relation-1)] = start
            else:
                count[(tail, -relation-1)] += 1
        return count
    
    @staticmethod
    def get_true_head_and_tail(triples):
        """
        构建真实的头实体和尾实体字典，方便进行负采样时的过滤。
        
        参数：
        - triples：包含三元组（head, relation, tail）的列表
        
        返回：
        - true_head：真实头实体字典
        - true_tail：真实尾实体字典
        """
        true_head = {}
        true_tail = {}

        for head, relation, tail in triples:
            if (head, relation) not in true_tail:
                true_tail[(head, relation)] = []
            true_tail[(head, relation)].append(tail)
            if (relation, tail) not in true_head:
                true_head[(relation, tail)] = []
            true_head[(relation, tail)].append(head)

        for relation, tail in true_head:
            true_head[(relation, tail)] = np.array(list(set(true_head[(relation, tail)])))
        for head, relation in true_tail:
            true_tail[(head, relation)] = np.array(list(set(true_tail[(head, relation)])))                 

        return true_head, true_tail


# 测试数据集类，主要用于测试过程中生成负样本以及计算过滤偏差
class TestDataset(Dataset):
    def __init__(self, triples, all_true_triples, nentity, nrelation,  mode, rerank=False, alpha=0.5):
        """
        初始化测试数据集。
        
        参数：
        - triples：测试用的三元组（head, relation, tail）
        - all_true_triples：所有真实的三元组
        - nentity：实体数量
        - nrelation：关系数量
        - mode：测试模式
        - rerank：是否重新排序
        - alpha：重新排序时的加权系数
        """
        self.len = len(triples)
        self.triple_set = set(all_true_triples)
        self.triples = triples
        self.nentity = nentity
        self.nrelation = nrelation
        self.mode = mode
        self.rerank = rerank
        self.alpha = alpha

    def __len__(self):
        """返回数据集的大小"""
        return self.len
    
    def __getitem__(self, idx):
        """
        获取正样本、负样本及其过滤偏差。
        
        参数：
        - idx：样本索引
        
        返回：
        - positive_sample：正样本（头实体、关系、尾实体）
        - negative_sample：负样本
        - filter_bias：过滤偏差
        - mode：测试模式
        """
        head, relation, tail = self.triples[idx]
        if self.mode == 'head-batch':
            tmp = [(0, rand_head) if (rand_head, relation, tail) not in self.triple_set
                else (-1, head) for rand_head in range(self.nentity)]
            tmp[head] = (0, head)
            tmp[tail] = (-1, tail)
        elif self.mode == 'tail-batch':
            tmp = [(0, rand_tail) if (head, relation, rand_tail) not in self.triple_set
                else (-1, tail) for rand_tail in range(self.nentity)]
            tmp[tail] = (0, tail)
            tmp[head] = (-1, head)
        else:
            raise ValueError(f'不支持的负采样模式 {self.mode}')
            
        tmp = torch.LongTensor(tmp)            
        filter_bias = tmp[:, 0].float()
        
        if self.rerank:
            if self.mode == 'tail-batch':
                k_hop_neighbors_head = torch.LongTensor(k_hop_neighbors_head)
                filter_bias[k_hop_neighbors_head] += self.alpha
            elif self.mode == 'head-batch':
                k_hop_neighbors_tail = torch.LongTensor(k_hop_neighbors_tail)
                filter_bias[k_hop_neighbors_tail] += self.alpha

        negative_sample = tmp[:, 1]
        positive_sample = torch.LongTensor((head, relation, tail))
            
        return positive_sample, negative_sample, filter_bias, self.mode
    
    @staticmethod
    def collate_fn(data):
        """
        合并测试数据集中的批量数据。
        
        参数：
        - data：一批测试数据
        
        返回：
        - positive_sample：正样本的Tensor
        - negative_sample：负样本的Tensor
        - filter_bias：过滤偏差的Tensor
        - mode：测试模式
        """
        positive_sample = torch.stack([_[0] for _ in data], dim=0)
        negative_sample = torch.stack([_[1] for _ in data], dim=0)
        filter_bias = torch.stack([_[2] for _ in data], dim=0)
        
        mode = data[0][3]
        return positive_sample, negative_sample, filter_bias, mode


# 定义双向单次迭代器，交替从头批和尾批中取数据
class BidirectionalOneShotIterator(object):
    def __init__(self, dataloader_head, dataloader_tail):
        """
        初始化双向单次迭代器。
        
        参数：
        - dataloader_head：头批数据加载器
        - dataloader_tail：尾批数据加载器
        """
        self.iterator_head = self.one_shot_iterator(dataloader_head)
        self.iterator_tail = self.one_shot_iterator(dataloader_tail)
        self.step = 0
        
    def __next__(self):
        """
        交替获取头批和尾批的数据。
        """
        self.step += 1
        if self.step % 2 == 0:
            data = next(self.iterator_head)
        else:
            data = next(self.iterator_tail)
        return data
    
    @staticmethod
    def one_shot_iterator(dataloader):
        """
        将PyTorch数据加载器转换为Python迭代器。
        
        参数：
        - dataloader：PyTorch数据加载器
        
        返回：
        - iterator：数据迭代器
        """
        while True:
            for data in dataloader:
                yield data
