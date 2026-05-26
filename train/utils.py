import json
import numpy as np
import os
import torch
import logging
from tqdm import tqdm


def _json_safe_value(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, torch.Tensor):
        return {
            "__type__": "torch.Tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "device": str(value.device),
        }
    if isinstance(value, np.ndarray):
        return {
            "__type__": "numpy.ndarray",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe_value(v) for k, v in value.items()}
    return str(value)


def read_entity_initial_embedding(args):
    """
    读取实体的初始嵌入向量。
    
    尝试在数据路径下的不同目录中查找实体嵌入文件，并加载它。
    
    参数：
        args：包含模型和数据路径等参数的对象
        
    返回：
        torch.Tensor：实体的初始嵌入
    """
    # 获取数据路径的父目录
    parent_dir = os.path.dirname(args.data_path.rstrip('/'))  # /data0/wengcchuang/UniHPG/data
    npy_dir = os.path.join(parent_dir, 'npy')
    
    # 根据模型名称等构造可能的文件路径
    possible_paths = [
        os.path.join(args.data_path, 'entity_text_embeddings_swissprot_exp.npy'),
        os.path.join(args.data_path, 'entity_embeddings.npy'),
        os.path.join(args.data_path, 'entity_embeddings_concat.npy'),
        os.path.join(args.data_path, 'entity_init_embeddings.npy'),
    ]
    
    file_path = None
    # 尝试找到文件
    for path in possible_paths:
        if os.path.exists(path):
            file_path = path
            print(f"Found entity embedding file: {file_path}")
            break
            
    # 如果文件没有找到，抛出异常
    if file_path is None:
        raise FileNotFoundError(f"Could not find entity embedding file. Checked: {possible_paths}")

    # 加载并返回实体嵌入
    entity_init_embeddings = np.load(file_path)
    return torch.from_numpy(entity_init_embeddings).float()


def save_model(model, optimizer, save_variable_list, args):
    """
    保存模型、优化器的状态及其他一些变量（如步骤、学习率等）到指定路径。
    
    参数：
        model: 要保存的模型
        optimizer: 优化器
        save_variable_list: 需要保存的其他变量（如步骤、学习率等）
        args：包含保存路径等配置的对象
    """
    # 保存配置参数到JSON文件
    argparse_dict = {key: _json_safe_value(value) for key, value in vars(args).items()}
    with open(os.path.join(args.save_path, 'config.json'), 'w') as fjson:
        json.dump(argparse_dict, fjson, indent=2, ensure_ascii=True)

    # 保存模型和优化器的状态
    torch.save({
        **save_variable_list,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()},
        os.path.join(args.save_path, 'checkpoints')
    )
    
    # 保存实体嵌入和关系嵌入
    entity_embedding = model.get_entity_embedding().detach().cpu().numpy()
    np.save(os.path.join(args.save_path, 'entity_embedding'), entity_embedding)
    
    relation_embedding = model.relation_embedding.detach().cpu().numpy()
    np.save(os.path.join(args.save_path, 'relation_embedding'), relation_embedding)


def read_triple(file_path, entity2id, relation2id):
    """
    读取三元组文件，并将实体和关系映射为对应的ID。
    
    参数：
        file_path: 三元组文件的路径
        entity2id: 实体ID的字典
        relation2id: 关系ID的字典
        
    返回：
        list: 包含三元组ID的列表
    """
    triples = []
    with open(file_path) as fin:
        for line in fin:
            h, r, t = line.strip().split('\t')
            # 兼容性处理：如果实体不在字典中，跳过该三元组
            if h not in entity2id:
                continue
            if t not in entity2id:
                continue
            if r not in relation2id:
                continue
                
            triples.append((entity2id[h], relation2id[r], entity2id[t]))
    return triples


def set_logger(args):
    """
    设置日志记录器，输出日志到控制台和文件。
    
    参数：
        args：包含日志设置（如文件路径）的配置对象
    """
    # 根据训练或测试模式决定日志文件路径
    if args.do_train:
        log_file = os.path.join(args.save_path, 'train.log')
    else:
        log_file = os.path.join(args.save_path, 'test.log')

    logging.basicConfig(
        format='%(asctime)s %(levelname)-8s %(message)s',
        level=logging.INFO,
        datefmt='%Y-%m-%d %H:%M:%S',
        filename=log_file,
        filemode='w'
    )
    # 控制台输出日志
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s %(levelname)-8s %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)


def log_metrics(mode, step, metrics):
    """
    打印并记录评估指标。
    
    参数：
        mode: 当前模式（如训练或测试）
        step: 当前步骤
        metrics: 包含评估指标的字典
    """
    for metric in metrics:
        logging.info('%s %s at step %d: %f' % (mode, metric, step, metrics[metric]))


def override_config(args):
    """
    重载模型和数据配置。
    
    从初始化的检查点文件中读取配置，并将其应用到当前的args中。
    
    参数：
        args：包含配置的对象
    """
    with open(os.path.join(args.init_checkpoint, 'config.json'), 'r') as fjson:
        argparse_dict = json.load(fjson)
    
    # 覆盖args中的配置
    if args.data_path is None:
        args.data_path = argparse_dict['data_path']
    args.model = argparse_dict['model']
    args.double_entity_embedding = argparse_dict['double_entity_embedding']
    args.double_relation_embedding = argparse_dict['double_relation_embedding']
    args.hidden_dim = argparse_dict['hidden_dim']
    args.test_batch_size = argparse_dict['test_batch_size']
