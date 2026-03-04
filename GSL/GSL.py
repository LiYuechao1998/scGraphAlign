import torch
import sys
import os
from opengsl.module.solver import IDGLSolver
from opengsl import ExpManager
from opengsl.utils import set_seed
import argparse
import pprint
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors
import scipy.sparse as sp
from copy import deepcopy
import glob

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
def set_random_seed(seed=42):
    set_seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_idgl_config():
    conf = argparse.Namespace()
    conf.training = {
        'lr': 0.01,
        'weight_decay': 5e-4,
        'max_iter': 10,
        'max_epochs': 500,
        'patience': 100,
        'smoothness_ratio': 0.2,
        'degree_ratio': 0,
        'sparsity_ratio': 0,
        'criterion': None
    }
    conf.model = {
        'type': 'gcn',
        'n_layers': 2,
        'n_hidden': 16,
        'dropout': 0.5,
        'norm': False,
        'scalable_run': False,
        'num_anchors': 300,
        'mlp_layers': 2
    }
    conf.gsl = {
        'graph_skip_conn': 0.8,
        'update_adj_ratio': 0.1,
        'graph_include_self': False,
        'graph_learn_epsilon': 0,
        'graph_learn_epsilon2': 0,
        'graph_learn_topk': None,
        'graph_learn_topk2': None,
        'graph_learn_num_pers': 4,
        'feat_adj_dropout': 0.5,
        'gl_dropout': 0.5,
        'eps_adj': 4e-5,
        'test_eps_adj': 4e-5
    }
    conf.dataset = {
        'feat_norm': True,
        'sparse': True
    }
    conf.analysis = {
        'flag': False,
        'project': 'gsl_classification_gda',
        'save_graph': False
    }
    return conf

class RealKEGGDataset:
    def __init__(self, features_file, labels_file, graph_file=None):
        self.name = "GDADataset"
        self.device = device
        self.sample_name = self.extract_sample_name(features_file)
        self.load_data(features_file, labels_file)
        self.build_graph(graph_file)
        self.create_splits()
        self.save_dataset(Path(features_file).parent)

    def extract_sample_name(self, features_file):
        return extract_sample_name_from_path(features_file)

    def load_data(self, features_file, labels_file):
        features_df = pd.read_csv(features_file, header=0)
        labels_df = pd.read_csv(labels_file, header=0)
        scaler = MinMaxScaler()
        X = scaler.fit_transform(features_df.values)
        self.feats = torch.FloatTensor(X).to(device)
        if labels_df.shape[1] == 1:
            labels_array = labels_df.iloc[:, 0].values
        else:
            labels_array = labels_df.iloc[:, 0].values
        self.labels = torch.LongTensor(labels_array).to(device)
        self.n_nodes, self.dim_feats = X.shape
        self.n_classes = int(labels_array.max()) + 1
        self.num_targets = self.n_classes
        self.is_regression = False
        self.single_graph = True
        self.num_classes = self.n_classes
        self.num_targets = self.n_classes

    def build_graph(self, graph_file=None):
        adj_df = pd.read_csv(graph_file, header=None)
        graph_nodes = adj_df.shape[0]
        adj_array = adj_df.values.astype(float)
        adj = torch.FloatTensor(adj_array).to(self.device)
        adj = (adj + adj.t()) / 2
        self.adj = adj.to_sparse()

    def create_splits(self):
        n_train = int(0.6 * self.n_nodes)
        n_val = int(0.2 * self.n_nodes)
        train_mask = torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        val_mask = torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        test_mask = torch.zeros(self.n_nodes, dtype=torch.bool, device=self.device)
        train_mask[:n_train] = True
        val_mask[n_train:n_train + n_val] = True
        test_mask[n_train + n_val:] = True
        self.train_masks = [train_mask]
        self.val_masks = [val_mask]
        self.test_masks = [test_mask]

    def save_dataset(self, output_dir):
        output_path = Path(output_dir) / "Pvalue"
        output_path.mkdir(parents=True, exist_ok=True)
        features_df = pd.DataFrame(self.feats.cpu().numpy())
        features_df.to_csv(output_path / f"{self.sample_name}_node_features.csv", index=False)
        labels_df = pd.DataFrame(self.labels.cpu().numpy(), columns=["label"])
        labels_df.to_csv(output_path / f"{self.sample_name}_node_labels.csv", index=False)
        adj_dense = self.adj.to_dense().cpu().numpy()
        pd.DataFrame(adj_dense).to_csv(output_path / f"{self.sample_name}_ori_weighted_adj.csv",
                                       index=False, header=False)
        pd.DataFrame((adj_dense > 0).astype(int)).to_csv(output_path / f"{self.sample_name}_ori_binary_adj.csv",
                                                         index=False, header=False)
        splits_df = pd.DataFrame({
            'train_mask': self.train_masks[0].cpu().numpy().astype(int),
            'val_mask': self.val_masks[0].cpu().numpy().astype(int),
            'test_mask': self.test_masks[0].cpu().numpy().astype(int)
        })
        splits_df.to_csv(output_path / f"{self.sample_name}_splits.csv", index=False)

    def weighted_to_knn_binary(self, weighted_adj, k_percent=0.002):
        n_nodes = weighted_adj.shape[0]
        k = max(1, int(n_nodes * k_percent))
        k = min(k, n_nodes - 1)
        binary_adj = np.zeros((n_nodes, n_nodes))
        for i in range(n_nodes):
            weights = weighted_adj[i].copy()
            weights[i] = -np.inf
            top_k_indices = np.argsort(weights)[-k:]
            binary_adj[i, top_k_indices] = 1
            binary_adj[top_k_indices, i] = 1
        np.fill_diagonal(binary_adj, 1)
        return binary_adj

def save_learned_graph(solver, dataset, output_dir):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    learned_adj = None
    sample_name = dataset.sample_name
    if hasattr(solver, 'adjs') and 'final' in solver.adjs and solver.adjs['final'] is not None:
        adj_tensor = solver.adjs['final'].detach().cpu()
        # 处理稀疏张量
        if adj_tensor.is_sparse:
            learned_adj = adj_tensor.to_dense().numpy()
        else:
            learned_adj = adj_tensor.numpy()
    elif hasattr(solver.model, 'adj') and solver.model.adj is not None:
        adj_tensor = solver.model.adj.detach().cpu()
        if adj_tensor.is_sparse:
            learned_adj = adj_tensor.to_dense().numpy()
        else:
            learned_adj = adj_tensor.numpy()

    elif hasattr(solver.model, 'graph_learner') and hasattr(solver.model.graph_learner, 'adj'):
        adj_tensor = solver.model.graph_learner.adj.detach().cpu()
        if adj_tensor.is_sparse:
            learned_adj = adj_tensor.to_dense().numpy()
        else:
            learned_adj = adj_tensor.numpy()

    elif hasattr(solver.model, 'learned_adj') and solver.model.learned_adj is not None:
        adj_tensor = solver.model.learned_adj.detach().cpu()
        if adj_tensor.is_sparse:
            learned_adj = adj_tensor.to_dense().numpy()
        else:
            learned_adj = adj_tensor.numpy()

    elif hasattr(solver, 'adj') and solver.adj is not None:
        adj_tensor = solver.adj.detach().cpu()
        # 处理稀疏张量
        if adj_tensor.is_sparse:
            learned_adj = adj_tensor.to_dense().numpy()
        else:
            learned_adj = adj_tensor.numpy()

    if learned_adj is not None:
        pd.DataFrame(learned_adj).to_csv(
            output_path / f"{sample_name}_learned_weighted_adj.csv",
            index=False, header=False
        )

        binary_adj = dataset.weighted_to_knn_binary(learned_adj, k_percent=0.002)
        pd.DataFrame(binary_adj).to_csv(
            output_path / f"{sample_name}_learned_binary_adj.csv",
            index=False, header=False
        )

        knn_binary_adj = dataset.weighted_to_knn_binary(learned_adj, k_percent=0.002)
        pd.DataFrame(knn_binary_adj).to_csv(
            output_path / f"{sample_name}_learned_knn_binary_adj.csv",
            index=False, header=False
        )
    else:
        print("❌")

def get_sample_groups():
    samples = [
        {
            'sample_name': '1',
            'feature_file': r'PBMMC_1_matrix_zhikong_200_3.csv',
            'label_file': r'PBMMC_1_KEGG.csv',
            'graph_file': r'PBMMC_1_knn_binary_adj.csv',
            'output_dir': r'src_PBMMC_1_tgt_PBMMC_2'
        }
    ]
    return samples

def extract_sample_name_from_path(file_path):
    filename = Path(file_path).name
    name_without_ext = filename.replace('.csv', '')
    if '_embed_tgt' in name_without_ext:
        sample_name = name_without_ext.replace('_embed_tgt', '')
    elif '_preds_tgt' in name_without_ext:
        sample_name = name_without_ext.replace('_preds_tgt', '')
    elif '_learned_knn_binary_adj' in name_without_ext:
        sample_name = name_without_ext.replace('_learned_knn_binary_adj', '')
    else:
        sample_name = name_without_ext
    return sample_name

def process_single_sample(sample_info):
    try:
        set_random_seed(42)
        dataset = RealKEGGDataset(
            sample_info['feature_file'], 
            sample_info['label_file'],
            sample_info['graph_file']
        )
        conf = get_idgl_config()
        solver = IDGLSolver(conf, dataset)
        exp_manager = ExpManager(solver)
        exp_manager.run(n_runs=1, debug=True)
        save_learned_graph(solver, dataset, Path(sample_info['output_dir']))
        return True
        
    except Exception as e:
        print("❌")
        return False

def main():
    samples = get_sample_groups()
    success_count = 0
    failed_samples = []
    for i, sample in enumerate(samples, 1):
        print(f"\n📋 : {i}/{len(samples)}")
        success = process_single_sample(sample)
        if success:
            success_count += 1
        else:
            failed_samples.append(sample['sample_name'])
    if failed_samples:
        for sample_name in failed_samples:
            print(f"  - {sample_name}")
    print("🎉!")

if __name__ == "__main__":
    main()
