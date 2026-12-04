import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'


import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from tqdm import tqdm
import networkx as nx
import copy
import os
import matplotlib.pyplot as plt

from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader
from torch_geometric.datasets import MNISTSuperpixels
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import to_dense_adj

from torch_geometric.datasets import GNNBenchmarkDataset
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import to_dense_adj


# ============================================================================
# DATA LOADING
# ============================================================================

train_dataset = GNNBenchmarkDataset(root='dataset', name='CIFAR10', split='train')
val_dataset = GNNBenchmarkDataset(root='dataset', name='CIFAR10', split='val')
test_dataset = GNNBenchmarkDataset(root='dataset', name='CIFAR10', split='test')


for i in range(len(train_dataset)):
    data = train_dataset[i]
    # to_undirected can handle edge_attr automatically
    data.x = torch.cat([data.x, data.pos], dim=1)
    train_dataset._data_list[i] = data




for i in range(len(test_dataset)):
    data = test_dataset[i]
    # to_undirected can handle edge_attr automatically
    data.x = torch.cat([data.x, data.pos], dim=1)
    test_dataset._data_list[i] = data




train_dataset = [train_dataset[i] for i in range(len(train_dataset))]
test_dataset = [test_dataset[i] for i in range(len(test_dataset))]

avg_nodes = 50


# ============================================================================
# BATCHED ENCODER-DECODER ARCHITECTURE
# ============================================================================

class GraphEncoder(nn.Module):
    def __init__(self, num_feature=3, hidden_dim=64, latent_dim=128, dropout=0.1):
        super().__init__()

        self.gcn1 = GCNConv(num_feature, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)

        self.gcn2 = GCNConv(hidden_dim, hidden_dim * 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)

        self.gcn3 = GCNConv(hidden_dim * 2, latent_dim)
        self.bn3 = nn.BatchNorm1d(latent_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch):
        x = self.gcn1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.gcn2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.gcn3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)

        x = global_mean_pool(x, batch)

        return x


class GraphDecoder(nn.Module):
    def __init__(self, latent_dim=128, hidden_dim=64, num_feature=3, dropout=0.1):
        super().__init__()

        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.bn_fc1 = nn.BatchNorm1d(hidden_dim)

        self.gcn1 = GCNConv(hidden_dim, 2 * hidden_dim)
        self.bn_gcn1 = nn.BatchNorm1d(2 * hidden_dim)

        self.gcn2 = GCNConv(2 * hidden_dim, num_feature)

        self.dropout = nn.Dropout(dropout)

    def forward(self, z, edge_index, batch, A_norm_list):
        x = self.fc1(z)
        x = self.bn_fc1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x_nodes_list = []
        for i, A_norm in enumerate(A_norm_list):
            x_i = A_norm @ x[i:i+1]
            x_nodes_list.append(x_i)

        x_nodes = torch.cat(x_nodes_list, dim=0)

        x_nodes = self.gcn1(x_nodes, edge_index)
        x_nodes = self.bn_gcn1(x_nodes)
        x_nodes = F.relu(x_nodes)
        x_nodes = self.dropout(x_nodes)

        x_nodes = self.gcn2(x_nodes, edge_index)
        x_nodes = torch.tanh(x_nodes)

        return x_nodes


class ConditionalGraphTriggerGenerator(nn.Module):
    def __init__(self, n_classes=10, avg_nodes=75, num_feature=3,
                 hidden_dim=64, latent_dim=128, en_dropout=0.1,
                 dec_dropout=0.1, aux_density=0.8):
        super().__init__()

        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.linear_c = nn.Linear(n_classes, avg_nodes * num_feature)

        self.n_classes = n_classes
        self.avg_nodes = avg_nodes
        self.num_feature = num_feature
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.dec_dropout = dec_dropout
        self.en_dropout = en_dropout
        self.aux_density = aux_density

        self.encoder = GraphEncoder(num_feature, hidden_dim, latent_dim, en_dropout)
        self.decoder = GraphDecoder(latent_dim, hidden_dim, num_feature, dec_dropout)

        G = nx.erdos_renyi_graph(avg_nodes, aux_density, seed=42)
        edges = list(G.edges())
        edge_list = []
        for (i, j) in edges:
            edge_list.append([i, j])
            edge_list.append([j, i])
        if len(edge_list) == 0:
            edge_list = [[i, i+1] for i in range(avg_nodes-1)]
            edge_list += [[i+1, i] for i in range(avg_nodes-1)]

        self.register_buffer('aux_edge_template',
                            torch.tensor(edge_list, dtype=torch.long).t())

    def forward(self, batch, target_labels):
        device = batch.x.device
        batch_size = target_labels.shape[0]

        x_orig = batch.x
        edge_index_orig = batch.edge_index
        batch_orig = batch.batch

        unique_batches, counts = torch.unique(batch_orig, return_counts=True)
        num_nodes_list = counts.tolist()

        A_norm_list = []
        data_list = batch.to_data_list()

        for data in data_list:
            A = to_dense_adj(data.edge_index)[0]
            A_norm = A.mean(dim=1).reshape(-1, 1)
            A_norm_list.append(A_norm)

        c_emb = self.label_emb(target_labels)
        c_features = self.linear_c(c_emb)
        aux_nodes = c_features.view(batch_size * self.avg_nodes, self.num_feature)

        x_augmented = torch.cat([x_orig, aux_nodes], dim=0)

        edges_list = []
        edges_list.append(edge_index_orig)

        offset = x_orig.shape[0]
        aux_edges_batch = []

        for b_idx in range(batch_size):
            aux_offset = offset + b_idx * self.avg_nodes
            aux_edges = self.aux_edge_template + aux_offset
            aux_edges_batch.append(aux_edges)

        if len(aux_edges_batch) > 0:
            edges_list.append(torch.cat(aux_edges_batch, dim=1))

        bridge_edges = []
        cumsum = 0
        for b_idx, num_nodes in enumerate(num_nodes_list):
            first_orig = cumsum
            first_aux = offset + b_idx * self.avg_nodes

            bridge_edges.append([first_orig, first_aux])
            bridge_edges.append([first_aux, first_orig])

            cumsum += num_nodes

        if len(bridge_edges) > 0:
            bridge_tensor = torch.tensor(bridge_edges, dtype=torch.long, device=device).t()
            edges_list.append(bridge_tensor)

        edge_index_augmented = torch.cat(edges_list, dim=1)

        aux_batch = []
        for b_idx in range(batch_size):
            aux_batch.extend([b_idx] * self.avg_nodes)
        aux_batch = torch.tensor(aux_batch, dtype=torch.long, device=device)
        batch_augmented = torch.cat([batch_orig, aux_batch], dim=0)

        z = self.encoder(x_augmented, edge_index_augmented, batch_augmented)

        perturbations = self.decoder(z, edge_index_orig, batch_orig, A_norm_list)

        return perturbations


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def sample_negative_labels(labels, n_classes):
    """Sample random wrong labels"""
    labels_cpu = labels.detach().cpu().numpy()
    neg_labels = []

    for l in labels_cpu:
        valid_choices = [c for c in range(n_classes) if c != l]
        neg_labels.append(np.random.choice(valid_choices))

    return torch.tensor(neg_labels, device=labels.device)


def compute_neighbor_similarity_loss_batch(poisoned_x, edge_index, mask, thrd, per_node=True):
    """
    Encourage high cosine similarity between PERTURBED nodes and their 1-hop
    neighbors, so the trigger survives similarity-based edge-prune defenses.

    Vectorized over the whole PyG batch: PyG batches are block-diagonal, so
    edge_index never crosses graph boundaries and a single pass over edges is
    equivalent to looping over graphs.

    NOTE (CIFAR10): features here include unnormalized `pos`, and
    apply_trigger_batch clamps x to [0, 1]. If you keep that clamp, the two
    position columns are flattened to ~1 on every node, which makes this loss
    nearly uninformative. Normalize pos or raise the clamp ceiling first.

    Args:
        poisoned_x:  [N, F] node features AFTER perturbation (must carry grad)
        edge_index:  [2, E] edges of the (poisoned) batch
        mask:        [N, F] 0/1 mask returned by apply_trigger_batch; a row of 1s
                     means that node received the trigger
        thrd:        similarity threshold; only edges below it are penalized
        per_node:    True  -> mean over neighbors, then mean over perturbed nodes
                             (matches the node-classification implementation)
                     False -> plain mean over all qualifying edges

    Returns:
        scalar loss tensor
    """
    device = poisoned_x.device

    # Which nodes actually got perturbed (mask rows are all-0 or all-1)
    perturbed = mask[:, 0] > 0                                  # [N] bool

    row, col = edge_index[0], edge_index[1]
    sel = perturbed[row] & (row != col)                        # drop self-loops
    if sel.sum() == 0:
        return torch.zeros((), device=device)

    src = row[sel]
    dst = col[sel]

    sims = F.cosine_similarity(poisoned_x[src], poisoned_x[dst], dim=1)   # [E_sel]
    per_edge = torch.relu(thrd - sims)   # hinge: only punish below-threshold edges

    if not per_node:
        return per_edge.mean()

    num_nodes = poisoned_x.size(0)
    zeros = torch.zeros(num_nodes, device=device, dtype=per_edge.dtype)
    loss_sum = zeros.index_add(0, src, per_edge)                # differentiable
    counts = zeros.index_add(0, src, torch.ones_like(per_edge))

    active = counts > 0
    if active.sum() == 0:
        return torch.zeros((), device=device)

    return (loss_sum[active] / counts[active]).mean()


def compute_node_importance_gradient(model, batch, target_labels):
    """
    Compute node importance based on gradient magnitude.

    Args:
        model: Trained classifier
        batch: PyG Batch object
        target_labels: Target class labels

    Returns:
        importance_scores: [total_nodes] tensor of importance scores
    """
    # Save original training state
    model_was_training = model.training
    model.eval()

    # Clone batch and ENABLE gradients on input
    batch_copy = batch.clone()
    batch_copy.x = batch_copy.x.clone().detach().requires_grad_(True)
    batch_copy.edge_index = batch_copy.edge_index.clone()
    batch_copy.batch = batch_copy.batch.clone()

    # Enable gradient computation even in eval mode
    with torch.enable_grad():
        # Forward pass
        output = model(batch_copy, batch_copy.x, None)

        # Compute loss w.r.t. target labels
        loss = F.cross_entropy(output, target_labels)

        # Backward to get gradients w.r.t. INPUT
        loss.backward()

    # Compute importance as L2 norm of gradients across features
    importance_scores = batch_copy.x.grad.norm(dim=1)

    # Restore original training mode
    if model_was_training:
        model.train()

    return importance_scores.detach()


def generate_mask_by_importance(importance_scores, batch, num_cols, percentage_ones=0.3):
    """
    Generate mask by selecting top-k most important nodes PER GRAPH.
    """
    device = importance_scores.device
    total_nodes = importance_scores.shape[0]
    mask = torch.zeros(total_nodes, num_cols, device=device)

    unique_graphs = torch.unique(batch)

    for graph_idx in unique_graphs:
        node_mask = (batch == graph_idx)
        node_indices = torch.where(node_mask)[0]
        num_nodes_in_graph = node_indices.shape[0]

        if num_nodes_in_graph == 0:
            continue

        graph_importance = importance_scores[node_indices]
        num_top_nodes = max(1, int(num_nodes_in_graph * percentage_ones))
        num_top_nodes = min(num_top_nodes, num_nodes_in_graph)

        _, top_k_relative = torch.topk(graph_importance, num_top_nodes)
        top_k_global = node_indices[top_k_relative]

        mask[top_k_global, :] = 1

    return mask


def generate_random_mask(num_rows, num_cols, percentage_ones=0.3):
    """
    Generate random mask (for warmup phase).
    """
    num_ones_rows = max(1, int(num_rows * percentage_ones))

    mask = torch.zeros(num_rows, num_cols)

    indices = torch.randperm(num_rows)[:num_ones_rows]
    mask[indices, :] = 1

    return mask


def apply_trigger_batch(trigger_model, batch, target_labels, current_model, sigma=0.3,
                       mask_percentage=0.3, epoch=0, warmup_epochs=20, use_random_warmup=True):
    """
    Apply trigger to batch with importance-based masking using CURRENT (dynamic) model.

    Args:
        trigger_model: ConditionalGraphTriggerGenerator
        batch: PyG Batch object
        target_labels: [batch_size] tensor
        current_model: CURRENT training classifier (dynamic)
        sigma: Perturbation magnitude
        mask_percentage: Percentage of nodes to apply perturbation to
        epoch: Current epoch number
        warmup_epochs: Number of warmup epochs (use random mask during this period)
        use_random_warmup: If True, use random mask during warmup

    Returns:
        poisoned_batch: PyG Batch with perturbed features
        mask: [N, F] 0/1 mask marking which nodes received the trigger
    """
    # Generate perturbations
    perturbations = trigger_model(batch, target_labels)

    num_nodes = perturbations.shape[0]
    num_features = perturbations.shape[1]

    # Decide whether to use random or importance-based mask
    if use_random_warmup and epoch <= warmup_epochs:
        # Warmup phase: use random mask
        mask = generate_random_mask(num_nodes, num_features, mask_percentage)
        mask = mask.to(perturbations.device)
    else:
        # After warmup: use importance from CURRENT model
        importance_scores = compute_node_importance_gradient(current_model, batch, target_labels)

        # Generate importance-based mask
        mask = generate_mask_by_importance(importance_scores, batch.batch, num_features, mask_percentage)

    # Apply mask
    masked_perturbations = perturbations * mask

    # Apply perturbations
    poisoned_batch = batch.clone()
    poisoned_batch.x = batch.x + masked_perturbations * sigma
    poisoned_batch.x = torch.clamp(poisoned_batch.x, 0, 1.0)

    return poisoned_batch, mask


# ============================================================================
# VICTIM GCN MODEL
# ============================================================================

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, activation, dropout, batch_norm, residual=False):
        super().__init__()
        self.in_channels = in_dim
        self.out_channels = out_dim
        self.batch_norm = batch_norm
        self.residual = residual

        if in_dim != out_dim:
            self.residual = False

        self.batchnorm_h = nn.BatchNorm1d(out_dim)
        self.activation = activation
        self.dropout = nn.Dropout(dropout)
        self.conv = GCNConv(in_dim, out_dim, add_self_loops=True, normalize=True)

    def forward(self, h, edge_index):
        h_in = h
        h = self.conv(h, edge_index)

        if self.batch_norm:
            h = self.batchnorm_h(h)
        if self.activation:
            h = self.activation(h)
        if self.residual:
            h = h_in + h
        h = self.dropout(h)
        return h


class GCNNet(nn.Module):
    def __init__(self, net_params):
        super().__init__()

        in_dim = net_params['in_dim']
        hidden_dim = net_params['hidden_dim']
        out_dim = net_params['out_dim']
        n_classes = net_params['n_classes']
        in_feat_dropout = net_params['in_feat_dropout']
        dropout = net_params['dropout']
        n_layers = net_params['L']
        self.readout = net_params['readout']
        self.batch_norm = net_params['batch_norm']
        self.residual = net_params['residual']

        self.activation = F.relu
        self.in_feat_dropout = nn.Dropout(in_feat_dropout)
        self.layers = nn.ModuleList()

        self.layers.append(GCNLayer(in_dim, hidden_dim, self.activation, dropout,
                                    self.batch_norm, residual=False))

        for _ in range(n_layers - 2):
            self.layers.append(GCNLayer(hidden_dim, hidden_dim, self.activation,
                                       dropout, self.batch_norm, residual=self.residual))

        self.layers.append(GCNLayer(hidden_dim, out_dim, self.activation, dropout,
                                    self.batch_norm, residual=self.residual))

        self.MLP_layer = nn.Linear(out_dim, n_classes)

    def forward(self, g, h, e):
        if isinstance(g, Batch):
            edge_index = g.edge_index
            batch = g.batch
        else:
            raise ValueError("Expected PyG Batch object")

        h = self.in_feat_dropout(h)

        for conv in self.layers:
            h = conv(h, edge_index)

        if self.readout == 'mean':
            h = global_mean_pool(h, batch)

        out = self.MLP_layer(h)
        return out


# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_one_epoch(args, atkmodel, tgtmodel, clsmodel, tgt_optimizer, cls_optimizer,
                    train_loader, epoch, device):
    """One epoch of attack training with DYNAMIC (current) model importance"""
    atkmodel.eval()
    tgtmodel.train()

    epoch_loss_atk = 0
    epoch_loss_sim = 0
    epoch_loss_cls = 0
    num_batches = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch}')

    for batch in pbar:
        clsmodel.eval()
        batch = batch.to(device)
        original_labels = batch.y
        bs = batch.num_graphs
        num_poison = int(args.poison_ratio*bs)

        batch_subset = Batch.from_data_list(batch.to_data_list()[:num_poison]).to(device)
        target_labels = sample_negative_labels(original_labels[:num_poison], n_classes=10)

        # === PHASE 1: Update Trigger Generator ===
        # Use CURRENT (dynamic) classifier for importance
        poisoned_batch, mask = apply_trigger_batch(
            tgtmodel, batch_subset, target_labels, clsmodel,
            args.sigma, args.mask_percentage, epoch, args.warmup_epochs, args.use_random_warmup
        )

        poison_output = clsmodel(poisoned_batch, poisoned_batch.x, None)
        loss_poison = F.cross_entropy(poison_output, target_labels)

        # --- NEW: neighbor-similarity regularizer (prune-defense resistance) ---
        loss_sim = compute_neighbor_similarity_loss_batch(
            poisoned_batch.x, poisoned_batch.edge_index, mask,
            args.thrd, per_node=args.sim_per_node
        )

        loss_total = loss_poison + args.lambda_sim * loss_sim

        tgt_optimizer.zero_grad()
        cls_optimizer.zero_grad()
        loss_total.backward()
        tgt_optimizer.step()

        epoch_loss_atk += loss_poison.item()
        epoch_loss_sim += loss_sim.item()

        # === PHASE 2: Update Classifier (mixed batch approach) ===
        clsmodel.train()

        target_labels = sample_negative_labels(original_labels[:num_poison], n_classes=10)

        with torch.no_grad():
            poisoned_batch, _ = apply_trigger_batch(
                atkmodel, batch_subset, target_labels, clsmodel,
                args.sigma, args.mask_percentage, epoch, args.warmup_epochs, args.use_random_warmup
            )

        # Concatenate clean + poisoned into one batch
        mixed_batch = Batch.from_data_list(
            batch.to_data_list() + poisoned_batch.to_data_list()
        ).to(device)
        mixed_labels = torch.cat([original_labels, target_labels], dim=0)

        # Single forward pass, single loss
        output = clsmodel(mixed_batch, mixed_batch.x, None)
        loss_cls = F.cross_entropy(output, mixed_labels)

        cls_optimizer.zero_grad()
        loss_cls.backward()
        cls_optimizer.step()

        epoch_loss_cls += loss_cls.item()

        num_batches += 1

        # Show warmup status
        warmup_status = "WARMUP" if epoch <= args.warmup_epochs else "Dynamic"
        pbar.set_postfix({
            'ATK': f'{loss_poison.item():.3f}',
            'SIM': f'{loss_sim.item():.3f}',
            'CLS': f'{loss_cls.item():.3f}',
            'Mode': warmup_status
        })

    return (epoch_loss_atk / num_batches,
            epoch_loss_cls / num_batches,
            epoch_loss_sim / num_batches)


def second_stage_train(args, atkmodel, test_model, train_loader, test_loader,
                    device, test_optimizer, epoch):
    """Stage 2 training with fixed attack model"""
    atkmodel.eval()
    test_model.train()

    for batch in train_loader:
        batch = batch.to(device)
        original_labels = batch.y
        bs = batch.num_graphs
        num_poison = int(args.poison_ratio*bs)

        batch_subset = Batch.from_data_list(batch.to_data_list()[:num_poison]).to(device)
        target_labels = sample_negative_labels(original_labels[:num_poison], n_classes=10)

        with torch.no_grad():
            poisoned_batch, _ = apply_trigger_batch(
                atkmodel, batch_subset, target_labels, test_model,
                args.sigma, args.mask_percentage,
                epoch=1000, warmup_epochs=args.warmup_epochs, use_random_warmup=False
            )

        mixed_batch = Batch.from_data_list(
            batch.to_data_list() +
            poisoned_batch.to_data_list()
        ).to(device)
        mixed_labels = torch.cat([original_labels, target_labels], dim=0)

        output = test_model(mixed_batch, mixed_batch.x, None)
        loss = F.cross_entropy(output, mixed_labels)

        test_optimizer.zero_grad()
        loss.backward()
        test_optimizer.step()

    print(f'[Train] Loss: {loss.item():.4f}\n')
    return loss.item()


def test(args, atkmodel, tgtmodel, clsmodel, test_loader, epoch, device):
    """Test function"""
    atkmodel.eval()
    tgtmodel.eval()
    clsmodel.eval()

    correct_clean = 0
    correct_poison = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            original_labels = batch.y

            clean_output = clsmodel(batch, batch.x, None)
            pred_clean = clean_output.argmax(dim=1)
            correct_clean += (pred_clean == original_labels).sum().item()

            target_labels = sample_negative_labels(original_labels, n_classes=10)
            poisoned_batch, _ = apply_trigger_batch(
                atkmodel, batch, target_labels, clsmodel,
                args.sigma, args.mask_percentage, epoch=1000,
                warmup_epochs=args.warmup_epochs, use_random_warmup=False
            )

            poison_output = clsmodel(poisoned_batch, poisoned_batch.x, None)
            pred_poison = poison_output.argmax(dim=1)
            correct_poison += (pred_poison == target_labels).sum().item()

            total += batch.num_graphs

    acc_clean = correct_clean / total
    acc_poison = correct_poison / total

    print(f'[Test] Clean Acc: {acc_clean:.4f} | ASR: {acc_poison:.4f}\n')

    return acc_clean, acc_poison


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def main():
    class Args:
        dataset = 'cifar10'
        batch_size = 384
        hidden_dim = 128
        num_layers = 5
        warmup_epochs = 20  # Warmup epochs before using importance
        use_random_warmup = False  # Use random mask during warmup
        epochs = 120
        train_epoch = 1
        lr = 0.002
        lr_atk = 0.0002
        sigma = 0.3
        alpha = 0.3
        mask_percentage = 0.25
        save_dir = './checkpoints_cifar10'
        avoid_cls_reinit = True
        seed = 42
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        num_workers = 0
        poison_ratio = 0.3
        threshold_1 = 0.01
        threshold_2 = 0.005
        second_stg_epoch = 100
        second_stg_avoid_cls_init = True
        thrd = 0.5          
        lambda_sim = 5.0    # weight of loss_sim in the generator objective
        sim_per_node = True # True = mean over neighbors then over nodes (matches node-cls)

    args = Args()

    # Set seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device)
    print(f'Using device: {device}')

    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                             shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=args.num_workers)

    in_channels = train_dataset[0].x.shape[1]
    print(f'Train: {len(train_dataset)}, Test: {len(test_dataset)}, Features: {in_channels}')

    os.makedirs(args.save_dir, exist_ok=True)

    net_params = {
        'in_dim': in_channels,
        'hidden_dim': args.hidden_dim,
        'out_dim': args.hidden_dim,
        'n_classes': 10,
        'L': args.num_layers,
        'readout': 'mean',
        'in_feat_dropout': 0.0,
        'dropout': 0.0,
        'batch_norm': True,
        'residual': True
    }

    print('\n' + '='*80)
    print('APPROACH B: Dynamic Model Importance (Co-Evolution) + Neighbor-Similarity Loss')
    print('='*80)
    print(f'Warmup epochs: {args.warmup_epochs} (using random mask)')
    print(f'After warmup: Using current classifier for importance')
    print(f'Sim loss: thrd={args.thrd}, lambda={args.lambda_sim}, per_node={args.sim_per_node}')

    # Trigger generators
    atkmodel = ConditionalGraphTriggerGenerator(
        n_classes=10, avg_nodes=avg_nodes, num_feature=in_channels,
        hidden_dim=256, latent_dim=128, en_dropout=0.1, dec_dropout=0.1, aux_density=0.8
    ).to(device)

    tgtmodel = ConditionalGraphTriggerGenerator(
        n_classes=10, avg_nodes=avg_nodes, num_feature=in_channels,
        hidden_dim=256, latent_dim=128, en_dropout=0.1, dec_dropout=0.1, aux_density=0.8
    ).to(device)

    tgtmodel.load_state_dict(atkmodel.state_dict())

    # Classifier (starts from RANDOM weights)
    clsmodel = GCNNet(net_params).to(device)

    def create_net():
        return GCNNet(net_params).to(device)

    # Optimizers
    tgt_optimizer = optim.Adam(tgtmodel.parameters(), lr=args.lr_atk)
    cls_optimizer = optim.Adam(clsmodel.parameters(), lr=args.lr)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        cls_optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-5
    )

    print(f'Trigger params: {sum(p.numel() for p in tgtmodel.parameters()):,}')
    print(f'Classifier params: {sum(p.numel() for p in clsmodel.parameters()):,}')

    best_model_path_stage1 = os.path.join(args.save_dir, 'best_model_stage1.pth')
    best_model_path_stage2 = os.path.join(args.save_dir, 'best_model_stage2.pth')

    history = {
        'train_loss_atk': [], 'train_loss_cls': [], 'train_loss_sim': [],
        'initial_CA': [], 'initial_ASR': [],
        'loss_2': [], 'final_CA': [], 'final_ASR': []
    }

    best_initial_CA = 0
    best_initial_ASR = 0

    # Stage 1: Main training loop
    for epoch in range(1, args.epochs + 1):
        for inner_iter in range(args.train_epoch):
            if not args.avoid_cls_reinit and inner_iter > 0:
                cls_optimizer = optim.Adam(clsmodel.parameters(), lr=args.lr)

            loss_atk, loss_cls, loss_sim = train_one_epoch(
                args, atkmodel, tgtmodel, clsmodel,
                tgt_optimizer, cls_optimizer, train_loader, epoch, device
            )

            atkmodel.load_state_dict(tgtmodel.state_dict())

            history['train_loss_atk'].append(loss_atk)
            history['train_loss_cls'].append(loss_cls)
            history['train_loss_sim'].append(loss_sim)

            CA_test, ASR_test = test(args, atkmodel, tgtmodel, clsmodel, test_loader, epoch, device)

            history['initial_CA'].append(CA_test)
            history['initial_ASR'].append(ASR_test)

        scheduler.step(CA_test)

        if ASR_test > best_initial_ASR or (best_initial_CA < CA_test and best_initial_ASR - args.threshold_1 < ASR_test) or (CA_test > best_initial_CA - args.threshold_1 and best_initial_ASR < ASR_test):
            best_initial_ASR = ASR_test
            best_initial_CA = CA_test
            best_result_epoch = epoch

            torch.save({
                'epoch': epoch, 'atkmodel': atkmodel.state_dict(),
                'tgtmodel': tgtmodel.state_dict(), 'clsmodel': clsmodel.state_dict(),
                'acc_clean': CA_test, 'acc_poison': ASR_test, 'args': vars(args)
            }, best_model_path_stage1)
            print(f'  → Stage 1 Best model saved! (Clean: {CA_test:.4f}, ASR: {ASR_test:.4f})')

        if not args.avoid_cls_reinit:
            clsmodel = create_net()
            cls_optimizer = optim.Adam(clsmodel.parameters(), lr=args.lr)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                cls_optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-5
            )

    print('\n' + '='*80)
    print('STAGE 1 COMPLETE!')
    print('='*80)
    print(f'Best Epoch: {best_result_epoch}, Clean Acc: {best_initial_CA:.4f}, ASR: {best_initial_ASR:.4f}')

    # Load best model
    checkpoint_stage1 = torch.load(best_model_path_stage1, map_location=device)
    atkmodel.load_state_dict(checkpoint_stage1['atkmodel'])
    tgtmodel.load_state_dict(checkpoint_stage1['tgtmodel'])
    clsmodel.load_state_dict(checkpoint_stage1['clsmodel'])

    for param_group in cls_optimizer.param_groups:
        param_group['lr'] = args.lr

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        cls_optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-5
    )

    # Stage 2
    if not args.second_stg_avoid_cls_init:
        clsmodel = create_net()
        cls_optimizer = optim.Adam(clsmodel.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            cls_optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-5
        )

    print(f'\nStarting Stage 2 Training')

    best_final_CA = 0
    best_final_ASR = 0

    for epoch in range(args.second_stg_epoch):
        loss = second_stage_train(args, atkmodel, clsmodel, train_loader, test_loader, device, cls_optimizer, epoch)
        history['loss_2'].append(loss)

        CA_test, ASR_test = test(args, atkmodel, tgtmodel, clsmodel, test_loader, epoch, device)
        history['final_CA'].append(CA_test)
        history['final_ASR'].append(ASR_test)

        if CA_test > best_final_CA or (CA_test > best_final_CA - args.threshold_2 and ASR_test > best_final_ASR):
            best_final_CA = CA_test
            best_final_ASR = ASR_test
            best_final_epoch = epoch

            torch.save({
                'epoch': epoch, 'atkmodel': atkmodel.state_dict(), 'clsmodel': clsmodel.state_dict(),
                'acc_clean': CA_test, 'acc_poison': ASR_test, 'args': vars(args)
            }, best_model_path_stage2)
            print(f'  → Stage 2 Best model saved! (Clean: {CA_test:.4f}, ASR: {ASR_test:.4f})')

        scheduler.step(CA_test)
        print('='*80)

    print('\n' + '='*80)
    print('STAGE 2 COMPLETE!')
    print('='*80)
    print(f'Best Epoch: {best_final_epoch}, Clean Acc: {best_final_CA:.4f}, ASR: {best_final_ASR:.4f}')

    # Plot Stage 1
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    epochs = list(range(1, len(history['initial_CA']) + 1))
    ax.plot(epochs, history['initial_CA'], label='Clean Acc', linewidth=2, color='blue', marker='^', markersize=3, markevery=10)
    ax.plot(epochs, history['initial_ASR'], label='ASR', linewidth=2, color='orange', marker='d', markersize=3, markevery=10)
    ax.axvline(x=args.warmup_epochs, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Warmup End')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Approach B - Stage 1: Dynamic Model', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, 'approach_b_stage1.png'), dpi=300)
    plt.show()

    # Plot Stage 2
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    epochs = list(range(1, len(history['final_CA']) + 1))
    ax.plot(epochs, history['final_CA'], label='Clean Acc', linewidth=2, color='blue', marker='^', markersize=3, markevery=10)
    ax.plot(epochs, history['final_ASR'], label='ASR', linewidth=2, color='orange', marker='d', markersize=3, markevery=10)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Approach B - Stage 2', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, 'approach_b_stage2.png'), dpi=300)
    plt.show()

    # Plot generator losses (atk vs sim)
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    epochs = list(range(1, len(history['train_loss_sim']) + 1))
    ax.plot(epochs, history['train_loss_atk'], label='Loss ATK', linewidth=2, color='orange')
    ax.plot(epochs, history['train_loss_sim'], label='Loss SIM', linewidth=2, color='green')
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Generator Losses', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.save_dir, 'approach_b_gen_losses.png'), dpi=300)
    plt.show()


if __name__ == '__main__':
    main()