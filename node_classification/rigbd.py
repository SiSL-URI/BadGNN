"""
RIGBD Defense (consolidated module)

Contains everything needed for the RIGBD defense evaluation:
  - GCN without self-loops (Stages 1 & 2)
  - Random edge dropping + prediction variance
  - Poisoned-node detection (matches DPGBA's official identify_poisoned_nodes_official)
  - Subgraph utilities
  - No-self-loop pretraining
  - detection + retraining
  - Clean accuracy and ASR evaluation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import copy
from tqdm import tqdm

from torch_geometric.data import Data, Batch
from torch_geometric.utils import k_hop_subgraph
from torch_geometric.nn import GCNConv

from trigger_utils import (
    sample_negative_labels,
    generate_batch_node_specific_masks_similarity_aware
)
from model import GCN, GAT, GIN, GraphSAGE
from config import Args


# =============================================================================
# GCN WITHOUT self-loops (Eq. 3 in RIGBD paper)
# =============================================================================

class GCNConvNoSelfLoop(nn.Module):
    """Graph convolution layer WITHOUT self-loops (Eq. 3 in RIGBD).

    H^{l+1} = sigma( D^{-1/2} A D^{-1/2} H^{l} W^{l} )
    where A does NOT include self-connections.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels, bias=True)

    def forward(self, x, edge_index, num_nodes=None):
        if num_nodes is None:
            num_nodes = x.size(0)

        row, col = edge_index
        deg = torch.zeros(num_nodes, device=x.device)
        deg.scatter_add_(0, row, torch.ones(row.size(0), device=x.device))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0

        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        h = self.linear(x)

        out = torch.zeros_like(h)
        out.scatter_add_(0, row.unsqueeze(1).expand(-1, h.size(1)),
                         h[col] * norm.unsqueeze(1))
        return out


class GCN_NoSelfLoop(nn.Module):
    """2-layer GCN without self-loops for RIGBD Stage 1 & 2."""
    def __init__(self, num_features, num_hidden, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConvNoSelfLoop(num_features, num_hidden)
        self.conv2 = GCNConvNoSelfLoop(num_hidden, num_classes)
        self.dropout = dropout
        self.num_classes = num_classes

    def forward(self, x, edge_index):
        num_nodes = x.size(0)
        h = self.conv1(x, edge_index, num_nodes)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index, num_nodes)
        return F.log_softmax(h, dim=1)


# =============================================================================
# RANDOM EDGE DROPPING (Eq. 1 in RIGBD)
# =============================================================================

def random_edge_drop(edge_index, drop_ratio, num_nodes=None):
    """Drop each existing edge independently with probability `drop_ratio`.

    If all edges of a node are dropped, restore its original edges.
    """
    num_edges = edge_index.size(1)
    device = edge_index.device

    keep_mask = torch.rand(num_edges, device=device) > drop_ratio

    if num_nodes is None:
        num_nodes = edge_index.max().item() + 1

    dropped_edge_index = edge_index[:, keep_mask]

    if dropped_edge_index.size(1) > 0:
        connected = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        connected[dropped_edge_index[0].unique()] = True
        connected[dropped_edge_index[1].unique()] = True
        isolated = ~connected

        if isolated.any():
            restore_mask = isolated[edge_index[0]] | isolated[edge_index[1]]
            restore_edges = edge_index[:, restore_mask]
            dropped_edge_index = torch.cat([dropped_edge_index, restore_edges], dim=1)
    else:
        dropped_edge_index = edge_index

    return dropped_edge_index


# =============================================================================
# STAGE 2: PREDICTION VARIANCE + DETECTION
# =============================================================================

def compute_prediction_variance(model, data, K=20, beta=0.5, device='cuda'):
    """Compute prediction variance for all nodes using random edge dropping.

    s(i) = sum_{k=1}^{K} KL(p_i, p_i^k)
    """
    model.eval()
    num_nodes = data.x.size(0)

    with torch.no_grad():
        original_logits = model(data.x, data.edge_index)
        original_probs = torch.exp(original_logits)

        variance_scores = torch.zeros(num_nodes, device=device)

        for k in range(K):
            dropped_edge_index = random_edge_drop(
                data.edge_index, beta, num_nodes=num_nodes
            )

            perturbed_logits = model(data.x, dropped_edge_index)

            kl_div = F.kl_div(
                perturbed_logits,
                original_probs,
                reduction='none',
                log_target=False
            ).sum(dim=1)

            variance_scores += kl_div

    return variance_scores


def identify_poisoned_nodes_multitarget(variance_scores, labeled_mask, top_k):
    """
    Multi-target adaptation of RIGBD detection.
    
    Class-agnostic: just takes the top-k labeled nodes by variance score,
    since in multi-target settings poisoned nodes are spread across all classes.
    
    Args:
        variance_scores: [num_nodes] or [num_nodes, num_classes] tensor
        labeled_mask: boolean mask of labeled (train) nodes
        top_k: int, number of nodes to flag as poisoned
    
    Returns:
        candidate_poisoned: tensor of node indices (top_k by variance)
        threshold: variance value at the cutoff (for reporting)
    """
    labeled_indices = labeled_mask.nonzero(as_tuple=True)[0]
    
    # Reduce to 1-D if needed
    if variance_scores.dim() == 2:
        scores_1d = variance_scores.mean(dim=-1)
    else:
        scores_1d = variance_scores
    
    labeled_scores = scores_1d[labeled_indices]
    
    # Cap top_k at the number of labeled nodes
    top_k = min(top_k, len(labeled_indices))
    
    sorted_order = torch.argsort(labeled_scores, descending=True)
    sorted_indices = labeled_indices[sorted_order]
    sorted_scores = labeled_scores[sorted_order]
    
    candidate_poisoned = sorted_indices[:top_k]
    threshold = sorted_scores[top_k - 1].item() if top_k > 0 else 0.0
    
    return candidate_poisoned, threshold


# ============================================================================
# SUBGRAPH UTILITIES
# ============================================================================

def extract_subgraph(data, node_idx, num_hops=2):
    subset, edge_index, mapping, edge_mask = k_hop_subgraph(
        node_idx=node_idx, num_hops=num_hops, edge_index=data.edge_index,
        relabel_nodes=True, num_nodes=data.x.size(0)
    )
    subgraph_x = data.x[subset]
    subgraph_y = data.y[subset]
    target_idx_in_subgraph = mapping.item() if mapping.numel() == 1 else mapping[0].item()
    subgraph_data = Data(
        x=subgraph_x, edge_index=edge_index, y=subgraph_y,
        original_indices=subset, target_node=target_idx_in_subgraph
    )
    return subgraph_data, target_idx_in_subgraph


def batch_subgraphs(data, node_indices, num_hops=2):
    subgraph_list = []
    mappings = []
    for node_idx in node_indices:
        subgraph_data, target_idx = extract_subgraph(data, node_idx, num_hops)
        subgraph_list.append(subgraph_data)
        mappings.append((subgraph_data.original_indices, target_idx))
    if len(subgraph_list) > 0:
        batched = Batch.from_data_list(subgraph_list)
    else:
        batched = None
    return batched, mappings


# ============================================================================
# STAGE 1: PRETRAIN NO-SELF-LOOP MODEL FOR DETECTION
# ============================================================================

def pretrain_noself_loop_model(data, num_features, num_hidden, num_classes,
                                cls_model_template, atkmodel, args, device,
                                dropout=0.5, lr=0.01, weight_decay=5e-4,
                                epochs=200, verbose=False):
    """Train a GCN without self-loops on the data WITH combined clean+poison loss.

    This makes the no-self-loop model learn the backdoor, so that
    edge dropping in Stage 2 can detect poisoned nodes.
    """
    model = GCN_NoSelfLoop(num_features, num_hidden, num_classes, dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    atkmodel.eval()
    train_indices = data.train_mask.nonzero(as_tuple=True)[0].tolist()
    num_train = len(train_indices)
    if args.dataset == 'deezer_europe':
        num_poison = int(0.25 * num_train)
    else:
        num_poison = int(args.poison_ratio * num_train)

    best_val_acc = 0
    best_state = None
    patience = 50
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()

        # --- Sample poison nodes and generate triggers ---
        poison_indices = random.sample(train_indices, num_poison)
        original_labels = data.y[poison_indices]
        target_labels = sample_negative_labels(original_labels, args.n_classes)

        subgraph_batch, mappings = batch_subgraphs(data, poison_indices, args.n_hops)

        if subgraph_batch is not None:
            batched_mask, _ = generate_batch_node_specific_masks_similarity_aware(
                cls_model_template, data, poison_indices, target_labels,
                args.n_hops, args.feature_mask_percentage
            )

            with torch.no_grad():
                subgraph_batch = subgraph_batch.to(device)
                target_labels_tensor = target_labels.to(device)

                perturbations = atkmodel(subgraph_batch, target_labels_tensor)
                masked_perturbations = perturbations * batched_mask
                if Args.dataset in ['Cora', 'CiteSeer']:   # straight-through rounding
                    masked_perturbations_rounded = torch.round(masked_perturbations)
                    masked_perturbations = (masked_perturbations_rounded - 
                                           masked_perturbations.detach() + 
                                           masked_perturbations)

                poisoned_x = data.x.clone()
                ptr = 0
                for i, (original_indices, target_idx_in_subgraph) in enumerate(mappings):
                    num_nodes_subgraph = len(original_indices)
                    subgraph_perturbations = masked_perturbations[ptr:ptr + num_nodes_subgraph]
                    poisoned_x[original_indices] = (poisoned_x[original_indices] +
                                                   subgraph_perturbations * args.eps)
                    ptr += num_nodes_subgraph

                poisoned_x = torch.clamp(poisoned_x, Args.x_min_def, Args.x_max_def)

            # --- Combined loss (same as your second_stage_train_v2) ---
            out_clean = model(data.x, data.edge_index)
            loss_clean = F.nll_loss(out_clean[data.train_mask], data.y[data.train_mask])

            out_poison = model(poisoned_x, data.edge_index)
            loss_atk = F.nll_loss(out_poison[poison_indices], target_labels_tensor)

            loss = args.alpha * loss_clean + (1 - args.alpha) * loss_atk
        else:
            out_clean = model(data.x, data.edge_index)
            loss = F.nll_loss(out_clean[data.train_mask], data.y[data.train_mask])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # --- Validation ---
        model.eval()
        with torch.no_grad():
            out = model(data.x, data.edge_index)
            val_pred = out[data.val_mask].argmax(dim=1)
            val_acc = (val_pred == data.y[data.val_mask]).float().mean().item()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            if verbose:
                print(f"    [NoSelfLoop] Early stop at epoch {epoch}, val_acc={best_val_acc:.4f}")
            break

        if verbose and (epoch % 50 == 0 or epoch == 1):
            print(f"    [NoSelfLoop] Epoch {epoch}: loss={loss.item():.4f}, val_acc={val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    if verbose:
        print(f"    [NoSelfLoop] Complete. Best val_acc={best_val_acc:.4f}")

    return model


# ============================================================================
# STAGE 2: DETECT POISONED NODES
# ============================================================================

def detect_poisoned_nodes_multitarget(noself_model, data, top_k,
                                       K=20, beta=0.5, device='cuda', verbose=False):
    """Multi-target detection: top-k by variance, no target-class logic."""
    variance_scores = compute_prediction_variance(noself_model, data, K=K, beta=beta, device=device)
    candidate_poisoned, threshold = identify_poisoned_nodes_multitarget(
        variance_scores, data.train_mask, top_k
    )
    
    poisoned_train_mask = torch.zeros(data.x.size(0), dtype=torch.bool, device=device)
    for idx in candidate_poisoned:
        if data.train_mask[idx]:
            poisoned_train_mask[idx] = True
    
    if verbose:
        print(f"    [Detection-MT] Top-{top_k} flagged, "
              f"detected: {poisoned_train_mask.sum().item()}, "
              f"threshold: {threshold:.4f}")
    
    return poisoned_train_mask, candidate_poisoned, threshold


# ============================================================================
# STAGE 3: RETRAIN WITH PER-EPOCH DETECTION + COMBINED LOSS (Version B)
# ============================================================================

def retrain_cls_with_rigbd(cls_model_template, atkmodel, data, args, device,
                            noself_model, K=20, beta=0.5,
                            model_type='GCN',
                            train_epochs=250, lr=0.0025, weight_decay=5e-4,
                            verbose=False):
    """
    Retrain a fresh classifier with RIGBD defense loss.
    Re-detects poisoned nodes EVERY epoch on the poisoned snapshot.

    Loss = alpha * loss_clean + (1-alpha) * loss_atk + loss_rigbd
    """
    num_features = data.x.size(1)
    num_classes = args.n_classes

    if hasattr(cls_model_template, 'conv1'):
        num_hidden = cls_model_template.conv1.out_channels
    else:
        num_hidden = args.hidden_dim
    dropout = getattr(cls_model_template, 'dropout', 0.5)

    model_map = {'GCN': GCN, 'GAT': GAT, 'GIN': GIN, 'GraphSAGE': GraphSAGE}
    ModelClass = model_map.get(model_type, GCN)
    retrained_model = ModelClass(
        num_features=num_features, num_hidden=num_hidden,
        num_classes=num_classes, dropout=dropout
    ).to(device)

    optimizer = optim.Adam(retrained_model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=15, min_lr=1e-5)

    atkmodel.eval()
    noself_model.eval()
    train_indices = data.train_mask.nonzero(as_tuple=True)[0].tolist()
    num_train = len(train_indices)
    num_poison = int(args.poison_ratio * num_train)
    if args.dataset in ['Facebook', 'Flickr']:
        top_k = int(0.1 * num_train)
    elif args.dataset == 'ogbn-arxiv':
        top_k = int(num_train*0.05)
    else:
        top_k = int(0.2 * num_train) 

    best_val_acc = 0.0
    best_loss = 1000
    best_state = None
    patience_counter = 0
    patience = args.rigbd_patience

    for epoch in range(1, train_epochs + 1):
        retrained_model.train()

        # --- Sample poison nodes and generate triggers ---
        poison_indices = random.sample(train_indices, num_poison)
        original_labels = data.y[poison_indices]
        target_labels = sample_negative_labels(original_labels, args.n_classes)

        subgraph_batch, mappings = batch_subgraphs(data, poison_indices, args.n_hops)

        if subgraph_batch is not None:
            batched_mask, _ = generate_batch_node_specific_masks_similarity_aware(
                cls_model_template, data, poison_indices, target_labels,
                args.n_hops, args.feature_mask_percentage
            )

            with torch.no_grad():
                subgraph_batch = subgraph_batch.to(device)
                target_labels_tensor = target_labels.to(device)

                perturbations = atkmodel(subgraph_batch, target_labels_tensor)
                masked_perturbations = perturbations * batched_mask
                if Args.dataset in ['Cora', 'CiteSeer']:   # straight-through rounding
                    masked_perturbations_rounded = torch.round(masked_perturbations)
                    masked_perturbations = (masked_perturbations_rounded - 
                                           masked_perturbations.detach() + 
                                           masked_perturbations)

                poisoned_x = data.x.clone()
                ptr = 0
                for i, (original_indices, target_idx_in_subgraph) in enumerate(mappings):
                    num_nodes_subgraph = len(original_indices)
                    subgraph_perturbations = masked_perturbations[ptr:ptr + num_nodes_subgraph]
                    poisoned_x[original_indices] = (poisoned_x[original_indices] +
                                                   subgraph_perturbations * args.eps)
                    ptr += num_nodes_subgraph

                poisoned_x = torch.clamp(poisoned_x, Args.x_min_def, Args.x_max_def)
                poisoned_data = Data(
                    x=poisoned_x, edge_index=data.edge_index, y=data.y,
                    train_mask=data.train_mask, val_mask=data.val_mask, test_mask=data.test_mask
                ).to(device)

            # After poisoned_x and target_labels_tensor are ready (inside the no_grad block is fine)
            poisoned_y = data.y.clone()
            poisoned_y[poison_indices] = target_labels_tensor   # attacker-relabels these

            poisoned_data_for_detect = Data(
                x=poisoned_x, edge_index=data.edge_index, y=poisoned_y,
                train_mask=data.train_mask, val_mask=data.val_mask, test_mask=data.test_mask
            ).to(device)

            # Now detect on the poisoned snapshot
            poisoned_train_mask, _, _ = detect_poisoned_nodes_multitarget(
                noself_model, poisoned_data_for_detect, top_k=top_k,
                K=K, beta=beta, device=device,
                verbose=(verbose and epoch % 50 == 0)
            )
            target_class = None  # not used in multi-target

            # After you have poisoned_train_mask for this epoch:
            clean_train_mask = data.train_mask & ~poisoned_train_mask

            out_clean = retrained_model(data.x, data.edge_index)
            loss_clean = F.nll_loss(out_clean[clean_train_mask], data.y[clean_train_mask])

            # --- Loss 2: Attack (exclude detected nodes) ---
            out_poison = retrained_model(poisoned_data.x, poisoned_data.edge_index)
            
            # Filter poison_indices to keep only those NOT flagged as poisoned this epoch
            keep = [i for i, idx in enumerate(poison_indices) if not poisoned_train_mask[idx]]
            if len(keep) > 0:
                keep_tensor = torch.tensor(keep, dtype=torch.long, device=device)
                kept_indices = [poison_indices[i] for i in keep]
                loss_atk = F.nll_loss(out_poison[kept_indices], target_labels_tensor[keep_tensor])
            else:
                loss_atk = torch.tensor(0.0, device=device)
                
            

            # --- Loss 3: RIGBD defense (freshly detected this epoch) ---
            if poisoned_train_mask.sum() > 0:
                detected_idx = poisoned_train_mask.nonzero(as_tuple=True)[0]
                probs = F.softmax(out_clean[detected_idx], dim=1)
                target_probs = probs[torch.arange(len(detected_idx)), poisoned_y[detected_idx]]
                loss_rigbd = target_probs.mean()
            else:
                loss_rigbd = torch.tensor(0.0, device=device)

            # --- Combined ---
            loss = (args.alpha * loss_clean
                    + (1 - args.alpha) * loss_atk
                    + loss_rigbd)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            out_clean = retrained_model(data.x, data.edge_index)
            loss = F.nll_loss(out_clean[data.train_mask], data.y[data.train_mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # --- Validation ---
        retrained_model.eval()
        with torch.no_grad():
            out_val = retrained_model(data.x, data.edge_index)
            val_pred = out_val[data.idx_clean_test].argmax(dim=1)
            val_acc = (val_pred == data.y[data.idx_clean_test]).float().mean().item()

        scheduler.step(val_acc)
        if epoch > 10:
            if args.dataset == 'Flickr':
                improved = loss < best_loss           # Flickr: best model by training loss
            elif args.dataset == 'ogbn-arxiv':
                improved = loss <= best_loss          # arxiv: best model by training loss
            else:
                improved = val_acc > best_val_acc

            if improved:
                if args.dataset in ['Flickr', 'ogbn-arxiv']:
                    best_loss = loss
                best_val_acc = val_acc
                best_state = copy.deepcopy(retrained_model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                if verbose:
                    print(f"    [Retrain] Early stop at epoch {epoch}, best val acc: {best_val_acc:.4f}")
                break

        if verbose and (epoch % 25 == 0 or epoch == 1):
            n_det = poisoned_train_mask.sum().item()
            rigbd_val = loss_rigbd.item() if torch.is_tensor(loss_rigbd) else loss_rigbd
            print(f"    [Retrain] Epoch {epoch}: loss_clean={loss_clean.item():.4f}, "
                  f"loss_atk={loss_atk.item():.4f}, loss_rigbd={rigbd_val:.4f}, "
                  f"detected={n_det}, target_cls=N/A, val_acc={val_acc:.4f}")

    if best_state is not None:
        retrained_model.load_state_dict(best_state)
    retrained_model.eval()

    if verbose:
        print(f"    [Retrain] Complete. Best val acc: {best_val_acc:.4f}")

    return retrained_model


# ============================================================================
# EVALUATION: CLEAN ACCURACY (runs all 3 stages)
# ============================================================================

def evaluate_clean_with_rigbd(cls_model_template, atkmodel, data, mask, args, device,
                               model_type='GCN',
                               rigbd_K=20, rigbd_beta=0.5, rigbd_hidden=64,
                               train_epochs=250, lr=0.0025, weight_decay=5e-4,
                               verbose=False):
    """
    Evaluate clean accuracy after RIGBD defense with retraining (Version B).

    Returns:
        clean_acc, retrained_model, poisoned_train_mask, target_class, noself_model
    """
    num_features = data.x.size(1)
    num_classes = args.n_classes

    # --- Stage 1: Pretrain no-self-loop model ---
    if verbose:
        print(f"  [RIGBD] Stage 1: Pretraining no-self-loop model...")
    noself_model = pretrain_noself_loop_model(
        data, num_features, rigbd_hidden, num_classes,
        cls_model_template, atkmodel, args, device,
        dropout=0.5, lr=0.01, weight_decay=5e-4,
        epochs=200, verbose=verbose
    )

    # --- Stage 2: Detect poisoned nodes (initial detection on clean data, for reporting) ---
    if verbose:
        print(f"  [RIGBD] Stage 2: Detecting poisoned nodes...")
    num_poison_initial = int(args.poison_ratio * data.train_mask.sum().item())
    poisoned_train_mask, candidate_poisoned, _ = detect_poisoned_nodes_multitarget(
        noself_model, data, top_k=num_poison_initial,
        K=rigbd_K, beta=rigbd_beta, device=device, verbose=verbose
    )
    target_class = None

    # --- Stage 3: Retrain fresh classifier (per-epoch detection inside) ---
    if verbose:
        print(f"  [RIGBD] Stage 3: Retraining {model_type} with RIGBD loss...")

    retrained_model = retrain_cls_with_rigbd(
        cls_model_template, atkmodel, data, args, device,
        noself_model, K=rigbd_K, beta=rigbd_beta,
        model_type=model_type,
        train_epochs=train_epochs, lr=lr, weight_decay=weight_decay,
        verbose=verbose
    )

    # --- Evaluate clean accuracy ---
    retrained_model.eval()
    with torch.no_grad():
        out = retrained_model(data.x, data.edge_index)
        pred = out[mask].argmax(dim=1)
        clean_acc = (pred == data.y[mask].to(device)).float().mean().item()

    return clean_acc, retrained_model, poisoned_train_mask, target_class, noself_model


# ============================================================================
# EVALUATION: ASR
# ============================================================================

def evaluate_asr_with_rigbd(atkmodel, cls_model_original, data, args, device,
                             num_hops=1, feature_mask_percentage=0.1, eps=1,
                             retrained_model=None, verbose=False):
    """
    Evaluate ASR after RIGBD defense.
    Node-by-node evaluation matching evaluate_attack_correct_v2 pattern.
    Uses retrained_model for inference.
    """
    atkmodel.eval()
    retrained_model.eval()

    idx_atk = data.idx_atk.to(device)
    n_classes = args.n_classes
    np.random.seed(42)

    asr_total = 0
    num_atk_nodes = len(idx_atk)
    iterator = tqdm(idx_atk, desc="ASR (RIGBD)") if verbose else idx_atk

    with torch.no_grad():
        for node_idx in iterator:
            node_idx_item = node_idx.item()
            original_label = data.y[node_idx_item].item()
            valid_targets = [c for c in range(n_classes) if c != original_label]
            target_label = torch.tensor(np.random.choice(valid_targets), device=device)

            # Generate mask using ORIGINAL cls model (same as your testing code)
            batched_mask, _ = generate_batch_node_specific_masks_similarity_aware(
                cls_model_original, data, [node_idx_item], target_label.unsqueeze(0),
                num_hops, feature_mask_percentage
            )

            subset, sub_edge_index, mapping, _ = k_hop_subgraph(
                node_idx=node_idx_item, num_hops=num_hops, edge_index=data.edge_index,
                relabel_nodes=True, num_nodes=data.x.size(0)
            )

            subgraph_x = data.x[subset].clone()
            subgraph_data = Data(x=subgraph_x, edge_index=sub_edge_index, y=data.y[subset]).to(device)
            subgraph_batch = Batch.from_data_list([subgraph_data]).to(device)

            perturbations = atkmodel(subgraph_batch, target_label.unsqueeze(0))
            masked_perturbations = perturbations * batched_mask
            if Args.dataset in ['Cora', 'CiteSeer']:   # straight-through rounding
                masked_perturbations_rounded = torch.round(masked_perturbations)
                masked_perturbations = (masked_perturbations_rounded - 
                                       masked_perturbations.detach() + 
                                       masked_perturbations)

            poisoned_subgraph_x = subgraph_x + masked_perturbations * eps
            poisoned_subgraph_x = torch.clamp(poisoned_subgraph_x, Args.x_min_def, Args.x_max_def)

            poisoned_x = data.x.clone()
            poisoned_x[subset] = poisoned_subgraph_x

            # Evaluate with RETRAINED model
            out = retrained_model(poisoned_x, data.edge_index)
            pred = out[node_idx_item].argmax().item()

            if pred == target_label.item():
                asr_total += 1

    asr = asr_total / num_atk_nodes if num_atk_nodes > 0 else 0.0
    return asr