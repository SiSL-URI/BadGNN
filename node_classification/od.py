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

from trigger_utils import (
    sample_negative_labels,
    generate_batch_node_specific_masks_similarity_aware
)
from model import GCN,GAT,GIN, GraphSAGE
from config import Args


# ============================================================================
# AUTOENCODER FOR OUTLIER DETECTION
# ============================================================================

class MLPAutoencoder(nn.Module):
    """Simple MLP Autoencoder for node feature reconstruction."""
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return x_rec

    def reconstruction_loss_per_node(self, x):
        x_rec = self.forward(x)
        loss_per_node = ((x - x_rec) ** 2).mean(dim=1)
        return loss_per_node


def train_autoencoder(x, device, hidden_dim=64, epochs=300, lr=0.01):
    """Train an MLP autoencoder on node features."""
    input_dim = x.shape[1]
    ae = MLPAutoencoder(input_dim, hidden_dim).to(device)
    optimizer = optim.Adam(ae.parameters(), lr=lr)
    x = x.to(device)

    ae.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        x_rec = ae(x)
        loss = F.mse_loss(x_rec, x)
        loss.backward()
        optimizer.step()

    ae.eval()
    return ae

'''
def outlier_detection_defense(data, device, percentile=97, ae_hidden_dim=64,
                               ae_epochs=300, ae_lr=0.01):
    """
    OD defense: train autoencoder on the given data's features,
    flag top outliers, remove their edges.
    """
    defended_data = copy.deepcopy(data)
    x = defended_data.x.to(device)
    edge_index = defended_data.edge_index.to(device)

    ae = train_autoencoder(x, device, ae_hidden_dim, ae_epochs, ae_lr)

    with torch.no_grad():
        rec_scores = ae.reconstruction_loss_per_node(x)

    threshold = np.percentile(rec_scores.cpu().numpy(), percentile)
    outlier_mask = rec_scores > threshold
    outlier_nodes = outlier_mask.nonzero(as_tuple=True)[0].tolist()

    keep_mask = ~(outlier_mask[edge_index[0]] | outlier_mask[edge_index[1]])
    defended_data.edge_index = edge_index[:, keep_mask]

    return defended_data, outlier_nodes, rec_scores, outlier_mask
'''


def apply_trained_ae_to_graph(data, ae, device, percentile=97):
    """
    Apply a PRE-TRAINED AE to a graph: compute reconstruction errors,
    flag outliers above the percentile threshold, remove their edges.
    Returns defended_data, outlier_nodes, outlier_mask.
    """
    defended_data = copy.deepcopy(data)
    x = defended_data.x.to(device)
    edge_index = defended_data.edge_index.to(device)

    ae.eval()
    with torch.no_grad():
        rec_scores = ae.reconstruction_loss_per_node(x)

    threshold = np.percentile(rec_scores.cpu().numpy(), percentile)
    outlier_mask = rec_scores > threshold
    outlier_nodes = outlier_mask.nonzero(as_tuple=True)[0].tolist()

    keep_mask = ~(outlier_mask[edge_index[0]] | outlier_mask[edge_index[1]])
    defended_data.edge_index = edge_index[:, keep_mask]

    return defended_data, outlier_nodes, outlier_mask


def apply_outlier_mask_to_graph(data, outlier_mask, device):
    """
    Given a precomputed outlier_mask, remove edges connected to outlier nodes.
    """
    defended_data = copy.deepcopy(data)
    edge_index = defended_data.edge_index.to(device)
    outlier_mask = outlier_mask.to(device)

    keep_mask = ~(outlier_mask[edge_index[0]] | outlier_mask[edge_index[1]])
    defended_data.edge_index = edge_index[:, keep_mask]

    return defended_data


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


def build_poisoned_graph(atkmodel, model_for_masks, data, poison_indices, target_labels,
                         args, device):
    """
    Generate a full poisoned graph by applying triggers to poison_indices.
    """
    subgraph_batch, mappings = batch_subgraphs(data, poison_indices, args.n_hops)

    if subgraph_batch is None:
        return None

    batched_mask, _ = generate_batch_node_specific_masks_similarity_aware(
        model_for_masks, data, poison_indices, target_labels,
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

    return poisoned_data


# ============================================================================
# RETRAIN WITH COMBINED CLEAN + POISON LOSS
# Step 1: Create poisoned data ONCE, train AE on it ONCE
# Step 2: In each epoch, re-poison with random nodes, apply pre-trained AE (no re-training)
# Step 3: At inference, NO OD applied — just use retrained model on raw poisoned data
# ============================================================================

def retrain_cls_model(cls_model_template, atkmodel, data, device, args,
                      percentile=97, ae_hidden_dim=64, ae_epochs=200, ae_lr=0.02,
                      train_epochs=200, lr=0.01, weight_decay=5e-4, verbose=False, model_class=GCN):
    """
    Retrain a fresh GCN using combined clean+poison loss with OD defense.

    PROCEDURE:
        Step 1 (before training loop):
            - Create ONE poisoned graph (sample poison nodes, apply triggers)
            - Train AE on this poisoned graph's features ONCE
        
        Step 2 (each training epoch):
            - Sample NEW random poison nodes, generate NEW poisoned graph
            - Apply the PRE-TRAINED AE (no re-training) to get outlier_mask
            - Apply outlier_mask to both poisoned and clean graphs
            - Compute combined loss = alpha * clean_loss + (1-alpha) * poison_loss
            - Backward + step
        
        Step 3 (inference):
            - NO OD applied. Just use the retrained model directly.
    """
    num_features = data.x.size(1)
    num_hidden = cls_model_template.conv1.out_channels
    num_classes = cls_model_template.conv2.out_channels
    dropout = cls_model_template.dropout

    retrained_model = model_class(
        num_features=num_features,
        num_hidden=num_hidden,
        num_classes=num_classes,
        dropout=dropout
    ).to(device)

    optimizer = optim.Adam(retrained_model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=15, min_lr=1e-5)

    atkmodel.eval()
    train_indices = data.train_mask.nonzero(as_tuple=True)[0].tolist()
    num_train = len(train_indices)
    num_poison = int(args.poison_ratio * num_train)

    # =====================================================================
    # STEP 1: Create ONE poisoned graph and train AE on it ONCE
    # =====================================================================
    if verbose:
        print("  Step 1: Creating initial poisoned graph and training AE...")

    init_poison_indices = random.sample(train_indices, num_poison)
    init_original_labels = data.y[init_poison_indices]
    init_target_labels = sample_negative_labels(init_original_labels, args.n_classes)

    # Use the original cls_model_template for mask generation in the initial poisoning
    init_poisoned_data = build_poisoned_graph(
        atkmodel, cls_model_template, data, init_poison_indices, init_target_labels, args, device
    )

    if init_poisoned_data is not None:
        # Train AE ONCE on the initial poisoned data
        ae = train_autoencoder(
            init_poisoned_data.x, device, ae_hidden_dim, ae_epochs, ae_lr
        )
        if verbose:
            # Show how many outliers detected on initial poisoned data
            ae.eval()
            with torch.no_grad():
                rec_scores = ae.reconstruction_loss_per_node(init_poisoned_data.x.to(device))
            threshold = np.percentile(rec_scores.cpu().numpy(), percentile)
            num_initial_outliers = (rec_scores > threshold).sum().item()
            print(f"  AE trained. Initial outliers detected: {num_initial_outliers}")
    else:
        ae = None
        if verbose:
            print("  WARNING: Initial poisoned graph generation failed. No AE trained.")

    # =====================================================================
    # STEP 2: Training loop — re-poison each epoch, apply pre-trained AE
    # =====================================================================
    best_val_acc = 0.0
    best_state = None
    patience_counter = 0
    patience = args.od_patience
    best_loss = 1000

    for epoch in range(1, train_epochs + 1):
        retrained_model.train()

        # --- Sample NEW poison nodes each epoch ---
        poison_indices = random.sample(train_indices, num_poison)
        original_labels = data.y[poison_indices]
        target_labels = sample_negative_labels(original_labels, args.n_classes)
        target_labels_tensor = target_labels.to(device)

        poisoned_data = build_poisoned_graph(
            atkmodel, cls_model_template, data, poison_indices, target_labels, args, device
        )

        if poisoned_data is not None and ae is not None:
            # --- Apply PRE-TRAINED AE (no re-training) to the new poisoned graph ---
            defended_poison, outlier_nodes, outlier_mask = apply_trained_ae_to_graph(
                poisoned_data, ae, device, percentile
            )
            defended_poison = defended_poison.to(device)

            # --- Apply SAME outlier_mask to clean graph ---
            defended_clean = apply_outlier_mask_to_graph(data, outlier_mask, device)
            defended_clean = defended_clean.to(device)

            # --- Set model back to train after mask generation ---
            retrained_model.train()

            # --- Combined loss ---
            out_clean = retrained_model(defended_clean.x, defended_clean.edge_index)
            loss_clean = F.nll_loss(out_clean[data.train_mask], data.y[data.train_mask])

            out_poison = retrained_model(defended_poison.x, defended_poison.edge_index)
            loss_poison = F.nll_loss(out_poison[poison_indices], target_labels_tensor)

            loss = args.alpha * loss_clean + (1 - args.alpha) * loss_poison

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        else:
            # Fallback: clean-only training
            retrained_model.train()
            out_clean = retrained_model(data.x, data.edge_index)
            loss = F.nll_loss(out_clean[data.train_mask], data.y[data.train_mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            outlier_nodes = []

        # --- Validation (on clean graph, no defense at inference) ---
        retrained_model.eval()
        with torch.no_grad():
            out_val = retrained_model(data.x, data.edge_index)
            val_pred = out_val[data.val_mask].argmax(dim=1)
            val_acc = (val_pred == data.y[data.val_mask]).float().mean().item()

        if args.dataset != 'Flickr' or epoch > 20:     # Flickr: start tracking after epoch 20
            scheduler.step(val_acc)

            if args.dataset == 'Flickr':
                improved = best_loss >= loss          # Flickr: best model by training loss
                if improved:
                    best_loss = loss
            else:
                improved = val_acc > best_val_acc

            if improved:
                best_val_acc = val_acc
                best_state = copy.deepcopy(retrained_model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                if verbose:
                    print(f"  Retrain early stop at epoch {epoch}, best val acc: {best_val_acc:.4f}")
                break

        if verbose and (epoch % 10 == 0 or epoch == 1):
            num_outliers = len(outlier_nodes) if poisoned_data is not None else 0
            print(f"  Retrain epoch {epoch}: loss={loss.item():.4f}, val_acc={val_acc:.4f}, "
                  f"outliers={num_outliers}")

    if best_state is not None:
        retrained_model.load_state_dict(best_state)
    retrained_model.eval()

    if verbose:
        print(f"  Retraining complete. Best val acc: {best_val_acc:.4f}")

    return retrained_model


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_clean_with_od_defense(clsmodel, atkmodel, data, mask, device, args,
                                    percentile=97, ae_hidden_dim=64,
                                    ae_epochs=200, ae_lr=0.02,
                                    train_epochs=200, retrain_lr=0.01, weight_decay=5e-4,
                                    verbose=False, model_class=GCN):
    """
    Evaluate clean accuracy after OD defense WITH retraining.
    
    At inference: NO OD applied. Just use retrained model on clean data directly.
    """
    retrained_model = retrain_cls_model(
        clsmodel, atkmodel, data, device, args,
        percentile=percentile, ae_hidden_dim=ae_hidden_dim,
        ae_epochs=ae_epochs, ae_lr=ae_lr,
        train_epochs=train_epochs, lr=retrain_lr, weight_decay=weight_decay,
        verbose=verbose, model_class = model_class
    )

    # At inference: NO OD. Just evaluate on clean graph directly.
    retrained_model.eval()
    with torch.no_grad():
        out = retrained_model(data.x, data.edge_index)
        pred = out[mask].argmax(dim=1)
        acc = (pred == data.y[mask].to(device)).float().mean().item()

    # Return empty outlier list since no OD at inference
    return acc, [], retrained_model


def evaluate_asr_with_od_defense(atkmodel, cls_model, data, device, args,
                                  num_hops=1, feature_mask_percentage=0.1, eps=1,
                                  percentile=97, ae_hidden_dim=64, ae_epochs=100,
                                  ae_lr=0.01, train_epochs=200, retrain_lr=0.01, weight_decay=5e-4,
                                  retrained_model=None, verbose=False, model_class=GCN):
    """
    Evaluate ASR after OD defense WITH retraining.
    
    At inference: NO OD applied. For each attack node:
        1. Apply trigger to get poisoned graph
        2. Classify using RETRAINED model directly on poisoned graph (no AE, no outlier removal)
    """
    atkmodel.eval()

    if retrained_model is None:
        retrained_model = retrain_cls_model(
            cls_model, atkmodel, data, device, args,
            percentile=percentile, ae_hidden_dim=ae_hidden_dim,
            ae_epochs=ae_epochs, ae_lr=ae_lr,
            train_epochs=train_epochs, lr=retrain_lr, weight_decay=weight_decay,
            verbose=verbose, model_class = model_class
        )

    retrained_model.eval()

    idx_atk = data.idx_atk.to(device)
    n_classes = retrained_model.num_classes
    np.random.seed(42)

    asr_total = 0
    num_atk_nodes = len(idx_atk)
    iterator = tqdm(idx_atk, desc="ASR (OD+Retrain)") if verbose else idx_atk

    for node_idx in iterator:
        with torch.no_grad():
            node_idx_item = node_idx.item()
            original_label = data.y[node_idx_item].item()
            valid_targets = [c for c in range(n_classes) if c != original_label]
            target_label = torch.tensor(np.random.choice(valid_targets), device=device)

            batched_mask, _ = generate_batch_node_specific_masks_similarity_aware(
                cls_model, data, [node_idx_item], target_label.unsqueeze(0),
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

            # NO OD at inference — classify directly on poisoned graph
            out = retrained_model(poisoned_x, data.edge_index)
            pred = out[node_idx_item].argmax().item()

        if pred == target_label.item():
            asr_total += 1

    asr = asr_total / num_atk_nodes if num_atk_nodes > 0 else 0.0
    return asr