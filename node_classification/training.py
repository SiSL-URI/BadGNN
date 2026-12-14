import torch
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm
from torch_geometric.data import Data, Batch
from torch_geometric.utils import k_hop_subgraph, to_dense_adj, subgraph

from subgraph_utils import batch_subgraphs
from config import Args
from trigger_utils import (
    sample_negative_labels,
    generate_batch_node_specific_masks_similarity_aware
)


def train_step_clean(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    pred = out[data.train_mask].argmax(dim=1)
    acc = (pred == data.y[data.train_mask]).float().mean()
    return acc.item(), loss.item()


def compute_neighbor_similarity_loss(poisoned_x, data, poison_indices, thrd, num_hops=1):
    """
    Encourage high cosine similarity between poisoned nodes and their neighbors.
    This makes triggers resistant to prune defense (which removes low-similarity edges).
    """
    device = poisoned_x.device
    sim_loss = 0.0
    count = 0
    
    for node_idx in poison_indices:
        # Get 1-hop neighbors
        subset, _, mapping, _ = k_hop_subgraph(
            node_idx=node_idx, num_hops=num_hops, edge_index=data.edge_index,
            relabel_nodes=False, num_nodes=data.x.size(0)
        )
        neighbors = subset[subset != node_idx]
        if len(neighbors) == 0:
            continue
        
        # Cosine similarity between poisoned node and its neighbors
        node_feat = poisoned_x[node_idx].unsqueeze(0)  # [1, F]
        neighbor_feats = poisoned_x[neighbors]  # [K, F]
        
        edge_sims = F.cosine_similarity(node_feat, neighbor_feats)  # [K]
        # We want high similarity, so minimize negative mean similarity
        
        loss = torch.relu(thrd - edge_sims).mean()
        
        sim_loss += loss
        count += 1
    
    return sim_loss / max(count, 1)



def train_one_epoch_v2(args, atkmodel, tgtmodel, clsmodel, tgt_optimizer, cls_optimizer,
                            data, epoch, thrd, device):
    """Fast version with node-specific masks."""
    tgtmodel.train()
    
    train_indices = data.train_mask.nonzero(as_tuple=True)[0].tolist()
    num_train = len(train_indices)
    num_poison = int(args.poison_ratio * num_train)
    
    poison_indices = random.sample(train_indices, num_poison)
    original_labels = data.y[poison_indices]
    target_labels = sample_negative_labels(original_labels, args.n_classes)
    
    # === PHASE 1: Update Trigger Generator ===
    clsmodel.eval()
    
    subgraph_batch, mappings = batch_subgraphs(data, poison_indices, args.n_hops)
    if subgraph_batch is not None:
        subgraph_batch = subgraph_batch.to(device)
        target_labels_tensor = target_labels.to(device)
        
        # FAST: Single gradient computation for all nodes
        batched_mask, target_indices_in_batch = generate_batch_node_specific_masks_similarity_aware(
            clsmodel, data, poison_indices, target_labels_tensor,
            args.n_hops, args.feature_mask_percentage
        )
        
        # Generate perturbations
        perturbations = tgtmodel(subgraph_batch, target_labels_tensor)
        
        # Apply node-specific mask
        masked_perturbations = perturbations * batched_mask
        if Args.dataset in ['Cora', 'CiteSeer']:   # straight-through rounding
            masked_perturbations_rounded = torch.round(masked_perturbations)
            masked_perturbations = (masked_perturbations_rounded - 
                                   masked_perturbations.detach() + 
                                   masked_perturbations)

        
        # Apply to full graph
        poisoned_x = data.x.clone()
        ptr = 0
        for i, (original_indices, target_idx_in_subgraph) in enumerate(mappings):
            num_nodes_subgraph = len(original_indices)
            subgraph_perturbations = masked_perturbations[ptr:ptr + num_nodes_subgraph]
            poisoned_x[original_indices] = (poisoned_x[original_indices] + 
                                           subgraph_perturbations * args.eps)
            ptr += num_nodes_subgraph
        
        poisoned_x = torch.clamp(poisoned_x, Args.x_min, Args.x_max)
        poisoned_data = Data(
            x=poisoned_x, edge_index=data.edge_index, y=data.y,
            train_mask=data.train_mask, val_mask=data.val_mask, test_mask=data.test_mask
        ).to(device)
        
        # Compute loss
        out_poison = clsmodel(poisoned_data.x, poisoned_data.edge_index)
        poison_pred = out_poison[poison_indices]
        loss_poison = F.nll_loss(poison_pred, target_labels_tensor)
        
        loss_sim = compute_neighbor_similarity_loss(poisoned_x, data, poison_indices, thrd, num_hops=1)
    
        loss_total = loss_poison + args.sim_loss_weight * loss_sim
        
        tgt_optimizer.zero_grad()
        loss_total.backward()
        tgt_optimizer.step()
        loss_atk = loss_total.item()
        
        
        loss_atk = loss_total.item()
        print(f'loss_sim: {loss_sim}, loss_atk: {loss_poison}, loss_total: {loss_total}')
        
        
    else:
        loss_atk = 0.0
    
    # === PHASE 2: Update Classifier ===
    atkmodel.load_state_dict(tgtmodel.state_dict())
    atkmodel.eval()
    clsmodel.train()
    
    poison_indices = random.sample(train_indices, num_poison)
    target_labels = sample_negative_labels(data.y[poison_indices], args.n_classes)
    
    subgraph_batch, mappings = batch_subgraphs(data, poison_indices, args.n_hops)
    if subgraph_batch is not None:
        # FAST: Generate masks before no_grad
        batched_mask, _ = generate_batch_node_specific_masks_similarity_aware(
            clsmodel, data, poison_indices, target_labels,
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
            
            poisoned_x = torch.clamp(poisoned_x, Args.x_min, Args.x_max)
            poisoned_data = Data(
                x=poisoned_x, edge_index=data.edge_index, y=data.y,
                train_mask=data.train_mask, val_mask=data.val_mask, test_mask=data.test_mask
            ).to(device)
        
        out_clean = clsmodel(data.x, data.edge_index)
        loss_clean = F.nll_loss(out_clean[data.train_mask], data.y[data.train_mask])
        
        out_poison = clsmodel(poisoned_data.x, poisoned_data.edge_index)
        loss_poison_cls = F.nll_loss(out_poison[poison_indices], target_labels_tensor)
        
        loss_cls = args.alpha * loss_clean + (1 - args.alpha) * loss_poison_cls
        
        cls_optimizer.zero_grad()
        loss_cls.backward()
        cls_optimizer.step()
        
        return loss_atk, loss_cls.item()
    
    return 0.0, 0.0



def second_stage_train_v2(args, atkmodel, clsmodel, data, cls_optimizer, epoch, device):
    """Fast stage 2 training."""
    atkmodel.eval()
    clsmodel.train()
    
    train_indices = data.train_mask.nonzero(as_tuple=True)[0].tolist()
    num_train = len(train_indices)
    num_poison = int(args.poison_ratio * num_train)
    
    poison_indices = random.sample(train_indices, num_poison)
    target_labels = sample_negative_labels(data.y[poison_indices], args.n_classes)
    
    subgraph_batch, mappings = batch_subgraphs(data, poison_indices, args.n_hops)
    if subgraph_batch is None:
        return 0.0
    
    # FAST: Single gradient computation
    batched_mask, _ = generate_batch_node_specific_masks_similarity_aware(
        clsmodel, data, poison_indices, target_labels,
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
        
        poisoned_x = torch.clamp(poisoned_x, Args.x_min, Args.x_max)
        poisoned_data = Data(
            x=poisoned_x, edge_index=data.edge_index, y=data.y,
            train_mask=data.train_mask, val_mask=data.val_mask, test_mask=data.test_mask
        ).to(device)
    
    out_clean = clsmodel(data.x, data.edge_index)
    loss_clean = F.nll_loss(out_clean[data.train_mask], data.y[data.train_mask])
    
    out_poison = clsmodel(poisoned_data.x, poisoned_data.edge_index)
    loss_poison = F.nll_loss(out_poison[poison_indices], target_labels_tensor)
    
    loss = args.alpha * loss_clean + (1 - args.alpha) * loss_poison
    
    cls_optimizer.zero_grad()
    loss.backward()
    cls_optimizer.step()
    
    return loss.item()
