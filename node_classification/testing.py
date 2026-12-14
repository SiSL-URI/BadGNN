import torch
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm
from torch_geometric.utils import k_hop_subgraph, to_dense_adj, subgraph
from torch_geometric.data import Data, Batch

from subgraph_utils import batch_subgraphs
from config import Args
from trigger_utils import (
    sample_negative_labels,
    generate_batch_node_specific_masks_similarity_aware
)


def evaluate_attack_correct_v2(trigger_model, cls_model, data, num_hops=2, eps=0.1,
                                    feature_mask_percentage=0.05, verbose=False):
    """Evaluation with node-specific masks (per-node is fine here)."""
    trigger_model.eval()
    cls_model.eval()
    device = data.x.device
    n_classes = cls_model.conv2.out_channels
    
    with torch.no_grad():
        idx_clean_test = data.idx_clean_test.to(device)
        out_clean = cls_model(data.x, data.edge_index)
        pred_clean = out_clean[idx_clean_test].argmax(dim=1)
        clean_acc = (pred_clean == data.y[idx_clean_test]).float().mean().item()
        
        idx_atk = data.idx_atk.to(device)
        np.random.seed(42)
        asr_total = 0
        num_atk_nodes = len(idx_atk)
        iterator = tqdm(idx_atk, desc="Evaluating ASR") if verbose else idx_atk
        
        for node_idx in iterator:
            node_idx_item = node_idx.item()
            original_label = data.y[node_idx_item].item()
            valid_targets = [c for c in range(n_classes) if c != original_label]
            target_label = torch.tensor(np.random.choice(valid_targets), device=device)
            
            # Use the FAST version for single node (just 1 backward pass)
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
            
            perturbations = trigger_model(subgraph_batch, target_label.unsqueeze(0))
            masked_perturbations = perturbations * batched_mask
            if Args.dataset in ['Cora', 'CiteSeer']:   # straight-through rounding
                masked_perturbations_rounded = torch.round(masked_perturbations)
                masked_perturbations = (masked_perturbations_rounded - 
                                       masked_perturbations.detach() + 
                                       masked_perturbations)
            
            
            
            poisoned_subgraph_x = subgraph_x + masked_perturbations * eps
            poisoned_subgraph_x = torch.clamp(poisoned_subgraph_x, Args.x_min, Args.x_max)
            
            poisoned_x = data.x.clone()
            poisoned_x[subset] = poisoned_subgraph_x
            poisoned_data = Data(x=poisoned_x, edge_index=data.edge_index, y=data.y).to(device)
            
            out_poison = cls_model(poisoned_data.x, poisoned_data.edge_index)
            pred = out_poison[node_idx_item].argmax().item()
            if pred == target_label.item():
                asr_total += 1
        
        asr = asr_total / num_atk_nodes if num_atk_nodes > 0 else 0.0
    
    return clean_acc, asr