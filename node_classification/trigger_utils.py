import torch
import numpy as np
import random
from torch_geometric.data import Data, Batch
import torch.nn.functional as F
from torch_geometric.utils import k_hop_subgraph, to_dense_adj, subgraph

from subgraph_utils import extract_subgraph, batch_subgraphs


def sample_negative_labels(labels, n_classes):
    """Sample random wrong labels"""
    labels_cpu = labels.detach().cpu().numpy()
    neg_labels = []
    
    for l in labels_cpu:
        valid_choices = [c for c in range(n_classes) if c != l]
        neg_labels.append(np.random.choice(valid_choices))
    
    return torch.tensor(neg_labels, device=labels.device)



def generate_batch_node_specific_masks_similarity_aware(
    cls_model, data, node_indices, target_labels,
    num_hops, percentage_ones=0.15
):
    device = data.x.device
    num_features = data.x.size(1)
    num_ones_per_node = max(1, int(num_features * percentage_ones))

    # === STEP 1: Compute ASR gradient ===
    with torch.enable_grad():
        cls_model.eval()
        x_grad = data.x.detach().clone().requires_grad_(True)
        out = cls_model(x_grad, data.edge_index)

        poison_logits = out[node_indices]
        loss_target = F.nll_loss(poison_logits, target_labels.to(device))
        loss_target.backward()

        asr_grad = x_grad.grad.detach()

    # === STEP 2: Compute similarity gradient ===
    with torch.enable_grad():
        x_sim = data.x.detach().clone().requires_grad_(True)
        edge_index = data.edge_index
        row, col = edge_index

        neighbor_sum = torch.zeros_like(x_sim)
        neighbor_sum.scatter_add_(0, col.unsqueeze(1).expand(-1, num_features), x_sim[row])
        neighbor_count = torch.zeros(x_sim.size(0), 1, device=device)
        neighbor_count.scatter_add_(0, col.unsqueeze(1), torch.ones(row.size(0), 1, device=device))
        neighbor_count = neighbor_count.clamp(min=1)
        neighbor_mean = neighbor_sum / neighbor_count

        sim_total = torch.tensor(0.0, device=device)
        for node_idx in node_indices:
            node_feat = x_sim[node_idx]
            n_mean = neighbor_mean[node_idx]
            sim = F.cosine_similarity(node_feat.unsqueeze(0), n_mean.unsqueeze(0))
            sim_total = sim_total + sim.squeeze()

        sim_total.backward()
        sim_grad = x_sim.grad.detach()

    # === STEP 3: Build masks per subgraph node ===
    masks = []
    target_indices_in_batch = []
    offset = 0

    for idx, node_idx in enumerate(node_indices):
        subset, _, mapping, _ = k_hop_subgraph(
            node_idx=node_idx, num_hops=num_hops, edge_index=data.edge_index,
            relabel_nodes=True, num_nodes=data.x.size(0)
        )
        target_idx_in_subgraph = mapping.item() if mapping.numel() == 1 else mapping[0].item()
        num_subgraph_nodes = len(subset)
        mask = torch.zeros(num_subgraph_nodes, num_features, device=device)

        for i, global_node_idx in enumerate(subset.tolist()):
            if i == target_idx_in_subgraph:
                mask[i, :] = 0.0
            else:
                g_asr = -asr_grad[global_node_idx]
                g_sim = sim_grad[global_node_idx]

                asr_magnitude = g_asr.abs()

                # Part 1: same direction — both signs match AND both are non-zero
                same_direction = (g_asr.sign() == g_sim.sign()) & (g_asr.sign() != 0)
                same_dir_indices = same_direction.nonzero(as_tuple=True)[0]

                # Part 2: opposite direction — signs differ and both are non-zero
                opp_direction = (g_asr.sign() != g_sim.sign()) & (g_asr.sign() != 0) & (g_sim.sign() != 0)
                opp_dir_indices = opp_direction.nonzero(as_tuple=True)[0]

                # Part 3: zero direction — the rest (at least one gradient is zero)
                zero_direction = ~same_direction & ~opp_direction
                zero_dir_indices = zero_direction.nonzero(as_tuple=True)[0]

                # Sort each group by ASR magnitude (highest first)
                if len(same_dir_indices) > 0:
                    same_dir_sorted = same_dir_indices[asr_magnitude[same_dir_indices].argsort(descending=True)]
                else:
                    same_dir_sorted = same_dir_indices

                if len(opp_dir_indices) > 0:
                    opp_dir_sorted = opp_dir_indices[asr_magnitude[opp_dir_indices].argsort(descending=True)]
                else:
                    opp_dir_sorted = opp_dir_indices

                if len(zero_dir_indices) > 0:
                    zero_dir_sorted = zero_dir_indices[asr_magnitude[zero_dir_indices].argsort(descending=True)]
                else:
                    zero_dir_sorted = zero_dir_indices

                # === Budget: 2/7 same_dir, 4/7 opp_dir, 1/7 zero_dir ===
                n_same_budget = max(1, int(round(num_ones_per_node * 2 / 7)))
                n_opp_budget  = max(1, int(round(num_ones_per_node * 4 / 7)))
                n_zero_budget = num_ones_per_node - n_same_budget - n_opp_budget

                selected = []

                n_same = min(len(same_dir_sorted), n_same_budget)
                if n_same > 0:
                    selected.append(same_dir_sorted[:n_same])

                n_opp = min(len(opp_dir_sorted), n_opp_budget)
                if n_opp > 0:
                    selected.append(opp_dir_sorted[:n_opp])

                n_zero = min(len(zero_dir_sorted), max(0, n_zero_budget))
                if n_zero > 0:
                    selected.append(zero_dir_sorted[:n_zero])

                # Fill remainder from combined leftover of ALL groups
                total_selected = n_same + n_opp + n_zero
                remaining = num_ones_per_node - total_selected

                if remaining > 0:
                    leftover_parts = []
                    if n_same < len(same_dir_sorted):
                        leftover_parts.append(same_dir_sorted[n_same:])
                    if n_opp < len(opp_dir_sorted):
                        leftover_parts.append(opp_dir_sorted[n_opp:])
                    if n_zero < len(zero_dir_sorted):
                        leftover_parts.append(zero_dir_sorted[n_zero:])

                    if len(leftover_parts) > 0:
                        all_leftover = torch.cat(leftover_parts)
                        all_leftover_sorted = all_leftover[asr_magnitude[all_leftover].argsort(descending=True)]
                        take = min(len(all_leftover_sorted), remaining)
                        selected.append(all_leftover_sorted[:take])

                if len(selected) > 0:
                    selected_indices = torch.cat(selected)
                    mask[i, selected_indices] = 1.0

        masks.append(mask)
        target_indices_in_batch.append(offset + target_idx_in_subgraph)
        offset += mask.size(0)

    batched_mask = torch.cat(masks, dim=0)
    return batched_mask, target_indices_in_batch