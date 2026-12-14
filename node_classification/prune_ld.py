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
# PRUNE+LD UTILITY
# ============================================================================

def prune_ld_graph(data, prune_thr=0.3):
    """
    Prune + Label Discarding (isolate).
    
    Step 1: Remove edges with cosine similarity < threshold
    Step 2: Identify suspicious nodes (endpoints of removed edges)
    Step 3: Return pruned graph AND list of suspicious node indices
    """
    pruned_data = copy.deepcopy(data)
    edge_index = pruned_data.edge_index
    x = pruned_data.x
    device = x.device

    if edge_index.shape[1] == 0:
        return pruned_data, []

    src_feats = x[edge_index[0]]
    dst_feats = x[edge_index[1]]
    edge_sims = F.cosine_similarity(src_feats, dst_feats)

    if Args.dataset in ['CiteSeer', 'PubMed']:
        dissim_mask = edge_sims <= prune_thr
    else:
        dissim_mask = edge_sims < prune_thr
    dissim_edges = edge_index[:, dissim_mask]
    dissim_nodes = torch.unique(torch.cat([dissim_edges[0], dissim_edges[1]])).tolist() if dissim_edges.numel() > 0 else []

    if Args.dataset in ['Cora', 'CiteSeer', 'PubMed']:
        keep_mask = edge_sims > prune_thr
    else:
        keep_mask = edge_sims >= prune_thr
    pruned_data.edge_index = edge_index[:, keep_mask]

    return pruned_data, dissim_nodes


# ============================================================================
# SUBGRAPH UTILITIES (same as attack code)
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
# RETRAIN WITH COMBINED CLEAN + POISON LOSS + LD (excludes suspicious nodes)
# ============================================================================

def retrain_cls_model_with_ld(cls_model_template, atkmodel, data, prune_thr, args, device,
                               train_epochs=200, lr=0.01, weight_decay=5e-4, verbose=False, model_class=GCN):
    """
    Retrain a fresh GCN using combined clean+poison loss like second_stage_train_v2,
    with the LD twist: suspicious nodes are excluded from training set.

    Each epoch:
        1. Apply prune+LD to clean graph → get defended_clean + dissim_nodes
        2. Build LD training mask (exclude suspicious nodes from train_mask)
        3. Sample poison nodes from LD-filtered training set
        4. Generate triggers, apply prune+LD to poisoned graph
        5. loss = alpha * loss_clean(defended_clean, ld_mask) 
               + (1-alpha) * loss_poison(defended_poison, poison_indices)
        6. Backward + step
    
    Matches reference: bkd_tn_nodes = set(train_nodes) - set(rel_nodes)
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

    # Apply LD once on clean graph to determine suspicious nodes and LD training mask
    defended_clean_base, dissim_nodes_clean = prune_ld_graph(data, prune_thr)
    ld_train_mask = data.train_mask.clone()
    if len(dissim_nodes_clean) > 0:
        dissim_tensor = torch.tensor(dissim_nodes_clean, dtype=torch.long, device=device)
        ld_train_mask[dissim_tensor] = False

    ld_train_indices = ld_train_mask.nonzero(as_tuple=True)[0].tolist()
    num_ld_train = len(ld_train_indices)
    num_poison = int(args.poison_ratio * num_ld_train)

    if verbose:
        num_excluded = data.train_mask.sum().item() - ld_train_mask.sum().item()
        print(f"  LD: Excluded {num_excluded} training nodes as suspicious, "
              f"{num_ld_train} training nodes remain")

    best_val_acc = 0.0
    best_state = None
    patience_counter = 0
    patience = args.ld_patience

    for epoch in range(1, train_epochs + 1):
        retrained_model.train()

        # --- Step 1: Sample poison nodes from LD-filtered training set ---
        if num_poison > 0 and num_ld_train > 0:
            actual_poison = min(num_poison, num_ld_train)
            poison_indices = random.sample(ld_train_indices, actual_poison)
        else:
            poison_indices = []

        if len(poison_indices) > 0:
            original_labels = data.y[poison_indices]
            target_labels = sample_negative_labels(original_labels, args.n_classes)

            # --- Step 2: Generate triggers ---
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

                # --- Step 3: Apply prune+LD defense to BOTH graphs ---
                defended_clean, _ = prune_ld_graph(data, prune_thr)
                defended_clean = defended_clean.to(device)

                defended_poison, _ = prune_ld_graph(poisoned_data, prune_thr)
                defended_poison = defended_poison.to(device)

                # --- Step 4: Combined loss (using LD-filtered train mask for clean) ---
                out_clean = retrained_model(defended_clean.x, defended_clean.edge_index)
                loss_clean = F.nll_loss(out_clean[ld_train_mask], data.y[ld_train_mask])

                out_poison = retrained_model(defended_poison.x, defended_poison.edge_index)
                loss_poison = F.nll_loss(out_poison[poison_indices], target_labels_tensor)

                loss = args.alpha * loss_clean + (1 - args.alpha) * loss_poison

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                # No valid subgraphs, clean-only
                defended_clean, _ = prune_ld_graph(data, prune_thr)
                defended_clean = defended_clean.to(device)
                out_clean = retrained_model(defended_clean.x, defended_clean.edge_index)
                loss = F.nll_loss(out_clean[ld_train_mask], data.y[ld_train_mask])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        else:
            # No poison nodes, clean-only
            defended_clean, _ = prune_ld_graph(data, prune_thr)
            defended_clean = defended_clean.to(device)
            out_clean = retrained_model(defended_clean.x, defended_clean.edge_index)
            loss = F.nll_loss(out_clean[ld_train_mask], data.y[ld_train_mask])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # --- Validation ---
        retrained_model.eval()
        with torch.no_grad():
            defended_val, _ = prune_ld_graph(data, prune_thr)
            defended_val = defended_val.to(device)
            out_val = retrained_model(defended_val.x, defended_val.edge_index)
            val_pred = out_val[data.val_mask].argmax(dim=1)
            val_acc = (val_pred == data.y[data.val_mask]).float().mean().item()

        if args.dataset != 'Flickr' or epoch > 50:     # Flickr: start tracking after epoch 50
            scheduler.step(val_acc)

            if val_acc >= best_val_acc:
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
            print(f"  Retrain epoch {epoch}: loss={loss.item():.4f}, val_acc={val_acc:.4f}")

    if best_state is not None:
        retrained_model.load_state_dict(best_state)
    retrained_model.eval()

    if verbose:
        print(f"  Retraining complete. Best val acc: {best_val_acc:.4f}")

    return retrained_model, dissim_nodes_clean


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_clean_with_ld_defense(clsmodel, atkmodel, data, mask, prune_thr, args, device,
                                    train_epochs=200, lr=0.01, weight_decay=5e-4, verbose=False, model_class=GCN):
    """
    Evaluate clean accuracy after Prune+LD defense WITH retraining (combined loss).
    """
    retrained_model, dissim_nodes = retrain_cls_model_with_ld(
        clsmodel, atkmodel, data, prune_thr, args, device,
        train_epochs=train_epochs, lr=lr, weight_decay=weight_decay, verbose=verbose, model_class = model_class
    )

    defended_data, _ = prune_ld_graph(data, prune_thr)
    defended_data = defended_data.to(device)

    retrained_model.eval()
    with torch.no_grad():
        out = retrained_model(defended_data.x, defended_data.edge_index)
        pred = out[mask].argmax(dim=1)
        acc = (pred == data.y[mask].to(device)).float().mean().item()

    return acc, retrained_model, dissim_nodes


def evaluate_asr_with_ld_defense(atkmodel, cls_model, data, prune_thr,
                                  args, device, num_hops=1, feature_mask_percentage=0.1, eps=1,
                                  retrained_model=None, train_epochs=200, lr=0.01, weight_decay=5e-4,
                                  verbose=False, model_class=GCN):
    """
    Evaluate ASR after Prune+LD defense WITH retraining.
    """
    atkmodel.eval()

    if retrained_model is None:
        retrained_model, _ = retrain_cls_model_with_ld(
            cls_model, atkmodel, data, prune_thr, args, device,
            train_epochs=train_epochs, lr=lr, weight_decay=weight_decay, verbose=verbose, model_class = model_class
        )

    retrained_model.eval()

    idx_atk = data.idx_atk.to(device)
    n_classes = retrained_model.num_classes
    np.random.seed(42)

    asr_total = 0
    num_atk_nodes = len(idx_atk)
    num_discarded = 0
    iterator = tqdm(idx_atk, desc=f"ASR+LD+Retrain (thr={prune_thr:.2f})") if verbose else idx_atk

    with torch.no_grad():
        for node_idx in iterator:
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
            poisoned_data = Data(x=poisoned_x, edge_index=data.edge_index, y=data.y).to(device)

            # Apply prune+LD at inference
            defended_data, dissim_nodes = prune_ld_graph(poisoned_data, prune_thr)
            defended_data = defended_data.to(device)

            if node_idx_item in dissim_nodes:
                num_discarded += 1

            # Classify using RETRAINED model
            out = retrained_model(defended_data.x, defended_data.edge_index)
            pred = out[node_idx_item].argmax().item()

            if pred == target_label.item():
                asr_total += 1

    asr = asr_total / num_atk_nodes if num_atk_nodes > 0 else 0.0
    if verbose or num_discarded > 0:
        print(f"  Nodes flagged by LD: {num_discarded}/{num_atk_nodes} "
              f"({100*num_discarded/num_atk_nodes:.1f}%)")
    return asr