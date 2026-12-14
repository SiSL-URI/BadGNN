import torch
from torch_geometric.data import Data, Batch
from torch_geometric.utils import k_hop_subgraph

def extract_subgraph(data, node_idx, num_hops=2):
    subset, edge_index, mapping, edge_mask = k_hop_subgraph(
        node_idx=node_idx, num_hops=num_hops, edge_index=data.edge_index,
        relabel_nodes=True, num_nodes=data.x.size(0)
    )
    subgraph_x = data.x[subset]
    subgraph_y = data.y[subset]
    node_mapping = {orig.item(): new for new, orig in enumerate(subset)}
    target_idx_in_subgraph = mapping.item() if mapping.numel() == 1 else mapping[0].item()

    subgraph_data = Data(
        x=subgraph_x, edge_index=edge_index, y=subgraph_y,
        original_indices=subset, target_node=target_idx_in_subgraph
    )
    return subgraph_data, node_mapping, target_idx_in_subgraph



def batch_subgraphs(data, node_indices, num_hops=2):
    subgraph_list = []
    mappings = []
    for node_idx in node_indices:
        subgraph_data, node_mapping, target_idx = extract_subgraph(data, node_idx, num_hops)
        subgraph_list.append(subgraph_data)
        mappings.append((subgraph_data.original_indices, target_idx))
    if len(subgraph_list) > 0:
        batched = Batch.from_data_list(subgraph_list)
    else:
        batched = None
    return batched, mappings



