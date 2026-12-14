import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import to_dense_adj


class SubgraphEncoder(nn.Module):
    """
    Encodes an n-hop subgraph into a latent representation.
    Uses GCN layers followed by global pooling.
    """
    def __init__(self, num_features, hidden_dim=64, latent_dim=64, dropout=0.1):
        super().__init__()
        
        self.gcn1 = GCNConv(num_features, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        self.gcn2 = GCNConv(hidden_dim, hidden_dim * 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim * 2)
        
        self.gcn3 = GCNConv(hidden_dim * 2, latent_dim)
        self.bn3 = nn.BatchNorm1d(latent_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, edge_index, batch):
        """
        Args:
            x: Node features [total_nodes, num_features]
            edge_index: Edge indices [2, E]
            batch: Batch assignment [total_nodes]
        
        Returns:
            z: Latent representation [batch_size, latent_dim]
        """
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
        
        # Global pooling: [total_nodes, latent_dim] -> [batch_size, latent_dim]
        z = global_mean_pool(x, batch)
        
        return z


class SubgraphDecoder(nn.Module):
    """
    Decodes latent representation back to node-level perturbations.
    Uses A_norm multiplication like the original graph classification decoder.
    """
    def __init__(self, latent_dim=64, hidden_dim=64, num_features=3, dropout=0.1):
        super().__init__()
        
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.bn_fc1 = nn.BatchNorm1d(hidden_dim)
        
        self.gcn1 = GCNConv(hidden_dim, hidden_dim * 2)
        self.bn_gcn1 = nn.BatchNorm1d(hidden_dim * 2)
        
        self.gcn2 = GCNConv(hidden_dim * 2, num_features)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, z, edge_index, batch, A_norm_list):
        """
        Args:
            z: Latent vectors [batch_size, latent_dim]
            edge_index: Edge indices [2, E]
            batch: Batch assignment [total_nodes]
            A_norm_list: List of A_norm tensors [num_nodes_i, 1] for each subgraph
        
        Returns:
            perturbations: Node perturbations [total_nodes, num_features]
        """
        # Decode latent
        x = self.fc1(z)  # [batch_size, hidden_dim]
        x = self.bn_fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Apply A_norm @ x for each subgraph separately (YOUR ORIGINAL LOGIC)
        x_nodes_list = []
        for i, A_norm in enumerate(A_norm_list):
            # A_norm: [num_nodes_i, 1]
            # x[i:i+1]: [1, hidden_dim]
            x_i = A_norm @ x[i:i+1]  # [num_nodes_i, 1] @ [1, hidden_dim] = [num_nodes_i, hidden_dim]
            x_nodes_list.append(x_i)
        
        # Concatenate all subgraphs' nodes
        x_nodes = torch.cat(x_nodes_list, dim=0)  # [total_nodes, hidden_dim]
        
        # GCN layers to generate perturbations
        x_nodes = self.gcn1(x_nodes, edge_index)
        x_nodes = self.bn_gcn1(x_nodes)
        x_nodes = F.relu(x_nodes)
        x_nodes = self.dropout(x_nodes)
        
        x_nodes = self.gcn2(x_nodes, edge_index)
        x_nodes = torch.tanh(x_nodes)  # Bounded perturbations
        #x_nodes = torch.sign(x_nodes) * (torch.abs(x_nodes) > 0.1).float()
        
        return x_nodes


class ConditionalSubgraphTriggerGenerator(nn.Module):
    """
    Generates class-conditional triggers for n-hop subgraphs.
    
    The generator:
    1. Takes a subgraph around the target node
    2. Augments it with class-conditioned auxiliary nodes
    3. Encodes the augmented subgraph
    4. Decodes perturbations for the original subgraph nodes
    """
    def __init__(self, n_classes, num_features, hidden_dim=64, latent_dim=64,
                 avg_aux_nodes=20, aux_density=0.5, en_dropout=0.1, dec_dropout=0.1):
        super().__init__()
        
        self.n_classes = n_classes
        self.num_features = num_features
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.avg_aux_nodes = avg_aux_nodes
        
        # Class embedding and projection
        self.label_emb = nn.Embedding(n_classes, n_classes)
        self.linear_c = nn.Linear(n_classes, avg_aux_nodes * num_features)
        
        # Encoder-Decoder
        self.encoder = SubgraphEncoder(num_features, hidden_dim, latent_dim, en_dropout)
        self.decoder = SubgraphDecoder(latent_dim, hidden_dim, num_features, dec_dropout)
        
        # Pre-generate auxiliary graph structure
        G = nx.erdos_renyi_graph(avg_aux_nodes, aux_density, seed=42)
        edges = list(G.edges())
        edge_list = []
        for (i, j) in edges:
            edge_list.append([i, j])
            edge_list.append([j, i])
        if len(edge_list) == 0:
            edge_list = [[i, i+1] for i in range(avg_aux_nodes-1)]
            edge_list += [[i+1, i] for i in range(avg_aux_nodes-1)]
        
        self.register_buffer('aux_edge_template',
                            torch.tensor(edge_list, dtype=torch.long).t())
    
    def forward(self, subgraph_batch, target_labels):
        """
        Generate perturbations for a batch of subgraphs.
        
        Args:
            subgraph_batch: Batch of subgraphs (PyG Batch)
            target_labels: Target class labels [batch_size]
        
        Returns:
            perturbations: [total_nodes, num_features]
        """
        device = subgraph_batch.x.device
        batch_size = target_labels.shape[0]
        
        x_orig = subgraph_batch.x
        edge_index_orig = subgraph_batch.edge_index
        batch_orig = subgraph_batch.batch
        
        # Get number of nodes per subgraph
        unique_batches, counts = torch.unique(batch_orig, return_counts=True)
        num_nodes_list = counts.tolist()
        
        # === Compute A_norm for each subgraph (ORIGINAL LOGIC) ===
        A_norm_list = []
        data_list = subgraph_batch.to_data_list()
        
        for data in data_list:
            A = to_dense_adj(data.edge_index, max_num_nodes=data.x.size(0))[0]  # [num_nodes, num_nodes]
            A_norm = A.mean(dim=1).reshape(-1, 1)  # [num_nodes, 1]
            A_norm_list.append(A_norm)
        
        # Create class-conditioned auxiliary nodes
        c_emb = self.label_emb(target_labels)  # [batch_size, n_classes]
        c_features = self.linear_c(c_emb)  # [batch_size, avg_aux_nodes * num_features]
        aux_nodes = c_features.view(batch_size * self.avg_aux_nodes, self.num_features)
        
        # Augment: concatenate original + auxiliary nodes
        x_augmented = torch.cat([x_orig, aux_nodes], dim=0)
        
        # Create augmented edge_index
        edges_list = [edge_index_orig]
        
        # Add auxiliary edges for each subgraph
        offset = x_orig.shape[0]
        aux_edges_batch = []
        
        for b_idx in range(batch_size):
            aux_offset = offset + b_idx * self.avg_aux_nodes
            aux_edges = self.aux_edge_template + aux_offset
            aux_edges_batch.append(aux_edges)
        
        if len(aux_edges_batch) > 0:
            edges_list.append(torch.cat(aux_edges_batch, dim=1))
        
        # Add bridge edges (connect target node to auxiliary nodes)
        bridge_edges = []
        cumsum = 0
        for b_idx, num_nodes in enumerate(num_nodes_list):
            # Get target node in this subgraph (assuming it's stored)
            target_in_batch = cumsum  # First node is often the target
            first_aux = offset + b_idx * self.avg_aux_nodes
            
            # Bidirectional bridges
            bridge_edges.append([target_in_batch, first_aux])
            bridge_edges.append([first_aux, target_in_batch])
            
            cumsum += num_nodes
        
        if len(bridge_edges) > 0:
            bridge_tensor = torch.tensor(bridge_edges, dtype=torch.long, device=device).t()
            edges_list.append(bridge_tensor)
        
        edge_index_augmented = torch.cat(edges_list, dim=1)
        
        # Create augmented batch vector
        aux_batch = []
        for b_idx in range(batch_size):
            aux_batch.extend([b_idx] * self.avg_aux_nodes)
        aux_batch = torch.tensor(aux_batch, dtype=torch.long, device=device)
        batch_augmented = torch.cat([batch_orig, aux_batch], dim=0)
        
        # Encode augmented subgraph
        z = self.encoder(x_augmented, edge_index_augmented, batch_augmented)
        
        # Decode perturbations for original nodes only (with A_norm logic)
        perturbations = self.decoder(z, edge_index_orig, batch_orig, A_norm_list)
        
        
        return perturbations