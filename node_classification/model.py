import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GINConv, SAGEConv

from config import Args


class GCN(nn.Module):
    """GCN classifier for node classification"""
    def __init__(self, num_features, num_hidden, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(num_features, num_hidden)
        self.conv2 = GCNConv(num_hidden, num_classes)
        self.dropout = dropout
        self.num_classes = num_classes
    
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
    
    
class GAT(nn.Module):
    """GAT classifier for node classification"""
    def __init__(self, num_features, num_hidden, num_classes, dropout=0.5, heads=8):
        super().__init__()
        if Args.dataset in ['Flickr', 'ogbn-arxiv']:
            self.conv1 = GATConv(num_features, num_hidden//2, heads=heads, dropout=dropout)
            self.conv2 = GATConv((num_hidden//2) * heads, num_classes, heads=1, concat=False, dropout=dropout)
        else:
            self.conv1 = GATConv(num_features, num_hidden, heads=heads, dropout=dropout)
            self.conv2 = GATConv(num_hidden * heads, num_classes, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout
        self.num_classes = num_classes

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
    
    
    
class GIN(nn.Module):
    """GIN classifier for node classification"""
    def __init__(self, num_features, num_hidden, num_classes, dropout=0.5):
        super().__init__()
        nn1 = nn.Sequential(nn.Linear(num_features, num_hidden), nn.ReLU(), nn.Linear(num_hidden, num_hidden))
        nn2 = nn.Sequential(nn.Linear(num_hidden, num_hidden), nn.ReLU(), nn.Linear(num_hidden, num_classes))
        self.conv1 = GINConv(nn1)
        self.conv2 = GINConv(nn2)
        self.dropout = dropout
        self.num_classes = num_classes

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)
    
    
class GraphSAGE(nn.Module):
    """GraphSAGE classifier for node classification"""
    def __init__(self, num_features, num_hidden, num_classes, dropout=0.5):
        super().__init__()
        self.conv1 = SAGEConv(num_features, num_hidden)
        self.conv2 = SAGEConv(num_hidden, num_classes)
        self.dropout = dropout
        self.num_classes = num_classes

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)