import torch
import numpy as np
from sklearn.model_selection import train_test_split

from config import Args


def load_dataset(name='Cora'):
    if (name == 'Cora' or name == 'CiteSeer' or name == 'PubMed'):
        from torch_geometric.datasets import Planetoid
        dataset = Planetoid(root='./dataset', name = name)
        data = dataset[0]
        num_features, num_classes = dataset.num_features, dataset.num_classes

    elif (name == 'Flickr'):
        from torch_geometric.datasets import Flickr
        dataset = Flickr(root='./dataset')
        data = dataset[0]
        num_features, num_classes = dataset.num_features, dataset.num_classes

    elif (name == 'ogbn-arxiv'):
        from ogb.nodeproppred import PygNodePropPredDataset
        dataset = PygNodePropPredDataset(root='./dataset', name = 'ogbn-arxiv')
        data = dataset[0]
        data.y = data.y.squeeze(1)
        num_features, num_classes = dataset.num_features, dataset.num_classes

    elif (name == 'Facebook'):
        data, num_features, num_classes = load_facebook()

    elif (name == 'deezer_europe'):
        data, num_features, num_classes = load_deezer()

    else:
        raise ValueError(f'Unknown dataset: {name}')

    # Feature range for clipping + absolute eps (shared by every file through Args)
    if Args.x_min is None:
        Args.x_min = data.x.min().item()
        Args.x_max = data.x.max().item()
    if Args.x_min_def is None:
        Args.x_min_def, Args.x_max_def = Args.x_min, Args.x_max
    Args.eps = Args.eps_ratio * (Args.x_max - Args.x_min)
    print(f'  clip range: [{Args.x_min}, {Args.x_max}] (defense: [{Args.x_min_def}, {Args.x_max_def}]), '
          f'eps = {Args.eps}')

    return data, num_features, num_classes


def load_facebook():
    """Load Facebook Page-Page dataset from Kaggle CSV files"""
    import pandas as pd
    from sklearn.decomposition import TruncatedSVD
    from torch_geometric.data import Data

    # Load edges
    edges_df = pd.read_csv('./dataset/musae_facebook_edges.csv')
    edge_index = torch.tensor([edges_df['id_1'].values, edges_df['id_2'].values],
                              dtype=torch.long)

    # Make undirected (add reverse edges)
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

    # Load features (sparse format)
    features_df = pd.read_csv('./dataset/musae_facebook_features.csv')

    num_nodes = max(edges_df['id_1'].max(), edges_df['id_2'].max()) + 1
    num_features = features_df['feature_id'].max() + 1

    # Create binary feature matrix
    x = torch.zeros((num_nodes, num_features), dtype=torch.float)
    for _, row in features_df.iterrows():
        x[int(row['node_id']), int(row['feature_id'])] = 1.0

    # Load targets
    target_df = pd.read_csv('./dataset/musae_facebook_target.csv')
    page_type_to_idx = {
        'tvshow': 0,
        'government': 1,
        'company': 2,
        'politician': 3
    }

    y = torch.zeros(num_nodes, dtype=torch.long)
    for _, row in target_df.iterrows():
        node_id = int(row['id'])
        y[node_id] = page_type_to_idx[row['page_type']]

    svd = TruncatedSVD(n_components=128, random_state=42)
    x_reduced = svd.fit_transform(x.numpy())
    x_128 = torch.tensor(x_reduced, dtype=torch.float)

    x_min = x_128.min()
    x_max = x_128.max()
    print(f'x_min = {x_min}, x_max = {x_max}')

    # Create PyG Data object
    data = Data(x=x_128, edge_index=edge_index, y=y)

    num_classes = 4
    num_features = 128

    return data, num_features, num_classes


def load_deezer():
    import json
    import pandas as pd
    from sklearn.decomposition import TruncatedSVD
    from torch_geometric.data import Data

    # ── Load edges ──────────────────────────────────────────────
    edges_df = pd.read_csv('./dataset/deezer_europe_edges.csv')
    print("Edge columns:", edges_df.columns.tolist())
    edge_index = torch.tensor(edges_df.values.T, dtype=torch.long)

    # ── Load target labels ───────────────────────────────────────
    target_df = pd.read_csv('./dataset/deezer_europe_target.csv')
    print("Target columns:", target_df.columns.tolist())
    y = torch.tensor(target_df['target'].values, dtype=torch.long)

    # ── Load features ────────────────────────────────────────────
    with open('./dataset/deezer_europe_features.json') as f:
        features = json.load(f)

    num_nodes = y.shape[0]

    # Find the max feature index to determine feature dimension
    max_feat = max(feat for feat_list in features.values() for feat in feat_list)
    feature_dim = max_feat + 1
    print(f"Feature dimension (auto-detected): {feature_dim}")

    # Build feature matrix (binary/one-hot style)
    x = torch.zeros((num_nodes, feature_dim), dtype=torch.float)
    for node_id, feat_list in features.items():
        for feat in feat_list:
            x[int(node_id), feat] = 1.0

    # ── Build PyG Data object ─────────────────────────────────────
    # Reduce from 31,241 → 128 dimensions
    svd = TruncatedSVD(n_components=128, random_state=42)
    x_reduced = svd.fit_transform(x.numpy())
    x_128 = torch.tensor(x_reduced, dtype=torch.float)

    x_min = x_128.min()
    x_max = x_128.max()
    print(f'x_min = {x_min}, x_max = {x_max}')

    # Rebuild Data object with reduced features
    data = Data(x=x_128, edge_index=edge_index, y=y)
    num_classes = 2
    num_features = 128

    return data, num_features, num_classes




def create_stratified_splits(data, train_ratio=0.3, val_ratio=0.5, test_ratio=0.2, seed=42):
    """
    Create stratified splits that preserve class distribution.
    Test set is split into idx_clean_test (for clean acc) and idx_atk (for ASR).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    num_nodes = data.num_nodes
    labels = data.y.numpy()
    indices = np.arange(num_nodes)

    # First split: separate out test set
    train_val_idx, test_idx = train_test_split(
        indices,
        test_size=test_ratio,
        stratify=labels,
        random_state=seed
    )

    # Second split: separate train and validation
    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_ratio_adjusted,
        stratify=labels[train_val_idx],
        random_state=seed
    )

    # Split test set into clean_test and atk (50/50)
    np.random.seed(seed)
    test_idx_shuffled = test_idx.copy()
    np.random.shuffle(test_idx_shuffled)
    mid = len(test_idx_shuffled) // 2
    idx_clean_test = np.sort(test_idx_shuffled[:mid])
    idx_atk = np.sort(test_idx_shuffled[mid:])

    # Create masks
    data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    data.test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    data.train_mask[train_idx] = True
    data.val_mask[val_idx] = True
    data.test_mask[test_idx] = True

    # Store split indices for evaluation
    data.idx_clean_test = torch.tensor(idx_clean_test, dtype=torch.long)
    data.idx_atk = torch.tensor(idx_atk, dtype=torch.long)

    print(f"\nStratified Split Created:")
    print(f"  Training nodes: {len(train_idx)} ({train_ratio*100:.1f}%)")
    print(f"  Validation nodes: {len(val_idx)} ({val_ratio*100:.1f}%)")
    print(f"  Test nodes: {len(test_idx)} ({test_ratio*100:.1f}%)")
    print(f"    - Clean test (idx_clean_test): {len(idx_clean_test)}")
    print(f"    - Attack test (idx_atk): {len(idx_atk)}")

    return data
