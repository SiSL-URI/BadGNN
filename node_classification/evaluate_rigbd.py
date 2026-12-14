"""
Evaluate attack against RIGBD defense.

Usage:
    python evaluate_rigbd.py

  1. Load pre-trained atkmodel + clsmodel from checkpoint
  2. Evaluate baseline (no defense)
  3. Run RIGBD defense for each model architecture
  4. Print summary
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
import copy

from torch_geometric.data import Data
from torch_geometric.utils import to_undirected

from config import Args
from data_utils import load_dataset, create_stratified_splits
from testing import evaluate_attack_correct_v2
from trigger_generation_model import ConditionalSubgraphTriggerGenerator
from model import GCN

from rigbd import (
    evaluate_clean_with_rigbd,
    evaluate_asr_with_rigbd,
)


def main():
    args = Args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    print(f"Using device: {device}")
    print(f"Loading {args.dataset} dataset...")
    data, num_features, num_classes = load_dataset(args.dataset)
    data.edge_index = to_undirected(data.edge_index)

    # Load saved splits
    splits_path = os.path.join(args.save_dir, 'data_splits.pth')
    if os.path.exists(splits_path):
        print(f"  Loading saved splits from: {splits_path}")
        saved_splits = torch.load(splits_path, map_location='cpu')
        data.train_mask = saved_splits['train_mask']
        data.val_mask = saved_splits['val_mask']
        data.test_mask = saved_splits['test_mask']
        data.idx_clean_test = saved_splits['idx_clean_test']
        data.idx_atk = saved_splits['idx_atk']
    else:
        print(f"  WARNING: Saved splits not found at {splits_path}, recreating (may differ!)")

    data = data.to(device)
    data.idx_clean_test = data.idx_clean_test.to(device)
    data.idx_atk = data.idx_atk.to(device)
    args.n_classes = num_classes

    print(f"  Nodes: {data.x.size(0)}, Edges: {data.edge_index.size(1)}")
    print(f"  Features: {num_features}, Classes: {num_classes}")
    print(f"  Train: {data.train_mask.sum().item()}, "
          f"Val: {data.val_mask.sum().item()}, "
          f"Test: {data.test_mask.sum().item()}")
    print(f"  Attack nodes: {len(data.idx_atk)}, "
          f"Clean test: {len(data.idx_clean_test)}")

    # Load model checkpoint
    best_model_path = os.path.join(args.save_dir, 'best_model_stage2.pth')
    if not os.path.exists(best_model_path):
        best_model_path = os.path.join(args.save_dir, 'best_model_stage1.pth')
    print(f"\nLoading checkpoint: {best_model_path}")
    checkpoint = torch.load(best_model_path, map_location=device)

    atkmodel = ConditionalSubgraphTriggerGenerator(
        n_classes=num_classes, num_features=num_features,
        hidden_dim=args.hidden_dim_atk, latent_dim=args.latent_dim,
        avg_aux_nodes=args.avg_aux_nodes, aux_density=args.aux_density
    ).to(device)
    atkmodel.load_state_dict(checkpoint['atkmodel'])
    atkmodel.eval()

    clsmodel = GCN(
        num_features=num_features, num_hidden=args.hidden_dim,
        num_classes=num_classes, dropout=args.dropout
    ).to(device)
    clsmodel.load_state_dict(checkpoint['clsmodel'])
    clsmodel.eval()

    print(f"  Checkpoint clean_acc: {checkpoint.get('clean_acc', 'N/A')}")
    print(f"  Checkpoint ASR: {checkpoint.get('asr', 'N/A')}")

    # Retraining hyperparameters
    retrain_epochs = args.rigbd_retrain_epochs
    retrain_lr = args.rigbd_retrain_lr
    retrain_wd = 5e-4

    # RIGBD hyperparameters
    rigbd_K = 20
    rigbd_beta = 0.5
    rigbd_hidden = 64

    results = {}

    # ===================== BASELINE (No Defense) =====================
    print("\n" + "=" * 80)
    print("BASELINE (No Defense)")
    print("=" * 80)

    clean_acc_base, asr_base = evaluate_attack_correct_v2(
        atkmodel, clsmodel, data,
        args.n_hops, args.eps, args.feature_mask_percentage, verbose=False
    )
    print(f"  Clean Accuracy: {clean_acc_base:.4f}")
    print(f"  ASR: {asr_base:.4f}")
    results['Baseline'] = {'clean': clean_acc_base, 'asr': asr_base}

    # ===================== RIGBD DEFENSE =====================
    model_types = ['GCN', 'GAT', 'GraphSAGE']

    for model_type in model_types:
        key = f'RIGBD ({model_type})'
        print("\n" + "=" * 80)
        print(f"DEFENSE: {key}")
        print(f"  K={rigbd_K}, beta={rigbd_beta}")
        print("=" * 80)

        try:
            # Evaluate clean accuracy (runs all 3 stages internally)
            clean_acc, retrained_model, poisoned_mask, target_cls, noself_model = evaluate_clean_with_rigbd(
                clsmodel, atkmodel, data, data.idx_clean_test, args, device,
                model_type=model_type,
                rigbd_K=rigbd_K, rigbd_beta=rigbd_beta, rigbd_hidden=rigbd_hidden,
                train_epochs=retrain_epochs, lr=retrain_lr, weight_decay=retrain_wd,
                verbose=True
            )
            print(f"  Clean Accuracy: {clean_acc:.4f}")
            print(f"  Detected poisoned nodes: {poisoned_mask.sum().item()}")
            print(f"  Detected target class: {target_cls}")

            # Evaluate ASR using the retrained model
            asr = evaluate_asr_with_rigbd(
                atkmodel, clsmodel, data, args, device,
                num_hops=args.n_hops,
                feature_mask_percentage=args.feature_mask_percentage,
                eps=args.eps,
                retrained_model=retrained_model,
                verbose=False
            )
            print(f"  ASR: {asr:.4f}")

            results[key] = {'clean': clean_acc, 'asr': asr,
                            'detected': poisoned_mask.sum().item(),
                            'target_class': target_cls}

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[key] = {'clean': 0.0, 'asr': 0.0, 'error': str(e)}

    # ===================== SUMMARY =====================
    print("\n" + "=" * 80)
    print("SUMMARY (RIGBD DEFENSE WITH RETRAINING)")
    print("=" * 80)
    print(f"{'Defense':<35} {'Clean Acc':>10} {'ASR':>10} {'Detected':>10}")
    print("-" * 70)
    for name, r in results.items():
        detected = r.get('detected', 'N/A')
        if isinstance(detected, int):
            detected = str(detected)
        print(f"{name:<35} {r['clean']:>10.4f} {r['asr']:>10.4f} {detected:>10}")


if __name__ == '__main__':
    main()