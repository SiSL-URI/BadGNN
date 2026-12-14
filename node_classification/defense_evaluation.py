import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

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
from torch_geometric.utils import to_undirected

from config import Args
from data_utils import load_dataset, create_stratified_splits
from testing import evaluate_attack_correct_v2
from trigger_generation_model import ConditionalSubgraphTriggerGenerator
from model import GCN, GAT, GIN, GraphSAGE

# Import defense modules WITH retraining (combined clean+poison loss)
from prune import (
    prune_graph, count_pruned_edges,
    evaluate_clean_with_defense as evaluate_clean_prune,
    evaluate_asr_with_defense as evaluate_asr_prune
)
from prune_ld import (
    prune_ld_graph,
    evaluate_clean_with_ld_defense as evaluate_clean_ld,
    evaluate_asr_with_ld_defense as evaluate_asr_ld
)
from od import (
    evaluate_clean_with_od_defense as evaluate_clean_od,
    evaluate_asr_with_od_defense as evaluate_asr_od
)


MODEL_CLASSES = {
    'GCN': GCN,
    'GAT': GAT,
    'GraphSAGE': GraphSAGE,
}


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

    # Load the exact same splits saved during attack training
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

    # Load model checkpoint
    best_model_path = os.path.join(args.save_dir, 'best_model_stage2.pth')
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

    prune_thresholds = args.prune_thresholds

    # Retraining hyperparameters
    retrain_epochs = args.retrain_epochs
    retrain_lr = args.retrain_lr
    retrain_wd = 5e-4

    # ===================== BASELINE (No Defense) =====================
    print("\n" + "=" * 80)
    print("BASELINE (No Defense)")
    print("=" * 80)

    clean_acc, asr = evaluate_attack_correct_v2(
        atkmodel, clsmodel, data,
        args.n_hops, args.eps, args.feature_mask_percentage, verbose=False
    )
    print(f"Baseline ASR: {asr:.4f}")
    print(f"Baseline CA:  {clean_acc:.4f}")

    # Store all results: results[model_name][defense_name] = {'clean': ..., 'asr': ...}
    all_results = {}

    for model_name, model_class in MODEL_CLASSES.items():
        print("\n" + "#" * 80)
        print(f"#  NON-SURROGATE DEFENSE MODEL: {model_name}")
        print("#" * 80)

        results = {
            'prune': {'clean': {}, 'asr': {}},
            'prune_ld': {'clean': {}, 'asr': {}},
            'od': {}
        }

        # ===================== PRUNE DEFENSE =====================
        print(f"\n{'='*60}")
        print(f"  DEFENSE 1: PRUNE (model={model_name})")
        print(f"{'='*60}")

        for thr in prune_thresholds:
            print(f"\n--- Threshold: {thr:.2f} ---")
            orig_e, remain_e, removed_e = count_pruned_edges(data, thr)
            print(f"  Edges: {orig_e} -> {remain_e} (removed {removed_e}, {100*removed_e/orig_e:.1f}%)")

            clean_acc, retrained_prune_model = evaluate_clean_prune(
                clsmodel, atkmodel, data, data.idx_clean_test, thr, args, device,
                train_epochs=retrain_epochs, lr=retrain_lr, weight_decay=retrain_wd,
                verbose=True, model_class=model_class
            )
            print(f"  Clean Accuracy: {clean_acc:.4f}")
            results['prune']['clean'][thr] = clean_acc

            asr = evaluate_asr_prune(
                atkmodel, clsmodel, data, thr, args, device,
                args.n_hops, args.feature_mask_percentage, args.eps,
                retrained_model=retrained_prune_model,
                verbose=False, model_class=model_class
            )
            print(f"  ASR: {asr:.4f}")
            results['prune']['asr'][thr] = asr

        # ===================== PRUNE+LD DEFENSE =====================
        print(f"\n{'='*60}")
        print(f"  DEFENSE 2: PRUNE+LD (model={model_name})")
        print(f"{'='*60}")

        for thr in prune_thresholds:
            print(f"\n--- Threshold: {thr:.2f} ---")
            defended_temp, dissim_nodes_temp = prune_ld_graph(data, thr)
            orig_e = data.edge_index.shape[1]
            remain_e = defended_temp.edge_index.shape[1]
            removed_e = orig_e - remain_e
            print(f"  Edges: {orig_e} -> {remain_e} (removed {removed_e}, {100*removed_e/orig_e:.1f}%)")
            print(f"  Suspicious nodes identified: {len(dissim_nodes_temp)}")

            clean_acc, retrained_ld_model, dissim_nodes = evaluate_clean_ld(
                clsmodel, atkmodel, data, data.idx_clean_test, thr, args, device,
                train_epochs=retrain_epochs, lr=retrain_lr, weight_decay=retrain_wd,
                verbose=True, model_class=model_class
            )
            print(f"  Clean Accuracy: {clean_acc:.4f}")
            results['prune_ld']['clean'][thr] = clean_acc

            asr = evaluate_asr_ld(
                atkmodel, clsmodel, data, thr, args, device,
                args.n_hops, args.feature_mask_percentage, args.eps,
                retrained_model=retrained_ld_model,
                verbose=False, model_class=model_class
            )
            print(f"  ASR: {asr:.4f}")
            results['prune_ld']['asr'][thr] = asr

        # ===================== OUTLIER DETECTION DEFENSE =====================
        print(f"\n{'='*60}")
        print(f"  DEFENSE 3: OUTLIER DETECTION (model={model_name})")
        print(f"{'='*60}")

        od_clean_acc, od_clean_outliers, retrained_od_model = evaluate_clean_od(
            clsmodel, atkmodel, data, data.idx_clean_test, device, args,
            percentile=97, ae_hidden_dim=64, ae_epochs=100, ae_lr=0.002,
            train_epochs=retrain_epochs, retrain_lr=retrain_lr, weight_decay=retrain_wd,
            verbose=True, model_class=model_class
        )
        print(f"  Clean Accuracy: {od_clean_acc:.4f}")
        print(f"  Outlier nodes flagged: {len(od_clean_outliers)}")
        results['od']['clean'] = od_clean_acc
        results['od']['clean_outliers'] = len(od_clean_outliers)

        od_asr = evaluate_asr_od(
            atkmodel, clsmodel, data, device, args,
            args.n_hops, args.feature_mask_percentage, args.eps,
            percentile=97, ae_hidden_dim=64, ae_epochs=100, ae_lr=0.002,
            train_epochs=retrain_epochs, retrain_lr=retrain_lr, weight_decay=retrain_wd,
            retrained_model=retrained_od_model,
            verbose=True, model_class=model_class
        )
        print(f"  ASR: {od_asr:.4f}")
        results['od']['asr'] = od_asr

        all_results[model_name] = results

        # Per-model summary
        print(f"\n--- Summary for {model_name} ---")
        print(f"{'Defense':<25} {'Clean Acc':>10} {'ASR':>10}")
        print("-" * 50)
        for thr in prune_thresholds:
            print(f"{'Prune (thr='+str(thr)+')':<25} {results['prune']['clean'][thr]:>10.4f} {results['prune']['asr'][thr]:>10.4f}")
        for thr in prune_thresholds:
            print(f"{'Prune+LD (thr='+str(thr)+')':<25} {results['prune_ld']['clean'][thr]:>10.4f} {results['prune_ld']['asr'][thr]:>10.4f}")
        print(f"{'OD (97th pct)':<25} {results['od']['clean']:>10.4f} {results['od']['asr']:>10.4f}")
        torch.cuda.empty_cache()

    # ===================== FINAL SUMMARY ACROSS ALL MODELS =====================
    print("\n" + "=" * 90)
    print("FINAL SUMMARY ACROSS ALL DEFENSE MODELS")
    print("=" * 90)

    # Header
    header = f"{'Defense':<25}"
    for model_name in MODEL_CLASSES:
        header += f" {'CA('+model_name+')':>12} {'ASR('+model_name+')':>12}"
    print(header)
    print("-" * (25 + 24 * len(MODEL_CLASSES)))

    # Baseline row (same for all models)
    base_clean, base_asr = evaluate_attack_correct_v2(
        atkmodel, clsmodel, data,
        args.n_hops, args.eps, args.feature_mask_percentage, verbose=False
    )
    row = f"{'Baseline':<25}"
    for _ in MODEL_CLASSES:
        row += f" {base_clean:>12.4f} {base_asr:>12.4f}"
    print(row)

    # Prune rows
    for thr in prune_thresholds:
        row = f"{'Prune (thr='+str(thr)+')':<25}"
        for model_name in MODEL_CLASSES:
            ca = all_results[model_name]['prune']['clean'][thr]
            asr_val = all_results[model_name]['prune']['asr'][thr]
            row += f" {ca:>12.4f} {asr_val:>12.4f}"
        print(row)

    # Prune+LD rows
    for thr in prune_thresholds:
        row = f"{'Prune+LD (thr='+str(thr)+')':<25}"
        for model_name in MODEL_CLASSES:
            ca = all_results[model_name]['prune_ld']['clean'][thr]
            asr_val = all_results[model_name]['prune_ld']['asr'][thr]
            row += f" {ca:>12.4f} {asr_val:>12.4f}"
        print(row)

    # OD row
    row = f"{'OD (97th pct)':<25}"
    for model_name in MODEL_CLASSES:
        ca = all_results[model_name]['od']['clean']
        asr_val = all_results[model_name]['od']['asr']
        row += f" {ca:>12.4f} {asr_val:>12.4f}"
    print(row)

    # Save results
    save_path = os.path.join(args.save_dir, 'defense_results_all_models.pth')
    torch.save({
        'baseline': {'clean': base_clean, 'asr': base_asr},
        'all_results': all_results,
        'model_names': list(MODEL_CLASSES.keys()),
        'prune_thresholds': prune_thresholds,
    }, save_path)
    print(f"\nResults saved to: {save_path}")


if __name__ == '__main__':
    main()