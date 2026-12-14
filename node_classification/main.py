import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
import torch.optim as optim
import numpy as np
import random

from config import Args
from data_utils import load_dataset, create_stratified_splits
from trigger_generation_model import ConditionalSubgraphTriggerGenerator
from model import GCN
from training import train_one_epoch_v2, second_stage_train_v2
from testing import evaluate_attack_correct_v2
from plotting import plot_training_curves, plot_stage2_curves
from torch_geometric.utils import to_undirected




def main():
    args = Args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device(args.device)
    print(f"Using device: {device}")
    print(f"\nLoading {args.dataset} dataset...")

    data, num_features, num_classes = load_dataset(args.dataset)
    if args.dataset in ['Facebook', 'Flickr', 'deezer_europe', 'ogbn-arxiv']:
        data.edge_index = to_undirected(data.edge_index)
    data = create_stratified_splits(data, train_ratio=0.3, val_ratio=0.5, test_ratio=0.2, seed=args.seed)
    
    os.makedirs(args.save_dir, exist_ok=True)
    torch.save({
        'train_mask': data.train_mask.cpu(),
        'val_mask': data.val_mask.cpu(), 
        'test_mask': data.test_mask.cpu(),
        'idx_clean_test': data.idx_clean_test.cpu(),
        'idx_atk': data.idx_atk.cpu()
    }, os.path.join(args.save_dir, 'data_splits.pth'))
    print(f"✓ Saved data splits to {args.save_dir}/data_splits.pth")
    
    data = data.to(device)
    data.idx_clean_test = data.idx_clean_test.to(device)
    data.idx_atk = data.idx_atk.to(device)

    args.n_classes = num_classes
    print(f"  Nodes: {data.x.size(0)}, Edges: {data.edge_index.size(1)}")
    print(f"  Features: {num_features}, Classes: {num_classes}")
    print(f"  Train: {data.train_mask.sum().item()}, Val: {data.val_mask.sum().item()}, Test: {data.test_mask.sum().item()}")
    print(f"  Mask strategy: GRADIENT-BASED FEATURE SELECTION")

    # Create models
    atkmodel = ConditionalSubgraphTriggerGenerator(
        n_classes=num_classes, num_features=num_features,
        hidden_dim=args.hidden_dim_atk, latent_dim=args.latent_dim,
        avg_aux_nodes=args.avg_aux_nodes, aux_density=args.aux_density
    ).to(device)

    tgtmodel = ConditionalSubgraphTriggerGenerator(
        n_classes=num_classes, num_features=num_features,
        hidden_dim=args.hidden_dim_atk, latent_dim=args.latent_dim,
        avg_aux_nodes=args.avg_aux_nodes, aux_density=args.aux_density
    ).to(device)
    tgtmodel.load_state_dict(atkmodel.state_dict())

    clsmodel = GCN(
        num_features=num_features, num_hidden=args.hidden_dim,
        num_classes=num_classes, dropout=args.dropout
    ).to(device)

    tgt_optimizer = optim.Adam(tgtmodel.parameters(), lr=args.lr_atk)
    cls_optimizer = optim.Adam(clsmodel.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(cls_optimizer, mode='max', factor=0.5, patience=args.cls_sched_patience, min_lr=1e-5)
    scheduler_atk = optim.lr_scheduler.ReduceLROnPlateau(
        tgt_optimizer, 
        mode='max',
        factor=0.5,
        patience=args.atk_sched_patience,
        min_lr = 1e-6
    )

    print(f"  Trigger params: {sum(p.numel() for p in tgtmodel.parameters()):,}")
    print(f"  Classifier params: {sum(p.numel() for p in clsmodel.parameters()):,}")

    os.makedirs(args.save_dir, exist_ok=True)
    best_model_path_stage1 = os.path.join(args.save_dir, 'best_model_stage1.pth')
    best_model_path_stage2 = os.path.join(args.save_dir, 'best_model_stage2.pth')

    history = {
        'loss_atk': [], 'loss_cls': [], 'clean_acc': [], 'asr': [],
        'final_clean_acc': [], 'final_asr': []
    }
    best_clean_acc = 0; best_asr = 0; best_epoch = 0

    # ========== STAGE 1 ==========
    print("\n" + "=" * 70)
    print("STAGE 1: Joint Training (Gradient-Based Mask)")
    print("=" * 70)
    
    loss_atk_min = 1000   #set  random very high value at the staring

    for epoch in range(1, args.epochs + 1):
        loss_atk, loss_cls = train_one_epoch_v2(
            args, atkmodel, tgtmodel, clsmodel,
            tgt_optimizer, cls_optimizer, data, epoch, args.thrd, device
        )

        if epoch % args.eval_every_s1 != 0:   # Facebook: every 10, Flickr: every 20, others: every epoch
            continue

        clean_acc, asr = evaluate_attack_correct_v2(
            atkmodel, clsmodel, data,
            args.n_hops, args.eps, args.feature_mask_percentage, verbose=False
        )

        history['loss_atk'].append(loss_atk)
        history['loss_cls'].append(loss_cls)
        history['clean_acc'].append(clean_acc)
        history['asr'].append(asr)
        scheduler.step(clean_acc)
        if args.dataset in ['Cora', 'CiteSeer']:
            scheduler_atk.step(asr)

        if epoch % 1 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss ATK: {loss_atk:.4f} | Loss CLS: {loss_cls:.4f} | "
                  f"Clean: {clean_acc:.4f} | ASR: {asr:.4f}")

        if args.dataset in ['Facebook', 'deezer_europe']:
            # checkpoint rule: best ASR / CA
            if asr > best_asr or (clean_acc > best_clean_acc and asr > best_asr - args.threshold_1):
                best_clean_acc = clean_acc; best_asr = asr; best_epoch = epoch
                torch.save({
                    'epoch': epoch, 'atkmodel': atkmodel.state_dict(),
                    'tgtmodel': tgtmodel.state_dict(), 'clsmodel': clsmodel.state_dict(),
                    'clean_acc': clean_acc, 'asr': asr, 'args': vars(args)
                }, best_model_path_stage1)
                print(f"  → Best model saved! (Clean: {clean_acc:.4f}, ASR: {asr:.4f})")
        else:
            # checkpoint rule: lowest attack loss
            if loss_atk < loss_atk_min:
                loss_atk_min = loss_atk
                best_clean_acc = clean_acc; best_asr = asr; best_epoch = epoch
                torch.save({
                    'epoch': epoch, 'atkmodel': atkmodel.state_dict(),
                    'tgtmodel': tgtmodel.state_dict(), 'clsmodel': clsmodel.state_dict(),
                    'clean_acc': clean_acc, 'asr': asr, 'args': vars(args)
                }, best_model_path_stage1)
                print(f"  → Best model saved! (Clean: {clean_acc:.4f}, ASR: {asr:.4f})")

    
    print(f"\nStage 1 Best (Epoch {best_epoch}): Clean={best_clean_acc:.4f}, ASR={best_asr:.4f}")
    plot_training_curves(history, os.path.join(args.save_dir, 'stage1_curves.png'))

    # ========== STAGE 2 ==========
    print("\n" + "=" * 70)
    print("STAGE 2: Fine-tuning Classifier with Fixed Trigger (Gradient Mask)")
    print("=" * 70)

    checkpoint = torch.load(best_model_path_stage1, map_location=device)
    atkmodel.load_state_dict(checkpoint['atkmodel'])
    tgtmodel.load_state_dict(checkpoint['tgtmodel'])
    clsmodel.load_state_dict(checkpoint['clsmodel'])

    for param_group in cls_optimizer.param_groups:
        param_group['lr'] = args.lr_2nd_stg
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(cls_optimizer, mode='max', factor=0.5, patience=args.cls_sched_patience_s2, min_lr=1e-5)

    best_final_clean = 0; best_final_asr = 0; best_final_epoch = 0

    for epoch in range(1, args.second_stage_epochs + 1):
        loss = second_stage_train_v2(args, atkmodel, clsmodel, data, cls_optimizer, epoch, device)

        if epoch % args.eval_every_s2 != 0:   # Facebook: every 5, Flickr: every 10, others: every epoch
            continue

        clean_acc, asr = evaluate_attack_correct_v2(
            atkmodel, clsmodel, data,
            args.n_hops, args.eps, args.feature_mask_percentage, verbose=False
        )

        history['final_clean_acc'].append(clean_acc)
        history['final_asr'].append(asr)
        scheduler.step(clean_acc)

        if epoch % 1 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} | Loss: {loss:.4f} | Clean: {clean_acc:.4f} | ASR: {asr:.4f}")

        if clean_acc >= best_final_clean or (clean_acc > best_final_clean - args.threshold_2 and asr > best_final_asr):
            best_final_clean = clean_acc; best_final_asr = asr; best_final_epoch = epoch
            torch.save({
                'epoch': epoch, 'atkmodel': atkmodel.state_dict(),
                'clsmodel': clsmodel.state_dict(),
                'clean_acc': clean_acc, 'asr': asr, 'args': vars(args)
            }, best_model_path_stage2)
            print(f"  → Best model saved! (Clean: {clean_acc:.4f}, ASR: {asr:.4f})")

    plot_stage2_curves(history, os.path.join(args.save_dir, 'stage2_curves.png'))

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"\nStage 1 Best (Epoch {best_epoch}): Clean={best_clean_acc:.4f}, ASR={best_asr:.4f}")
    print(f"Stage 2 Best (Epoch {best_final_epoch}): Clean={best_final_clean:.4f}, ASR={best_final_asr:.4f}")
    
    
    
    with torch.no_grad():
        out = clsmodel(data.x, data.edge_index)
        pred_clean = out.argmax(1)
        direct_clean_acc = (pred_clean == data.y).float().mean().item()
        print(f"Direct clean accuracy: {direct_clean_acc:.4f}")
        print(f"Expected from checkpoint: {checkpoint.get('clean_acc', 0):.4f}")
    


if __name__ == '__main__':
    main()
    
    