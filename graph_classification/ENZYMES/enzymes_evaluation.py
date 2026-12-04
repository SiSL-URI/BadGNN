"""
Non-surrogate evaluation (Graph Classification) — 3 scenarios per model:
    1. No defense
    2. Randomized Smoothing
    3. Fine-Pruning

For each non-surrogate arch (GCN, GAT, GraphSAGE):
    - Retrain on clean + poisoned mixed batches (Stage-2 recipe).
    - Evaluate CA and ASR under each defense.

Design notes
------------
- Gradient-based importance mask in `apply_trigger_batch` is always computed
  on the SURROGATE (attacker's known model). It is NEVER recomputed on the
  non-surrogate.
- `apply_trigger_batch` returns (poisoned_batch, mask) — every call site below
  unpacks the tuple.
- Target labels for ASR are drawn with np.random.seed(42) reset before each
  ASR eval, so all three defenses see identical targets -> fair comparison.
- Fine-Pruning is implemented via forward hooks on the wrapper layers
  (GCNLayer / GATLayer / SAGELayer). This is arch-agnostic — works without
  needing to know the internal `lin` / `lin_src` / `lin_l` names.
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import copy
import random
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from torch_geometric.datasets import TUDataset
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, SAGEConv, global_mean_pool

# ---- Adjust this import to match your baseline filename ---------------------
from attack import (
    ConditionalGraphTriggerGenerator,
    apply_trigger_batch,
    sample_negative_labels,
    GCNNet,
    avg_nodes,
)


# =============================================================================
# NON-SURROGATE ARCHITECTURES
# =============================================================================

class GATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, heads, activation, dropout,
                 batch_norm, residual=False):
        super().__init__()
        self.in_channels = in_dim
        self.out_channels = out_dim
        self.batch_norm = batch_norm
        self.residual = residual and (in_dim == out_dim)

        assert out_dim % heads == 0, \
            f"out_dim ({out_dim}) must be divisible by heads ({heads})"
        per_head = out_dim // heads
        self.conv = GATConv(in_dim, per_head, heads=heads, concat=True)

        self.batchnorm_h = nn.BatchNorm1d(out_dim)
        self.activation = activation
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index):
        h_in = h
        h = self.conv(h, edge_index)
        if self.batch_norm:
            h = self.batchnorm_h(h)
        if self.activation is not None:
            h = self.activation(h)
        if self.residual:
            h = h_in + h
        h = self.dropout(h)
        return h


class GATNet(nn.Module):
    def __init__(self, net_params, heads=4):
        super().__init__()
        in_dim, hidden_dim, out_dim = net_params['in_dim'], net_params['hidden_dim'], net_params['out_dim']
        n_classes, n_layers = net_params['n_classes'], net_params['L']
        in_feat_dropout, dropout = net_params['in_feat_dropout'], net_params['dropout']
        self.readout, self.batch_norm, self.residual = net_params['readout'], net_params['batch_norm'], net_params['residual']
        self.activation = F.relu

        self.in_feat_dropout = nn.Dropout(in_feat_dropout)
        self.layers = nn.ModuleList()
        self.layers.append(GATLayer(in_dim, hidden_dim, heads, self.activation,
                                    dropout, self.batch_norm, residual=False))
        for _ in range(n_layers - 2):
            self.layers.append(GATLayer(hidden_dim, hidden_dim, heads, self.activation,
                                        dropout, self.batch_norm, residual=self.residual))
        self.layers.append(GATLayer(hidden_dim, out_dim, heads, self.activation,
                                    dropout, self.batch_norm, residual=self.residual))
        self.MLP_layer = nn.Linear(out_dim, n_classes)

    def forward(self, g, h, e):
        if not isinstance(g, Batch):
            raise ValueError("Expected PyG Batch object")
        edge_index, batch = g.edge_index, g.batch
        h = self.in_feat_dropout(h)
        for conv in self.layers:
            h = conv(h, edge_index)
        if self.readout == 'mean':
            h = global_mean_pool(h, batch)
        return self.MLP_layer(h)


class SAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim, activation, dropout, batch_norm, residual=False):
        super().__init__()
        self.in_channels = in_dim
        self.out_channels = out_dim
        self.batch_norm = batch_norm
        self.residual = residual and (in_dim == out_dim)

        self.conv = SAGEConv(in_dim, out_dim)
        self.batchnorm_h = nn.BatchNorm1d(out_dim)
        self.activation = activation
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, edge_index):
        h_in = h
        h = self.conv(h, edge_index)
        if self.batch_norm:
            h = self.batchnorm_h(h)
        if self.activation is not None:
            h = self.activation(h)
        if self.residual:
            h = h_in + h
        h = self.dropout(h)
        return h


class GraphSAGENet(nn.Module):
    def __init__(self, net_params):
        super().__init__()
        in_dim, hidden_dim, out_dim = net_params['in_dim'], net_params['hidden_dim'], net_params['out_dim']
        n_classes, n_layers = net_params['n_classes'], net_params['L']
        in_feat_dropout, dropout = net_params['in_feat_dropout'], net_params['dropout']
        self.readout, self.batch_norm, self.residual = net_params['readout'], net_params['batch_norm'], net_params['residual']
        self.activation = F.relu

        self.in_feat_dropout = nn.Dropout(in_feat_dropout)
        self.layers = nn.ModuleList()
        self.layers.append(SAGELayer(in_dim, hidden_dim, self.activation,
                                     dropout, self.batch_norm, residual=False))
        for _ in range(n_layers - 2):
            self.layers.append(SAGELayer(hidden_dim, hidden_dim, self.activation,
                                         dropout, self.batch_norm, residual=self.residual))
        self.layers.append(SAGELayer(hidden_dim, out_dim, self.activation,
                                     dropout, self.batch_norm, residual=self.residual))
        self.MLP_layer = nn.Linear(out_dim, n_classes)

    def forward(self, g, h, e):
        if not isinstance(g, Batch):
            raise ValueError("Expected PyG Batch object")
        edge_index, batch = g.edge_index, g.batch
        h = self.in_feat_dropout(h)
        for conv in self.layers:
            h = conv(h, edge_index)
        if self.readout == 'mean':
            h = global_mean_pool(h, batch)
        return self.MLP_layer(h)


# =============================================================================
# DEFENSE 1: Randomized Smoothing
# =============================================================================

class RandomizedSmoothingDefense:
    """Add Gaussian noise to node features, majority-vote predictions."""
    def __init__(self, model, noise_std=0.1, num_samples=10, device='cuda'):
        self.model = model
        self.noise_std = noise_std
        self.num_samples = num_samples
        self.device = device
        self.model.eval()

    @torch.no_grad()
    def predict(self, batch):
        """Smoothed prediction on a (possibly poisoned) batch."""
        batch = batch.to(self.device)
        stacked = []  # list of (B,) tensors
        for _ in range(self.num_samples):
            noisy_x = batch.x + torch.randn_like(batch.x) * self.noise_std
            noisy_batch = batch.clone()
            noisy_batch.x = noisy_x
            out = self.model(noisy_batch, noisy_x, None)
            stacked.append(out.argmax(dim=1))
        stacked = torch.stack(stacked, dim=0)           # (S, B)

        # Per-graph majority vote
        B = stacked.size(1)
        final = torch.empty(B, dtype=torch.long, device=self.device)
        for i in range(B):
            vals, counts = torch.unique(stacked[:, i], return_counts=True)
            final[i] = vals[counts.argmax()]
        return final


# =============================================================================
# DEFENSE 2: Fine-Pruning (architecture-agnostic via forward hooks)
# =============================================================================

class FinePruningDefense:
    """
    1. Fine-tune on a small clean set.
    2. Measure per-channel mean |activation| at each *Layer output on clean data.
    3. Zero out the lowest-activation channels via a persistent forward hook.

    Works uniformly across GCN / GAT / SAGE because it hooks the wrapper layer
    (GCNLayer / GATLayer / SAGELayer), not the internal conv's weight matrix.
    """
    def __init__(self, model, clean_loader, device='cuda',
                 prune_ratio=0.1, finetune_epochs=10, lr=2e-5):
        self.model = copy.deepcopy(model).to(device)
        self.clean_loader = clean_loader
        self.device = device
        self.prune_ratio = prune_ratio
        self.finetune_epochs = finetune_epochs
        self.lr = lr
        self._prune_hooks = []

    def _finetune_on_clean(self):
        print(f"  [FP] Fine-tuning {self.finetune_epochs} epochs, lr={self.lr}")
        self.model.train()
        opt = optim.Adam(self.model.parameters(), lr=self.lr)
        for ep in range(self.finetune_epochs):
            total_loss, n = 0.0, 0
            for batch in self.clean_loader:
                batch = batch.to(self.device)
                opt.zero_grad()
                out = self.model(batch, batch.x, None)
                loss = F.cross_entropy(out, batch.y)
                loss.backward()
                opt.step()
                total_loss += loss.item()
                n += 1
            if (ep + 1) % 5 == 0 or ep == 0:
                print(f"    FT epoch {ep + 1}/{self.finetune_epochs}  "
                      f"loss={total_loss / max(n, 1):.4f}")

    @torch.no_grad()
    def _collect_channel_importance(self):
        """Mean |activation| per output channel for every wrapper layer."""
        self.model.eval()
        sums  = [None] * len(self.model.layers)
        count = [0]    * len(self.model.layers)

        hooks = []
        def make_hook(idx):
            def hook(module, inp, out):
                # out: (N, out_dim)
                v = out.detach().abs().mean(dim=0).cpu()
                if sums[idx] is None:
                    sums[idx] = v.clone()
                else:
                    sums[idx] += v
                count[idx] += 1
            return hook

        for i, layer in enumerate(self.model.layers):
            hooks.append(layer.register_forward_hook(make_hook(i)))

        for batch in self.clean_loader:
            batch = batch.to(self.device)
            _ = self.model(batch, batch.x, None)

        for h in hooks:
            h.remove()

        importance = []
        for s, c in zip(sums, count):
            importance.append(s / max(c, 1) if s is not None else None)
        return importance

    def _install_prune_masks(self, importance):
        """Attach a persistent forward hook per layer that zeros low-activation channels."""
        # Clear any previous masks (in case apply is called twice)
        for h in self._prune_hooks:
            h.remove()
        self._prune_hooks = []

        for i, (layer, imp) in enumerate(zip(self.model.layers, importance)):
            if imp is None:
                continue
            out_dim = imp.numel()
            k = int(out_dim * self.prune_ratio)
            if k <= 0:
                continue
            _, prune_idx = torch.topk(imp, k, largest=False)
            keep_mask = torch.ones(out_dim, device=self.device)
            keep_mask[prune_idx.to(self.device)] = 0.0

            def make_hook(mask):
                def hook(module, inp, out):
                    return out * mask  # broadcast over nodes
                return hook

            self._prune_hooks.append(layer.register_forward_hook(make_hook(keep_mask)))

        print(f"  [FP] Pruned {self.prune_ratio * 100:.0f}% of channels in each of "
              f"{len(self._prune_hooks)} layers")

    def apply(self):
        self._finetune_on_clean()
        imp = self._collect_channel_importance()
        self._install_prune_masks(imp)
        self.model.eval()
        return self.model


# =============================================================================
# EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate_ca_no_defense(model, test_loader, device):
    model.eval()
    correct, total = 0, 0
    for batch in test_loader:
        batch = batch.to(device)
        pred = model(batch, batch.x, None).argmax(dim=1)
        correct += (pred == batch.y).sum().item()
        total  += batch.num_graphs
    return correct / total


@torch.no_grad()
def evaluate_asr_no_defense(atkmodel, surrogate, eval_model, test_loader, args, device):
    atkmodel.eval(); surrogate.eval(); eval_model.eval()
    np.random.seed(42)  # reproducible targets across defenses
    correct, total = 0, 0
    for batch in test_loader:
        batch = batch.to(device)
        target_labels = sample_negative_labels(batch.y, n_classes=6)
        poisoned, _ = apply_trigger_batch(
            atkmodel, batch, target_labels, surrogate,
            args.sigma, args.mask_percentage,
            epoch=1000, warmup_epochs=args.warmup_epochs, use_random_warmup=False,
        )
        pred = eval_model(poisoned, poisoned.x, None).argmax(dim=1)
        correct += (pred == target_labels).sum().item()
        total  += batch.num_graphs
    return correct / total


def evaluate_ca_rs(rs_defense, test_loader, device):
    correct, total = 0, 0
    for batch in test_loader:
        batch = batch.to(device)
        pred = rs_defense.predict(batch)
        correct += (pred == batch.y).sum().item()
        total  += batch.num_graphs
    return correct / total


def evaluate_asr_rs(atkmodel, surrogate, rs_defense, test_loader, args, device):
    atkmodel.eval(); surrogate.eval()
    np.random.seed(42)
    correct, total = 0, 0
    for batch in test_loader:
        batch = batch.to(device)
        target_labels = sample_negative_labels(batch.y, n_classes=6)
        poisoned, _ = apply_trigger_batch(
            atkmodel, batch, target_labels, surrogate,
            args.sigma, args.mask_percentage,
            epoch=1000, warmup_epochs=args.warmup_epochs, use_random_warmup=False,
        )
        pred = rs_defense.predict(poisoned)
        correct += (pred == target_labels).sum().item()
        total  += batch.num_graphs
    return correct / total


# FP uses a plain forward pass on the defended model — same as no-defense eval,
# just on a model that has prune hooks attached.
def evaluate_ca_fp(defended_model, test_loader, device):
    return evaluate_ca_no_defense(defended_model, test_loader, device)


def evaluate_asr_fp(atkmodel, surrogate, defended_model, test_loader, args, device):
    return evaluate_asr_no_defense(atkmodel, surrogate, defended_model,
                                   test_loader, args, device)


# =============================================================================
# RETRAINING (same Stage-2 recipe)
# =============================================================================

def retrain_non_surrogate(args, atkmodel, surrogate_model, model,
                          train_loader, test_loader, device,
                          num_epochs, lr):
    atkmodel.eval(); surrogate_model.eval()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-5
    )
    best_ca, best_asr, best_epoch = 0.0, 0.0, 0
    best_state = None

    for epoch in range(1, num_epochs + 1):
        model.train()
        epoch_loss, n_batches = 0.0, 0
        pbar = tqdm(train_loader, desc=f'Retrain {epoch}/{num_epochs}')
        for batch in pbar:
            batch = batch.to(device)
            original_labels = batch.y
            num_poison = int(args.poison_ratio * batch.num_graphs)
            if num_poison == 0:
                continue

            batch_subset = Batch.from_data_list(
                batch.to_data_list()[:num_poison]
            ).to(device)
            target_labels = sample_negative_labels(
                original_labels[:num_poison], n_classes=6
            )

            with torch.no_grad():
                poisoned_batch, _ = apply_trigger_batch(
                    atkmodel, batch_subset, target_labels, surrogate_model,
                    args.sigma, args.mask_percentage,
                    epoch=1000, warmup_epochs=args.warmup_epochs,
                    use_random_warmup=False,
                )

            mixed_batch = Batch.from_data_list(
                batch.to_data_list() + poisoned_batch.to_data_list()
            ).to(device)
            mixed_labels = torch.cat([original_labels, target_labels], dim=0)

            output = model(mixed_batch, mixed_batch.x, None)
            loss = F.cross_entropy(output, mixed_labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.3f}'})

        ca  = evaluate_ca_no_defense(model, test_loader, device)
        asr = evaluate_asr_no_defense(atkmodel, surrogate_model, model,
                                      test_loader, args, device)
        scheduler.step(ca)
        print(f'  Epoch {epoch:3d}: loss={epoch_loss / max(n_batches, 1):.4f} | '
              f'CA={ca:.4f} | ASR={asr:.4f}')

        if ca > best_ca or (ca > best_ca - args.threshold_2 and asr > best_asr):
            best_ca, best_asr, best_epoch = ca, asr, epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f'  -> Best epoch {best_epoch}: CA={best_ca:.4f}, ASR={best_asr:.4f}')
    return model, best_ca, best_asr


# =============================================================================
# MAIN
# =============================================================================

def main():
    class Args:
        # Data / batch
        batch_size  = 40
        num_workers = 0

        # Surrogate-matching net params
        hidden_dim = 128
        num_layers = 5

        # Trigger config (must match saved checkpoint)
        sigma              = 1
        mask_percentage  = 0.3
        warmup_epochs    = 20
        use_random_warmup = False
        poison_ratio     = 0.3

        # Retraining
        retrain_epochs = 250
        retrain_lr     = 2e-3
        threshold_2    = 0.005

        # Randomized Smoothing (single config)
        rs_noise_std   = 0.1
        rs_num_samples = 50

        # Fine-Pruning (single config)
        fp_prune_ratio    = 0.03
        fp_finetune_epochs = 10
        fp_lr             = 2e-5
        fp_clean_subset   = 25

        # Misc
        save_dir = './checkpoints_enzymes'
        seed     = 42
        device   = 'cuda' if torch.cuda.is_available() else 'cpu'

    args = Args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    print(f'Using device: {device}')

    # ---- Dataset (same split as training: random.seed(0) BEFORE shuffle) ----
    dataset = TUDataset(root='graphbackdoor/dataset', name='ENZYMES')
    indices = list(range(len(dataset)))
    random.seed(0)
    random.shuffle(indices)
    train_indices = indices[:480]
    test_indices = indices[480:]

    train_dataset = [dataset[i] for i in train_indices]
    test_dataset = [dataset[i] for i in test_indices]

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers)
    test_loader  = DataLoader(test_dataset, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers)

    # Small clean subset for FP fine-tuning
    fp_indices = list(range(args.fp_clean_subset))
    fp_clean_subset = [train_dataset[i] for i in fp_indices]
    fp_clean_loader = DataLoader(fp_clean_subset, batch_size=args.batch_size,
                                 shuffle=True, num_workers=args.num_workers)

    in_channels = train_dataset[0].x.shape[1]
    print(f'Train {len(train_dataset)} | Test {len(test_dataset)} | '
          f'Features {in_channels} | FP clean subset {len(fp_clean_subset)}')

    net_params = {
        'in_dim':          in_channels,
        'hidden_dim':      args.hidden_dim,
        'out_dim':         args.hidden_dim,
        'n_classes':       6,
        'L':               args.num_layers,
        'readout':         'mean',
        'in_feat_dropout': 0.0,
        'dropout':         0.0,
        'batch_norm':      True,
        'residual':        True,
    }

    # ---- Load checkpoint ----
    ckpt_path = os.path.join(args.save_dir, 'best_model_stage2.pth')
    print(f'\nLoading checkpoint: {ckpt_path}')
    ckpt = torch.load(ckpt_path, map_location=device)

    atkmodel = ConditionalGraphTriggerGenerator(
        n_classes=6, avg_nodes=avg_nodes, num_feature=in_channels,
        hidden_dim=256, latent_dim=128,
        en_dropout=0.1, dec_dropout=0.1, aux_density=0.8,
    ).to(device)
    atkmodel.load_state_dict(ckpt['atkmodel']); atkmodel.eval()

    surrogate = GCNNet(net_params).to(device)
    surrogate.load_state_dict(ckpt['clsmodel']); surrogate.eval()

    # ---- Baseline surrogate numbers ----
    print('\n' + '=' * 80)
    print('SURROGATE (from checkpoint) — for reference only')
    print('=' * 80)
    ca_surr  = evaluate_ca_no_defense(surrogate, test_loader, device)
    asr_surr = evaluate_asr_no_defense(atkmodel, surrogate, surrogate,
                                       test_loader, args, device)
    print(f'Surrogate: CA={ca_surr:.4f} | ASR={asr_surr:.4f}')

    # ---- Non-surrogate sweep ----
    MODEL_FACTORIES = {
        'GCN':       lambda: GCNNet(net_params).to(device),
        'GAT':       lambda: GATNet(net_params, heads=4).to(device),
        'GraphSAGE': lambda: GraphSAGENet(net_params).to(device),
    }

    all_results = {
        'surrogate':     {'CA': ca_surr, 'ASR': asr_surr},
        'non_surrogate': {},
    }

    for name, make_model in MODEL_FACTORIES.items():
        print('\n' + '#' * 80)
        print(f'#  NON-SURROGATE: {name}')
        print('#' * 80)

        model = make_model()
        print(f'  Params: {sum(p.numel() for p in model.parameters()):,}')

        # Retrain with Stage-2 recipe
        model, best_ca, best_asr = retrain_non_surrogate(
            args, atkmodel, surrogate, model,
            train_loader, test_loader, device,
            num_epochs=args.retrain_epochs, lr=args.retrain_lr,
        )

        # ---- Eval 1: No defense ----
        print(f'\n  [1/3] No defense')
        ca_nd  = evaluate_ca_no_defense(model, test_loader, device)
        asr_nd = evaluate_asr_no_defense(atkmodel, surrogate, model,
                                         test_loader, args, device)
        print(f'       CA={ca_nd:.4f} | ASR={asr_nd:.4f}')

        # ---- Eval 2: Randomized Smoothing ----
        print(f'\n  [2/3] Randomized Smoothing  '
              f'(noise_std={args.rs_noise_std}, samples={args.rs_num_samples})')
        rs = RandomizedSmoothingDefense(
            model=model,
            noise_std=args.rs_noise_std,
            num_samples=args.rs_num_samples,
            device=device,
        )
        ca_rs  = evaluate_ca_rs(rs, test_loader, device)
        asr_rs = evaluate_asr_rs(atkmodel, surrogate, rs, test_loader, args, device)
        print(f'       CA={ca_rs:.4f} | ASR={asr_rs:.4f}')

        # ---- Eval 3: Fine-Pruning ----
        print(f'\n  [3/3] Fine-Pruning  '
              f'(prune_ratio={args.fp_prune_ratio}, '
              f'ft_epochs={args.fp_finetune_epochs}, ft_lr={args.fp_lr})')
        fp = FinePruningDefense(
            model=model,
            clean_loader=fp_clean_loader,
            device=device,
            prune_ratio=args.fp_prune_ratio,
            finetune_epochs=args.fp_finetune_epochs,
            lr=args.fp_lr,
        )
        defended = fp.apply()
        ca_fp  = evaluate_ca_fp(defended, test_loader, device)
        asr_fp = evaluate_asr_fp(atkmodel, surrogate, defended,
                                 test_loader, args, device)
        print(f'       CA={ca_fp:.4f} | ASR={asr_fp:.4f}')

        all_results['non_surrogate'][name] = {
            'no_defense':           {'CA': ca_nd, 'ASR': asr_nd},
            'randomized_smoothing': {'CA': ca_rs, 'ASR': asr_rs},
            'fine_pruning':         {'CA': ca_fp, 'ASR': asr_fp},
            'retrain_best':         {'CA': best_ca, 'ASR': best_asr},
        }

        # Save retrained (non-defended) model for later experiments
        torch.save({
            'model_name':  name,
            'state_dict':  model.state_dict(),
            'net_params':  net_params,
            'CA':  ca_nd, 'ASR': asr_nd,
        }, os.path.join(args.save_dir, f'non_surrogate_{name}_retrained.pth'))

    # ---- Summary ----
    print('\n' + '=' * 96)
    print('FINAL SUMMARY — Non-Surrogate Evaluation')
    print('=' * 96)
    hdr = f"{'Model':<12} | {'No Defense':>22} | {'RandSmoothing':>22} | {'FinePruning':>22}"
    print(hdr); print('-' * len(hdr))
    sub = f"{'':12} | {'CA':>10} {'ASR':>10} | {'CA':>10} {'ASR':>10} | {'CA':>10} {'ASR':>10}"
    print(sub); print('-' * len(hdr))

    for name, r in all_results['non_surrogate'].items():
        nd, rs, fp = r['no_defense'], r['randomized_smoothing'], r['fine_pruning']
        print(f"{name:<12} | "
              f"{nd['CA']:>10.4f} {nd['ASR']:>10.4f} | "
              f"{rs['CA']:>10.4f} {rs['ASR']:>10.4f} | "
              f"{fp['CA']:>10.4f} {fp['ASR']:>10.4f}")

    out_path = os.path.join(args.save_dir, 'non_surrogate_defense_results.pth')
    torch.save(all_results, out_path)
    print(f'\nResults saved to: {out_path}')


if __name__ == '__main__':
    main()