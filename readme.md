<div align="center">

# BadGNN: Multi-Class, Adaptive and Learnable Graph Backdoor Attack

**Md Nabi Newaz Khan, Yu Bi**

**AAAI 2027**

[![Paper](https://arxiv.org/abs/2612.11681](PAPER_LINK)

</div>

Official PyTorch implementation of **BadGNN**, a multi-target graph backdoor attack where a single learnable trigger generator can redirect a poisoned input to any attacker-chosen class, for both node and graph classification.

<p align="center">
  <img src="overview.png" alt="BadGNN overview" width="90%">
</p>

## Abstract
Graph neural networks (GNNs) are widely deployed in high-stakes applications yet remain vulnerable to backdoor attacks that induce misclassification when a trigger is present. Early graph backdoor methods rely on both node attribute and topology modification yet overlook the structural context surrounding the target node, thereby limiting the adaptability and stealthiness of the generated triggers. Our empirical analysis shows that these limitations lead to substantial degradation in attack performance under multi-target and defense-aware scenarios. In this paper, we propose BadGNN, a unified backdoor attack framework for both node and graph classification that operates exclusively through learnable node-feature perturbations, leaving topology intact. The core of BadGNN is a novel multi-class conditional (MCC) trigger generator that combines class-conditional auxiliary graph augmentation with a graph encoder–decoder model, enabling the generation of target-aware and neighboring-context adaptive backdoor triggers across variable-sized graph structures. To further improve attack stealthiness and robustness, we design a gradient-based adaptive mask generator that selects the most attack-effective features while preserving local neighborhood similarity. Comprehensive experiments spanning eleven benchmark datasets, three victim GNN models and multiple defense pipelines demonstrate that BadGNN delivers state-of-the-art performance across diverse settings.

## Requirements

Tested with Python 3.11.

```bash
pip install -r requirements.txt
```

## Repository Structure

```
├── node_classification/     # Cora, CiteSeer, PubMed, Facebook, Flickr, Deezer Europe, ogbn-arxiv
├── graph_classification/    # graph classification attack and evaluation
└── requirements.txt
```

## Usage

### Node classification

Run all seven datasets (attack, then defenses):

```bash
cd node_classification
bash run_all.sh
```

Or run a single dataset:

```bash
DATASET=Cora python main.py                # train the attack
DATASET=Cora python defense_evaluation.py  # Prune, Prune+LD, OD
DATASET=Cora python evaluate_rigbd.py      # RIGBD
```

Dataset names: `Cora`, `CiteSeer`, `PubMed`, `Facebook`, `Flickr`, `deezer_europe`, `ogbn-arxiv`.
Hyperparameters are in `config.py`. Checkpoints and results are saved to `checkpoints_node_backdoor_<DATASET>/`.

### Graph classification

```bash
cd graph_classification
python attack.py     # train the attack
python evaluate.py   # evaluate
```

## Citation

```bibtex
@article{khan2026badgnn,
  title={BadGNN: Multi-Class, Adaptive, and Learnable Graph Backdoor Attack},
  author={Khan, Md Nabi Newaz and Bi, Yu},
  journal={arXiv preprint arXiv:2612.11681},
  year={2026}
}
```
