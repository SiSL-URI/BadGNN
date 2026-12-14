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

## Requirements

Tested with Python 3.11.

```bash
pip install -r requirements.txt
```

## Repository Structure

```
├── node_classification/     # Cora, CiteSeer, PubMed, Facebook, Flickr, Deezer Europe, ogbn-arxiv
├── graph_classification/    # graph classification attack and evaluation
├── assets/                  # figures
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
@inproceedings{khan2027badgnn,
  title     = {BadGNN: Multi-Class, Adaptive and Learnable Graph Backdoor Attack},
  author    = {Khan, Md Nabi Newaz and Bi, Yu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
