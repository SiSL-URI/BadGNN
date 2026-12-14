source /u/grads/mdnabinewaz_khan/Desktop/Codes/nabi_v1/bin/activate
export CUDA_VISIBLE_DEVICES=1
# Runs attack training, defense evaluation (Prune, Prune+LD, OD) and RIGBD for all 7 datasets.
# Usage: bash run_all.sh

DATASET=Cora python main.py
DATASET=Cora python defense_evaluation.py
DATASET=Cora python evaluate_rigbd.py

DATASET=CiteSeer python main.py
DATASET=CiteSeer python defense_evaluation.py
DATASET=CiteSeer python evaluate_rigbd.py

DATASET=PubMed python main.py
DATASET=PubMed python defense_evaluation.py
DATASET=PubMed python evaluate_rigbd.py

DATASET=Facebook python main.py
DATASET=Facebook python defense_evaluation.py
DATASET=Facebook python evaluate_rigbd.py

DATASET=Flickr python main.py
DATASET=Flickr python defense_evaluation.py
DATASET=Flickr python evaluate_rigbd.py

DATASET=deezer_europe python main.py
DATASET=deezer_europe python defense_evaluation.py
DATASET=deezer_europe python evaluate_rigbd.py

DATASET=ogbn-arxiv python main.py
DATASET=ogbn-arxiv python defense_evaluation.py
DATASET=ogbn-arxiv python evaluate_rigbd.py
