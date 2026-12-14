import os
import torch

class Args:
    # Pick the dataset here, or run with:  DATASET=PubMed python main.py
    # Cora, CiteSeer, PubMed, Facebook, Flickr, deezer_europe, ogbn-arxiv
    dataset = os.environ.get('DATASET', 'Cora')

    hidden_dim = 128
    num_layers = 2
    epochs = 100
    second_stage_epochs = 10
    train_epoch = 1
    lr = 0.005
    lr_2nd_stg = 0.0025
    lr_atk = 0.002
    eps_ratio = 1.0  
    eps = None        # absolute eps, filled in by load_dataset(): eps_ratio * (x_max - x_min)
    alpha = 0.5  # Balance between clean and poison loss
    poison_ratio = 0.2  # Ratio of nodes to poison during training
    n_hops = 1  # Number of hops for subgraph extraction
    feature_mask_percentage = 0.1  # Percentage of features to perturb (not nodes)
    save_dir = f'./checkpoints_node_backdoor_{dataset}'
    seed = 42
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    weight_decay = 5e-4
    dropout = 0.5
    patience = 30
    threshold_1 = 0.005
    threshold_2 = 0.01
    hidden_dim_atk = 128
    latent_dim = 64
    aux_density = 0.8
    avg_aux_nodes = 20  # Average number of auxiliary nodes for trigger generation
    thrd = 0.5
    sim_loss_weight = 5

    # Feature range used for trigger clipping and for eps.
    # None -> min / max of data.x, computed in load_dataset().
    x_min = None
    x_max = None
    # Clip range used inside the defense files (None -> same as x_min / x_max)
    x_min_def = None
    x_max_def = None

    # main.py
    eval_every_s1 = 1
    eval_every_s2 = 1
    cls_sched_patience = 10
    cls_sched_patience_s2 = 15
    atk_sched_patience = 15

    # defense_evaluation.py / evaluate_rigbd.py
    prune_thresholds = [-1, 0.05]
    retrain_epochs = 250
    retrain_lr = 0.0025
    rigbd_retrain_epochs = 250
    rigbd_retrain_lr = 0.0025
    prune_patience = 100
    prune_sched_patience = 15
    ld_patience = 30
    od_patience = 30
    rigbd_patience = 50

    if dataset == 'Cora':
        atk_sched_patience = 20

    elif dataset == 'CiteSeer':
        atk_sched_patience = 20

    elif dataset == 'PubMed':
        epochs = 150
        x_min, x_max = 0, 1.27
        eps_ratio = 1.0                      
        feature_mask_percentage = 0.15
        thrd = 0.4
        prune_thresholds = [-1, 0.08]

    elif dataset == 'Facebook':
        epochs = 180
        second_stage_epochs = 80
        x_min, x_max = -1.98, 3.01
        eps_ratio = 0.4      
        feature_mask_percentage = 0.15
        threshold_1 = 0.003
        threshold_2 = 0.005
        thrd = 0.25
        sim_loss_weight = 2
        prune_thresholds = [-1, 0.06]
        prune_patience = 50

    elif dataset == 'Flickr':
        epochs = 120
        second_stage_epochs = 50
        x_min, x_max = 0, 1827
        eps_ratio = 0.1             
        alpha = 0.1
        feature_mask_percentage = 0.4
        thrd = 0.5
        sim_loss_weight = 0
        eval_every_s1 = 5
        eval_every_s2 = 5
        prune_thresholds = [-1, 0.16]
        retrain_epochs = 300
        retrain_lr = 0.005
        rigbd_retrain_epochs = 300
        rigbd_retrain_lr = 0.005
        prune_patience = 200
        prune_sched_patience = 25
        ld_patience = 200
        od_patience = 200
        rigbd_patience = 150

    elif dataset == 'deezer_europe':
        epochs = 100
        second_stage_epochs = 20
        x_min, x_max = -7.3, 18
        eps_ratio = 0.2         
        feature_mask_percentage = 0.2
        threshold_1 = 0.003
        threshold_2 = 0.005
        thrd = 0.15
        prune_thresholds = [-1, 0]
        prune_patience = 50

    elif dataset == 'ogbn-arxiv':
        epochs = 500
        second_stage_epochs = 100
        lr = 0.04
        lr_2nd_stg = 0.005
        lr_atk = 0.005
        x_min, x_max = -1.4, 1.65
        x_min_def, x_max_def = -1.4, 1.65     
        eps_ratio = 0.25    
        alpha = 0.3
        feature_mask_percentage = 0.8
        hidden_dim_atk = 256
        latent_dim = 128
        thrd = 0.85
        sim_loss_weight = 8
        cls_sched_patience = 2
        cls_sched_patience_s2 = 3
        atk_sched_patience = 2
        prune_thresholds = [-1, 0.725]
        retrain_epochs = 250
        retrain_lr = 0.01
        rigbd_retrain_epochs = 350
        rigbd_retrain_lr = 0.005
        prune_patience = 100
        ld_patience = 100
        od_patience = 100
        rigbd_patience = 100
        eval_every_s1 = 10
        eval_every_s2 = 10

    else:
        raise ValueError(f'Unknown dataset: {dataset}')
