# -*- coding:utf-8 -*-
"""Protocol of the supervised benchmark (Sec. 3.1.3 of the paper): the settings that depend on the dataset or the model.

Every script of this folder takes --iters, --img_size and --batch_size; a value of 0 (the default) means "as in the paper"
and is filled in by resolve().  An explicit value always wins, e.g. --img_size 224 for the resolution control of
DINOv2 ViT-B/14.
"""

# the five datasets with more than 34,000 training images are trained for 15,000 iterations, all others for 5,000
LARGE_DATASETS = ('TissueMNIST', 'OCTMNIST', 'PathMNIST', 'ChestMNIST', 'OrganAMNIST')
# the DINOv2 checkpoints are run at their native 518x518 input (the 224x224 images are upsampled); all other models at 224x224
NATIVE_518 = ('dino2_base', 'dino2_small')


def default_iters(dataset):
    return 15000 if dataset in LARGE_DATASETS else 5000


def default_img_size(backbone):
    return 518 if backbone in NATIVE_518 else 224


def default_batch_size(backbone, img_size, mode):
    """64 images; 32 for fine-tuning DINOv2 ViT-B/14 at 518x518 (memory)."""
    return 32 if (mode == 'sft' and backbone == 'dino2_base' and img_size == 518) else 64


def resolve(cfg, mode):
    """Fills the arguments left at 0.  mode: None (train.py: one run, cfg.mode is 'lp' or 'sft'), 'pair' (run_pair.py: linear
    probing and fine-tuning of one model) or 'lp_multi' (run_lp_multi.py: linear probing of several models)."""
    if not cfg.iters:
        cfg.iters = default_iters(cfg.dataset)
    if mode == 'lp_multi':                       # the input size is resolved per backbone by the caller
        if not cfg.batch_size:
            cfg.batch_size = 64
        return cfg
    if not cfg.img_size:
        cfg.img_size = default_img_size(cfg.backbone)
    if mode == 'pair':
        if not cfg.batch_size:
            cfg.batch_size = default_batch_size(cfg.backbone, cfg.img_size, 'sft')
        if not cfg.lp_batch_size:
            cfg.lp_batch_size = default_batch_size(cfg.backbone, cfg.img_size, 'lp')
    elif not cfg.batch_size:
        cfg.batch_size = default_batch_size(cfg.backbone, cfg.img_size, cfg.mode)
    return cfg
