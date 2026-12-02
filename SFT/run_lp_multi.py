# -*- coding:utf-8 -*-
"""Linear probing of several backbones on one dataset (the dataset is loaded once).
    python run_lp_multi.py --dataset DermaMNIST --backbone dino2_base,dino2_small,biomedclip,medsam
The --backbone argument is a comma-separated list; an optional '@size' suffix selects the input size (e.g. sam_base@1024,
the resolution control of SAM ViT-B/16); without it the input size follows protocol.py.
"""
import os, sys, copy, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_dataset, BACKBONES
from train import add_common_args, run_dir, run_one, setup_env
from protocol import resolve, default_img_size


def main():
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    cfg = resolve(p.parse_args(), mode='lp_multi')
    device = setup_env(cfg)
    t0 = time.time()
    data = load_dataset(cfg.dataset, cfg.medmnist_root, cfg.medimeta_root)
    print('loaded %s in %.0f s' % (cfg.dataset, time.time() - t0), flush=True)
    for item in cfg.backbone.split(','):
        bb, _, size = item.partition('@')
        assert bb in BACKBONES, bb
        c = copy.copy(cfg)
        c.backbone, c.mode, c.lr_e = bb, 'lp', 0.0
        c.img_size = int(size) if size else (cfg.img_size or default_img_size(bb))
        cache = {}
        for s in cfg.seeds:
            c.seed = s
            c.out_dir = run_dir(c, 'lp', 0.0, s)
            try:
                run_one(c, data, device, feat_cache=cache)
            except Exception as e:  # keep going with the next backbone
                print('FAILED %s %s seed %d: %r' % (cfg.dataset, item, s, e), flush=True)
                break
        del cache
    print('finished in %.1f min' % ((time.time() - t0) / 60.0), flush=True)


if __name__ == '__main__':
    main()
