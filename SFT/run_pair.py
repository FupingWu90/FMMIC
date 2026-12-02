# -*- coding:utf-8 -*-
"""All runs of one (dataset, backbone) pair of the supervised benchmark.

  1. linear probing for every seed (--do_lp 1);
  2. SFT with every encoder learning rate of the grid for the first --grid_seeds seeds (default: the first seed);
  3. the encoder learning rate with the highest mean best-validation accuracy of these runs is selected
     (ties: the first, i.e. largest, value of the grid);
  4. SFT with the selected learning rate for the remaining seeds.
The test set is not used for any selection.  Finished runs (result.json present) are skipped, so the script can be
re-started at any time.  Iterations, input size and batch size follow protocol.py unless they are given explicitly.

    python run_pair.py --dataset DermaMNIST --backbone dino2_base
"""
import os, sys, json, argparse, copy, time, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import lr_grid, load_dataset, save_json, ALL_DATASETS, BACKBONES
from train import add_common_args, run_dir, run_one, setup_env
from protocol import resolve


def read_result(d):
    f = os.path.join(d, 'result.json')
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        return json.load(fh)


def selected_lr(path):
    """Encoder learning rate selected by another run of the same pair (its selection.json, or the folder holding it)."""
    f = path if path.endswith('.json') else os.path.join(path, 'selection.json')
    with open(f) as fh:
        return float(json.load(fh)['selected_lr']), f


def main():
    p = add_common_args(argparse.ArgumentParser())
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--grid_seeds', type=int, default=1, help='number of seeds run for every learning rate of the grid')
    p.add_argument('--lrs', type=float, nargs='*', default=None, help='override the learning-rate grid')
    p.add_argument('--do_lp', type=int, default=1)
    p.add_argument('--do_sft', type=int, default=1)
    p.add_argument('--lp_batch_size', type=int, default=0, help='batch size of linear probing (0: protocol of the paper, 64)')
    p.add_argument('--lr_from', default=None, help='selection.json of another run of this pair (or its folder): SFT is run only '
                   'with the learning rate selected there')
    cfg = resolve(p.parse_args(), mode='pair')
    assert cfg.dataset in ALL_DATASETS and cfg.backbone in BACKBONES
    if cfg.lr_from:                                  # resolved before the data are loaded: a missing selection fails at once
        lr, f = selected_lr(cfg.lr_from)
        cfg.lrs = [lr]
        print('learning rate taken from %s: %g' % (f, lr), flush=True)
    device = setup_env(cfg)
    t0 = time.time()
    data = load_dataset(cfg.dataset, cfg.medmnist_root, cfg.medimeta_root)
    print('loaded %s in %.0f s: train %s val %s test %s' % (cfg.dataset, time.time() - t0, tuple(data['train'][0].shape),
                                                           tuple(data['val'][0].shape), tuple(data['test'][0].shape)), flush=True)
    grid = cfg.lrs if cfg.lrs else lr_grid(cfg.backbone)

    def one(mode, lr_e, seed, cache=None):
        c = copy.copy(cfg)
        c.mode, c.lr_e, c.seed = mode, lr_e, seed
        if mode == 'lp' and cfg.lp_batch_size:
            c.batch_size = cfg.lp_batch_size
        c.out_dir = run_dir(cfg, mode, lr_e, seed)
        if mode == 'lp':
            run_one(c, data, device, feat_cache=cache)     # LP failures are caught by the caller
            return read_result(c.out_dir)
        try:
            run_one(c, data, device, feat_cache=cache)
        except Exception:                                 # keep going; no result.json, so a resubmission retries this run
            print('RUN FAILED: %s %s sft lr_e=%g seed=%d\n%s' % (cfg.dataset, cfg.backbone, lr_e, seed, traceback.format_exc()), flush=True)
            import torch; torch.cuda.empty_cache()
        return read_result(c.out_dir)

    if cfg.do_lp:
        cache = {}
        try:
            for s in cfg.seeds:
                one('lp', 0.0, s, cache)
        except Exception as e:                      # keep going: the SFT runs do not depend on LP
            print('LP FAILED for %s %s: %r' % (cfg.dataset, cfg.backbone, e), flush=True)
        del cache
    if not cfg.do_sft:
        return
    gseeds = cfg.seeds[:cfg.grid_seeds]
    for lr in grid:
        for s in gseeds:
            one('sft', lr, s)
    # selection on validation accuracy
    val = {}
    for lr in grid:
        rs = [read_result(run_dir(cfg, 'sft', lr, s)) for s in gseeds]
        rs = [r for r in rs if r is not None]
        if len(rs) == len(gseeds):
            val[lr] = float(np.mean([r['best_val_acc'] for r in rs]))
    if len(val) < len(grid):
        print('grid incomplete, no selection: %s' % val, flush=True)
        return
    best_lr = grid[int(np.argmax([val[lr] for lr in grid]))]
    sel_dir = os.path.join(cfg.out_root, cfg.dataset, '%s_%d' % (cfg.backbone, cfg.img_size))
    name = 'selection%s%s.json' % ('_frozenhead' if cfg.frozen_head else '', '' if cfg.amp else '_fp32')
    save_json({'dataset': cfg.dataset, 'backbone': cfg.backbone, 'img_size': cfg.img_size, 'grid': grid, 'grid_seeds': gseeds,
               'mean_best_val_acc': {('%g' % k): v for k, v in val.items()}, 'selected_lr': best_lr}, os.path.join(sel_dir, name))
    print('selected lr_e = %g  (validation accuracies: %s)' % (best_lr, {('%g' % k): round(v, 4) for k, v in val.items()}), flush=True)
    for s in cfg.seeds:
        one('sft', best_lr, s)
    print('pair finished in %.1f h' % ((time.time() - t0) / 3600.0), flush=True)


if __name__ == '__main__':
    main()
