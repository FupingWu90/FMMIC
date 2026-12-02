#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Selects the encoder learning rate of the multi-task SFT runs on the validation set.

    python tools/select_mtl_lr.py --mtl_root .

Every backbone has one run per encoder learning rate and multi-task algorithm:
    <mtl_root>/Save_TrainL/Task[0, 4, 5, 6, 7, 8]/ft_<lr>/<backbone>_Iter<iters>/<method>/<optimizer settings>/seed0/testout_index.txt
During training a checkpoint replaces the current one when the sum over the six tasks of the relative improvements of
the validation metric (macro-F1 for sex, mean absolute error for the regression targets) is positive
(CAGrad_Trainer.py).  This script reads the validation blocks of the logs, finds the checkpoint kept by that rule in
every run and compares the learning rates with the same criterion: the sum over the tasks of the relative improvement
over the mean of the runs.  The run with the largest sum is selected; its test results are printed.  The test set is
not used for the selection.
"""
import os, re, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_results import blocks, parse_mtl_test, num

TASKS = ['Sex', 'Age', 'HbA1c', 'bmi', 'glucose', 'SBP']


def val_blocks(f):
    """Validation metrics of every evaluation of a run: [{task: macro-F1 (sex) or MAE}]."""
    out = []
    for kind, b in blocks(open(f).read()):
        if kind != 'val':
            continue
        d, task = {}, None
        for line in b.split('\n'):
            m = re.search(r'-{3,}\(\d+\)-{3,}(\w+)-{3,}metrics', line)
            if m:
                task = m.group(1); continue
            if task is None:
                continue
            m = re.search(r'f1_macro:' + num, line) if task == 'Sex' else re.search(r'mean_m:' + num, line)
            if m and task not in d:
                d[task] = float(m.group(1))
        if len(d) == len(TASKS):
            out.append(d)
    return out


def kept_checkpoint(vals):
    """Index and validation metrics of the checkpoint kept by the rule of CAGrad_Trainer.py."""
    best = {t: (0.01 if t == 'Sex' else 1000.0) for t in TASKS}
    sel = None
    for i, v in enumerate(vals):
        up = sum(((v[t] - best[t]) / best[t]) if t == 'Sex' else ((best[t] - v[t]) / best[t]) for t in TASKS)
        if up > 0:
            best, sel = dict(v), i
    return sel, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mtl_root', default='.', help='folder from which CAGrad_Main.py was started')
    ap.add_argument('--update', default='ft'); ap.add_argument('--iters', type=int, default=15000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    base = os.path.join(glob.escape(a.mtl_root), 'Save_TrainL', glob.escape('Task[0, 4, 5, 6, 7, 8]'))
    runs = {}
    for f in sorted(glob.glob(os.path.join(base, a.update + '_*', '*_Iter%d' % a.iters, '*', '*', 'seed%d' % a.seed, 'testout_index.txt'))):
        parts = f.split(os.sep)
        lr, bb, method = parts[-6].split('_', 1)[1], parts[-5].replace('_Iter%d' % a.iters, ''), parts[-4]
        vals, test = val_blocks(f), parse_mtl_test(f)
        if not vals or not test:
            continue                                      # unfinished run
        sel, best = kept_checkpoint(vals)
        runs.setdefault((bb, method), {})[lr] = {'val': best, 'test': test, 'ckpt': sel, 'n_val': len(vals)}
    for (bb, method), d in sorted(runs.items()):
        lrs = sorted(d, key=float)
        ref = {t: sum(d[l]['val'][t] for l in lrs) / len(lrs) for t in TASKS}
        crit = {l: sum(((d[l]['val'][t] - ref[t]) / ref[t]) if t == 'Sex' else ((ref[t] - d[l]['val'][t]) / ref[t]) for t in TASKS) for l in lrs}
        sel = max(lrs, key=lambda l: crit[l])
        print('%s / %s: %d learning rates, selected %s' % (bb, method, len(lrs), sel))
        print('   %-8s | validation: %s | criterion | test, left eye: sex acc, MAE of Age HbA1c BMI glucose SBP' % ('lr', ' '.join('%7s' % t for t in TASKS)))
        for l in lrs:
            v, te = d[l]['val'], d[l]['test']
            print('   %-8s | validation: %s | %+9.4f | %6.2f %6.3f %6.3f %6.3f %6.3f %6.3f%s'
                  % (l, ' '.join('%7.4f' % v[t] for t in TASKS), crit[l], te['Sex']['acc_L'], te['Age']['mean_left'], te['HbA1c']['mean_left'],
                     te['bmi']['mean_left'], te['glucose']['mean_left'], te['SBP']['mean_left'], '   <- selected' if l == sel else ''))


if __name__ == '__main__':
    main()
