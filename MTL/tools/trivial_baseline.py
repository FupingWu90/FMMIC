#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Trivial predictor of Table 3 (UKBB): majority class for sex, training-set median for the regression targets (the
training-set mean is printed as well).

    python tools/trivial_baseline.py --data_root $FMMIC_UKBB/224

It reads <data_root>/{train,vali,test}/lab.pth (the label cache written by dataset.py); if the cache is missing it is
rebuilt from the per-participant *.pth.tar files (slow).  Labels are participant-level, so the baseline is the same
for left and right eyes.  Only aggregate statistics are printed.
"""
import os, glob, argparse
import numpy as np
import torch

TASKS = ['Sex', 'Age', 'HbA1c', 'bmi', 'glucose', 'SBP']
ALL = ['Age', 'Sex', 'HbA1c', 'glucose', 'bmi', 'icd', 'ckd_binary', 'ckd_6stage', 'egfr_6stage', 'diabete', 'SBP']


def load_labels(folder):
    f = os.path.join(folder, 'lab.pth')
    if os.path.exists(f):
        d = torch.load(f, weights_only=False)
    else:
        d = {k: [] for k in ALL}
        for p in sorted(glob.glob(os.path.join(folder, '*pth.tar'))):
            info = torch.load(p, weights_only=False)
            for k in ALL:
                d[k].append(info[k])
    return {k: np.asarray([float(np.asarray(v).reshape(-1)[0]) for v in d[k]], dtype=np.float64) for k in TASKS}


def macro_f1_constant(y, c):
    """Macro-F1 of the predictor that always outputs class c (binary labels)."""
    f1 = []
    for k in (0, 1):
        tp = float(((y == k) & (c == k)).sum()); fp = float(((y != k) & (c == k)).sum()); fn = float(((y == k) & (c != k)).sum())
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=os.path.join(os.environ.get('FMMIC_UKBB', './UKBBRetinal/tensor_data_v1'), '224'))
    a = ap.parse_args()
    tr, va, te = [load_labels(os.path.join(a.data_root, s)) for s in ('train', 'vali', 'test')]
    print('participants: train %d | vali %d | test %d' % (len(tr['Age']), len(va['Age']), len(te['Age'])))
    y_tr, y_te = tr['Sex'].astype(int), te['Sex'].astype(int)
    maj = int(round(y_tr.mean()))
    print('Sex     : train fraction of class 1 = %.4f | test fraction = %.4f | majority class (train) = %d'
          % (y_tr.mean(), y_te.mean(), maj))
    print('          trivial test accuracy = %.2f%% | macro-F1 = %.3f' % (100.0 * (y_te == maj).mean(), macro_f1_constant(y_te, np.full_like(y_te, maj))))
    for t in TASKS[1:]:
        m, med, sd = tr[t].mean(), np.median(tr[t]), tr[t].std()
        print('%-8s: train mean %.3f median %.3f SD %.3f | test MAE of train-mean predictor %.3f | of train-median predictor %.3f | test mean %.3f SD %.3f'
              % (t, m, med, sd, np.abs(te[t] - m).mean(), np.abs(te[t] - med).mean(), te[t].mean(), te[t].std()))
