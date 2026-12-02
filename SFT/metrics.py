# -*- coding:utf-8 -*-
"""Metrics computed from the saved test-set probabilities: accuracy, AUC, macro-F1 and Cohen's Kappa (tables of the
paper), balanced accuracy, minority-class recall, expected calibration error, Brier score and negative log-likelihood.

Probability formats written by train.py:
    multiclass : (N, C) softmax probabilities, labels (N, 1)
    binary     : (N,)   sigmoid probability of class 1, labels (N, 1)
    multilabel : (N, L) sigmoid probabilities, labels (N, L)              (ChestMNIST)
"""
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, cohen_kappa_score


def _ece(conf, correct, n_bins=15):
    """Expected calibration error with equal-width confidence bins."""
    conf = np.asarray(conf, dtype=np.float64); correct = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def _binary_block(y, p, thr=0.5):
    """y in {0,1}, p = P(class 1).  Returns the metrics of one binary problem."""
    y = np.asarray(y).astype(int); p = np.asarray(p, dtype=np.float64)
    pred = (p > thr).astype(int)
    rec = [float((pred[y == k] == k).mean()) if (y == k).any() else float('nan') for k in (0, 1)]
    conf = np.where(pred == 1, p, 1.0 - p)
    eps = 1e-7
    return {'acc': float((pred == y).mean()),
            'auc': float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float('nan'),
            'f1_macro': float(f1_score(y, pred, average='macro')),
            'kappa': float(cohen_kappa_score(y, pred)),
            'bacc': float(np.nanmean(rec)), 'recall': rec,
            'ece': _ece(conf, pred == y),
            'brier': float(np.mean((p - y) ** 2)),
            'nll': float(-np.mean(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))))}


def all_metrics(y_true, prob, ttype, minority=None):
    """minority: index of the minority class (least frequent class of the training set); for the multi-label task the
    positive class of every label is the minority, and the per-label metrics are averaged over the labels."""
    y_true = np.asarray(y_true); prob = np.asarray(prob, dtype=np.float64)
    if ttype == 'multilabel':
        blocks = [_binary_block(y_true[:, k], prob[:, k]) for k in range(prob.shape[1])]
        out = {k: float(np.nanmean([b[k] for b in blocks])) for k in ('acc', 'auc', 'f1_macro', 'kappa', 'bacc', 'ece', 'brier', 'nll')}
        out['rec_min'] = float(np.nanmean([b['recall'][1] for b in blocks]))
        out['rec_min_labels'] = [b['recall'][1] for b in blocks]
        return out
    y = y_true.reshape(-1).astype(int)
    if ttype == 'binary':
        b = _binary_block(y, prob.reshape(-1))
        m = int(minority) if minority is not None else int(np.argmin(np.bincount(y, minlength=2)))
        b['rec_min'] = b['recall'][m]; b['minority'] = m
        return b
    n_cls = prob.shape[1]
    pred = prob.argmax(-1)
    rec = [float((pred[y == k] == k).mean()) if (y == k).any() else float('nan') for k in range(n_cls)]
    aucs = [roc_auc_score((y == k).astype(int), prob[:, k]) for k in range(n_cls) if 0 < (y == k).sum() < len(y)]
    onehot = np.eye(n_cls)[y]
    if minority is None:
        cnt = np.bincount(y, minlength=n_cls).astype(float); cnt[cnt == 0] = np.inf
        minority = int(np.argmin(cnt))
    eps = 1e-7
    return {'acc': float((pred == y).mean()), 'auc': float(np.mean(aucs)) if aucs else float('nan'),
            'f1_macro': float(f1_score(y, pred, average='macro')), 'kappa': float(cohen_kappa_score(y, pred)),
            'bacc': float(np.nanmean(rec)), 'recall': rec, 'rec_min': rec[int(minority)], 'minority': int(minority),
            'ece': _ece(prob.max(-1), pred == y), 'brier': float(np.mean(np.sum((prob - onehot) ** 2, axis=1))),
            'nll': float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y], eps, 1))))}
