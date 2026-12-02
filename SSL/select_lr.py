# -*- coding:utf-8 -*-
"""Selects the learning rate of every setting of the pseudo-labeling study on validation accuracy and summarizes the
test results.

A setting is (dataset, labeled samples per class, backbone, strategy).  The strategies with a learning-rate grid ('sft',
'sft_lora', 'semi_sft', 'semi_sft_lora') have one folder per learning rate; the learning rate with the highest
best-validation accuracy, averaged over the seeds, is selected (ties: the larger learning rate).  The test set is not
used for the selection.

Files read in every run folder .../seed<k>/ (written by Common_Trainer.py and evaluation.py):
    eval_metrics.npy     validation accuracy and AUC at every evaluation
    test_ndarray.npy     test accuracy and AUC of the checkpoint with the best validation accuracy
    predicted_prob.npy,  predictions and labels of the last evaluation, i.e. of the test set once a run has finished;
    gt.npy               macro-F1 and Cohen's Kappa are computed from them.  They are used only if the accuracy
                         recomputed from them equals the one in test_ndarray.npy (an interrupted run can leave the
                         predictions of a validation pass behind).

    python select_lr.py --root . --out ssl_summary.csv
"""
import os, glob, csv, argparse
import numpy as np

STRATEGIES = ('semi_sft_lora', 'semi_scratch', 'semi_naive', 'semi_sft', 'semi_lp', 'sft_lora', 'scratch', 'naive', 'sft', 'lp')


def f1_kappa(d, test_acc):
    """Macro-F1 and Cohen's Kappa of the saved test predictions, or (nan, nan) if the files are missing, belong to the
    multi-label ChestMNIST or do not reproduce the stored test accuracy."""
    fp, fg = os.path.join(d, 'predicted_prob.npy'), os.path.join(d, 'gt.npy')
    if not (os.path.exists(fp) and os.path.exists(fg)):
        return float('nan'), float('nan')
    from sklearn.metrics import f1_score, cohen_kappa_score
    prob, gt = np.load(fp), np.load(fg)
    if gt.ndim == 2 and gt.shape[1] > 1:
        return float('nan'), float('nan')
    gt = gt.reshape(-1).astype(np.int64)
    pred = (prob.reshape(-1) > 0.5).astype(np.int64) if prob.ndim == 1 or prob.shape[-1] == 1 else prob.argmax(-1)
    if len(pred) != len(gt) or abs(float((pred == gt).mean()) - test_acc) > 1e-6:
        return float('nan'), float('nan')
    return float(f1_score(gt, pred, average='macro')), float(cohen_kappa_score(gt, pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.', help='folder from which Common_Main.py was started (it holds <dataset>_<size>_<size>/...)')
    ap.add_argument('--out', default='ssl_summary.csv')
    a = ap.parse_args()
    runs = {}
    # <root>/<dataset>_<img>_<resize>/<labels per class>/<backbone>_<strategy>/<lr>_Iter<N>/<optimizer settings>/seed<k>/
    for f in sorted(glob.glob(os.path.join(a.root, '*', '*', '*', '*', '*', 'seed*', 'test_ndarray.npy'))):
        d = os.path.dirname(f)
        parts = os.path.relpath(d, a.root).split(os.sep)
        if len(parts) != 6 or not os.path.exists(os.path.join(d, 'eval_metrics.npy')):
            continue
        dataset = parts[0].split('_')[0]
        try:
            n_lab, lr, seed = int(parts[1]), float(parts[3].split('_Iter')[0]), int(parts[5].replace('seed', ''))
        except ValueError:
            continue
        backbone, strategy = None, None
        for s in STRATEGIES:
            if parts[2].endswith('_' + s):
                backbone, strategy = parts[2][:-len(s) - 1], s
                break
        if strategy is None:
            continue
        val = np.load(os.path.join(d, 'eval_metrics.npy'), allow_pickle=True)
        test = np.load(f, allow_pickle=True).reshape(-1)
        f1, kappa = f1_kappa(d, float(test[0]))
        runs.setdefault((dataset, n_lab, backbone, strategy), {}).setdefault(lr, {})[seed] = (float(np.max(val[:, 0])), float(test[0]), float(test[1]), f1, kappa)
    rows = []
    for key in sorted(runs):
        by_lr = runs[key]
        best_lr, best_v = None, -1.0
        for lr in sorted(by_lr, reverse=True):                    # larger learning rate first: it wins a tie
            v = float(np.mean([x[0] for x in by_lr[lr].values()]))
            if v > best_v + 1e-9:
                best_lr, best_v = lr, v
        r = list(by_lr[best_lr].values())
        ok = [x for x in r if not np.isnan(x[3])]                 # seeds with valid test predictions
        rows.append(list(key) + ['%g' % best_lr, len(by_lr), len(r), '%.4f' % best_v,
                                 '%.4f' % np.mean([x[1] for x in r]), '%.4f' % np.std([x[1] for x in r]),
                                 '%.4f' % np.mean([x[2] for x in r]),
                                 ('%.4f' % np.mean([x[3] for x in ok])) if ok else '', ('%.4f' % np.mean([x[4] for x in ok])) if ok else '', len(ok)])
    with open(a.out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'labels_per_class', 'backbone', 'strategy', 'selected_lr', 'n_lr', 'n_seeds', 'val_acc', 'test_acc_mean', 'test_acc_sd',
                    'test_auc_mean', 'test_f1_mean', 'test_kappa_mean', 'n_seeds_f1_kappa'])
        w.writerows(rows)
    print('%d settings written to %s' % (len(rows), a.out))


if __name__ == '__main__':
    main()
