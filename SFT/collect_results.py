# -*- coding:utf-8 -*-
"""Collects the finished runs of the supervised benchmark into one file (one record per run).

All metrics are recomputed from the saved test-set probabilities (metrics.py).  By default only the runs that follow the
protocol of the paper are kept (iteration budget of protocol.py, head trained, constant encoder learning rate, mixed
precision); --all_runs 1 keeps every run.

    python collect_results.py --root runs --out results.json
"""
import os, glob, json, argparse, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import MEDMNIST, task_type, num_classes, medimeta_labels, medimeta_split_indices
from metrics import all_metrics
from protocol import default_iters


def train_class_counts(dataset, medmnist_root, medimeta_root):
    """Number of training images per class (per label for the multi-label ChestMNIST)."""
    if dataset in MEDMNIST:
        y = np.load(os.path.join(medmnist_root, dataset.lower() + '_224.npz'))['train_labels']
    else:
        lab = medimeta_labels(dataset, medimeta_root)
        y = lab[medimeta_split_indices(os.path.join(medimeta_root, dataset), 'train')]
    if task_type(dataset) == 'multilabel':
        return np.asarray(y).sum(0).tolist(), int(len(y))
    return np.bincount(np.asarray(y).reshape(-1).astype(int), minlength=num_classes(dataset)).tolist(), int(len(y))


def main():
    home = os.path.expanduser('~')
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', nargs='+', default=[os.environ.get('FMMIC_OUT', os.path.join(os.getcwd(), 'runs'))])
    ap.add_argument('--out', default='results.json')
    ap.add_argument('--all_runs', type=int, default=0)
    ap.add_argument('--medmnist_root', default=os.environ.get('FMMIC_MEDMNIST', os.path.join(home, 'Datasets/MedMNIST')))
    ap.add_argument('--medimeta_root', default=os.environ.get('FMMIC_MEDIMETA', os.path.join(home, 'Datasets/MedIMeta')))
    a = ap.parse_args()
    files = []
    for root in a.root:
        files += sorted(glob.glob(os.path.join(root, '*', '*', '*', 'seed*', 'result.json')))
    records, info, skipped, seen = [], {}, 0, set()
    for f in files:
        r = json.load(open(f))
        ds, d = r['dataset'], os.path.dirname(f)
        if not a.all_runs and (r.get('iters') != default_iters(ds) or int(r.get('frozen_head', 0)) or r.get('lr_schedule', 'const') != 'const'
                               or int(r.get('lp_bn_eval', 0)) or not int(r.get('amp', 1))):
            skipped += 1
            continue
        key = tuple(r.get(k) for k in ('dataset', 'backbone', 'img_size', 'mode', 'lr_e', 'seed', 'iters', 'frozen_head', 'lr_schedule', 'amp', 'lp_bn_eval'))
        assert key not in seen, 'the same run is present twice: %s' % f
        seen.add(key)
        keep = ('dataset', 'backbone', 'mode', 'lr_e', 'seed', 'img_size', 'iters', 'frozen_head', 'amp', 'lp_bn_eval', 'lr_schedule', 'best_val_acc', 'best_iter')
        if r.get('failed'):
            records.append(dict({k: r.get(k) for k in keep}, failed=True))
            continue
        ttype = task_type(ds)
        if ds not in info:
            counts, n_train = train_class_counts(ds, a.medmnist_root, a.medimeta_root)
            minority = None
            if ttype != 'multilabel':
                c = np.array(counts, dtype=float); c[c == 0] = np.inf
                minority = int(np.argmin(c))
            info[ds] = {'minority': minority, 'n_train': n_train}
        y_test = np.load(os.path.join(d, 'test_gt.npy'))
        rec = all_metrics(y_test, np.load(os.path.join(d, 'test_prob.npy')), ttype, info[ds]['minority'])
        rec.update({k: r.get(k) for k in keep})
        rec['n_train'] = info[ds]['n_train']
        rec['n_test'] = int(len(y_test))
        # number of test images of the minority class (the minority-class recall is summarized when it is at least 20)
        rec['n_test_minority'] = None if ttype == 'multilabel' else int((np.asarray(y_test).reshape(-1) == info[ds]['minority']).sum())
        records.append(rec)
    json.dump({'records': records}, open(a.out, 'w'))
    print('%d records written to %s (%d runs outside the protocol left out)' % (len(records), a.out, skipped))


if __name__ == '__main__':
    main()
