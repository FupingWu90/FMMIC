# -*- coding:utf-8 -*-
"""Tables and statistics of the supervised benchmark from the records written by collect_results.py.

    python summarize.py --records results.json --out summary

Writes <out>/summary.md (overall table, selected learning rates, mean ranks, grouped analysis, class balance and
calibration, resolution controls, medical FMs) and <out>/per_dataset.csv (every model on every dataset).

Conventions (Sec. 3.1.3 of the paper):
  * a metric is first averaged over the three seeds of a model-dataset pair;
  * collection-level and overall scores are unweighted means over datasets, and their standard deviation is taken across
    datasets;
  * the encoder learning rate of SFT is the one with the highest validation accuracy of the first seed (ties: the larger
    value);
  * statistical comparisons use the paired Wilcoxon signed-rank test across the 20 datasets; the Holm adjustment is
    applied to the comparisons of one column.
"""
import os, sys, json, csv, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from common import MEDMNIST, MEDIMETA, CNNS, VITS, PAPER_NAME, lr_grid
from protocol import default_img_size

MM = ['RetinaMNIST', 'TissueMNIST', 'OrganSMNIST', 'DermaMNIST', 'OCTMNIST', 'PneumoniaMNIST', 'BreastMNIST', 'OrganCMNIST', 'OrganAMNIST',
      'PathMNIST', 'ChestMNIST', 'BloodMNIST']
MI = ['glaucoma', 'dr_uwf', 'aml', 'fundus', 'mammo_calc', 'mammo_mass', 'skinl_derm', 'skinl_photo']
ALL = MM + MI
assert set(MM) == set(MEDMNIST) and set(MI) == set(MEDIMETA)
MODELS = CNNS + VITS
METRICS = ['acc', 'auc', 'f1_macro', 'kappa']


def load(path, size_of):
    """Records of the runs whose input size is size_of(backbone), as {(dataset, backbone, mode, lr): {seed: record}}."""
    T = {}
    for r in json.load(open(path))['records']:
        if r.get('failed') or r.get('img_size', 224) != size_of(r['backbone']):
            continue
        key = (r['dataset'], r['backbone'], r['mode'], float(r['lr_e']) if r['mode'] == 'sft' else 0.0)
        assert int(r['seed']) not in T.get(key, {}), 'two records for %s seed %s' % (key, r['seed'])
        T.setdefault(key, {})[int(r['seed'])] = r
    return T


def seed_mean(T, ds, bb, mode, lr, m):
    v = [r[m] for r in T.get((ds, bb, mode, lr), {}).values() if r.get(m) is not None and not (isinstance(r[m], float) and np.isnan(r[m]))]
    return float(np.mean(v)) if v else float('nan')


def seed_std(T, ds, bb, mode, lr, m):
    v = [r[m] for r in T.get((ds, bb, mode, lr), {}).values() if r.get(m) is not None]
    return float(np.std(v)) if v else float('nan')


def select_lr(T, ds, bb):
    """Encoder learning rate with the highest best-validation accuracy of the first seed (ties: first value of the grid)."""
    best, best_v = None, -1e9
    for lr in lr_grid(bb):
        rs = {k: r for k, r in T.get((ds, bb, 'sft', lr), {}).items() if k == 0}
        if not rs:
            continue
        v = np.mean([r['best_val_acc'] for r in rs.values()])
        if v > best_v:
            best, best_v = lr, v
    return best


def paired_diff(a, b):
    """B - A, rounded so that exact ties are zero and not floating-point noise."""
    return np.round(np.array(b, dtype=np.float64) - np.array(a, dtype=np.float64), 9)


def wilcoxon(a, b):
    d = paired_diff(a, b)
    if np.all(d == 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method='wilcox', alternative='two-sided').pvalue)


def holm(ps):
    ps = np.array(ps, dtype=float)
    adj, run = np.empty_like(ps), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def fmt_p(p):
    return '<0.001' if p < 0.001 else '%.3f' % p


class Benchmark(object):
    def __init__(self, T):
        self.T, self._sel = T, {}

    def lr(self, ds, bb):
        if (ds, bb) not in self._sel:
            self._sel[(ds, bb)] = select_lr(self.T, ds, bb)
        return self._sel[(ds, bb)]

    def has(self, ds, bb, reg):
        return (ds, bb, 'lp', 0.0) in self.T if reg == 'lp' else self.lr(ds, bb) is not None

    def score(self, ds, bb, reg, m='acc'):
        """Seed-averaged metric in percent (reg: 'lp' or 'sft' at the selected learning rate)."""
        return 100 * (seed_mean(self.T, ds, bb, 'lp', 0.0, m) if reg == 'lp' else seed_mean(self.T, ds, bb, 'sft', self.lr(ds, bb), m))

    def sd(self, ds, bb, reg, m='acc'):
        return 100 * (seed_std(self.T, ds, bb, 'lp', 0.0, m) if reg == 'lp' else seed_std(self.T, ds, bb, 'sft', self.lr(ds, bb), m))

    def val(self, ds, bb, reg):
        rs = self.T[(ds, bb, 'lp', 0.0)] if reg == 'lp' else self.T[(ds, bb, 'sft', self.lr(ds, bb))]
        return float(np.mean([r['best_val_acc'] for r in rs.values()]))

    def group(self, models, reg, m):
        """Per-dataset mean over a group of models."""
        return np.array([np.mean([self.score(ds, bb, reg, m) for bb in models]) for ds in ALL])

    def best(self, models, reg, m):
        """Per dataset, the model of the group with the highest validation accuracy."""
        return np.array([self.score(ds, max(models, key=lambda b: self.val(ds, b, reg)), reg, m) for ds in ALL])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--records', default='results.json')
    ap.add_argument('--out', default='summary')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    B = Benchmark(load(a.records, default_img_size))
    missing = [(ds, bb, reg) for ds in ALL for bb in MODELS for reg in ('lp', 'sft') if not B.has(ds, bb, reg)]
    if missing:
        sys.exit('runs are missing for %d (dataset, model, strategy) combinations, e.g. %s' % (len(missing), missing[:5]))
    md = ['# Supervised benchmark: 16 models, 20 datasets, linear probing (LP) and supervised fine-tuning (SFT)\n']

    # ------------------------------------------------------------------------------------------- overall table
    md.append('## Overall results (mean over the datasets of a collection +- standard deviation across datasets, %)\n')
    for reg, title in (('sft', 'Supervised fine-tuning'), ('lp', 'Linear probing')):
        md.append('### %s\n' % title)
        md.append('| model | ' + ' | '.join('%s %s' % (c, m) for c in ('MedMNIST', 'MedIMeta', 'Overall') for m in ('Acc', 'AUC', 'F1', 'Kappa')) + ' |')
        md.append('|---|' + '---|' * 12)
        for bb in MODELS:
            cells = []
            for dss in (MM, MI, ALL):
                for m in METRICS:
                    v = np.array([B.score(ds, bb, reg, m) for ds in dss])
                    cells.append('%.2f +- %.2f' % (v.mean(), v.std()))
            md.append('| %s | %s |' % (PAPER_NAME[bb], ' | '.join(cells)))
        md.append('')
    sds = {reg: np.mean([B.sd(ds, bb, reg) for ds in ALL for bb in MODELS]) for reg in ('lp', 'sft')}
    md.append('Mean seed-level standard deviation of accuracy: LP %.2f, SFT %.2f points.\n' % (sds['lp'], sds['sft']))

    # ------------------------------------------------------------------------------- selected learning rates
    md.append('## Selected encoder learning rate (exponent of base 10)\n')
    md.append('| model | ' + ' | '.join(ALL) + ' |')
    md.append('|---|' + '---|' * len(ALL))
    for bb in MODELS:
        md.append('| %s | %s |' % (PAPER_NAME[bb], ' | '.join('%d' % int(round(np.log10(B.lr(ds, bb)))) for ds in ALL)))
    md.append('')

    # ---------------------------------------------------------------------------------------- per-dataset csv
    with open(os.path.join(a.out, 'per_dataset.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'model', 'strategy', 'lr_e'] + [x for m in METRICS + ['bacc', 'rec_min', 'ece'] for x in (m + '_mean', m + '_sd')])
        for ds in ALL:
            for bb in MODELS:
                for reg in ('lp', 'sft'):
                    row = [ds, PAPER_NAME[bb], reg.upper(), '' if reg == 'lp' else '%g' % B.lr(ds, bb)]
                    for m in METRICS + ['bacc', 'rec_min', 'ece']:
                        row += ['%.2f' % B.score(ds, bb, reg, m), '%.2f' % B.sd(ds, bb, reg, m)]
                    w.writerow(row)

    # ------------------------------------------------------------------------------------------- mean ranks
    md.append('## Mean rank across the 20 datasets (1 = best; tied models receive the mean of their ranks) and number of datasets ranked first\n')
    md.append('| model | ' + ' | '.join('%s %s' % (r.upper(), m) for r in ('lp', 'sft') for m in ('Acc', 'AUC', 'Kappa')) + ' |')
    md.append('|---|' + '---|' * 6)
    R = {}
    for reg in ('lp', 'sft'):
        for m in ('acc', 'auc', 'kappa'):
            S = np.array([[B.score(ds, bb, reg, m) for bb in MODELS] for ds in ALL])
            rk = np.array([stats.rankdata(-np.round(s, 9)) for s in S])
            R[(reg, m)] = (rk.mean(0), (rk == 1).sum(0))
    for i, bb in enumerate(MODELS):
        md.append('| %s | %s |' % (PAPER_NAME[bb], ' | '.join('%.2f (%d)' % (R[(reg, m)][0][i], R[(reg, m)][1][i]) for reg in ('lp', 'sft') for m in ('acc', 'auc', 'kappa'))))
    md.append('')

    # ------------------------------------------------------------------------------------ grouped analysis
    g, b = B.group, B.best
    comps = [
        ('Architecture: CNNs (6) vs ViTs (10), group means', lambda r, m: (g(CNNS, r, m), g(VITS, r, m))),
        ('Architecture: best CNN vs best ViT per dataset (chosen by validation accuracy)', lambda r, m: (b(CNNS, r, m), b(VITS, r, m))),
        ('Objective (ViT-B/16, ImageNet-1k): supervised SAM-C vs self-supervised DINO', lambda r, m: (g(['sam_cls'], r, m), g(['dino_base'], r, m))),
        ('Objective: supervised ViT-B/16 (IN-21k -> 1k) vs DINO ViT-B/16 (IN-1k)', lambda r, m: (g(['vit_b16'], r, m), g(['dino_base'], r, m))),
        ('Objective: classification ViTs excl. SAM (3) vs feature-extraction ViTs (6)',
         lambda r, m: (g(['vit_b16', 'clip_b16', 'sam_cls'], r, m), g(['eva_clip', 'clip_opaif', 'dino_base', 'dino_small', 'dino2_base', 'dino2_small'], r, m))),
        ('Objective (ViT-B/16): segmentation SAM vs classification SAM-C', lambda r, m: (g(['sam_base'], r, m), g(['sam_cls'], r, m))),
        ('Image-text: OpenAI CLIP (no ImageNet fine-tuning) vs CLIP ViT-B/16 (ImageNet fine-tuning)', lambda r, m: (g(['clip_opaif'], r, m), g(['clip_b16'], r, m))),
        ('Data scale: DINO ViT-B/16 (IN-1k) vs DINOv2 ViT-B/14 (LVD-142M); confounded by patch size and input resolution', lambda r, m: (g(['dino_base'], r, m), g(['dino2_base'], r, m))),
        ('Model scale: DINO ViT-S/16 vs DINO ViT-B/16', lambda r, m: (g(['dino_small'], r, m), g(['dino_base'], r, m))),
        ('Model scale: DINOv2 ViT-S/14 vs DINOv2 ViT-B/14', lambda r, m: (g(['dino2_small'], r, m), g(['dino2_base'], r, m))),
        ('CNN design: without (3) vs with (3) residual connections',
         lambda r, m: (g(['vgg16', 'densenet121', 'Incept_v3'], r, m), g(['resnet18', 'effi_b4', 'InceptResnet_v2'], r, m))),
    ]
    md.append('## Grouped analysis: B minus A in points (unadjusted p / Holm-adjusted p over the %d comparisons of the column, datasets on which B > A)\n' % len(comps))
    md.append('| A vs B | LP Acc A / B | LP dAcc | LP Kappa A / B | LP dKappa | SFT Acc A / B | SFT dAcc | SFT Kappa A / B | SFT dKappa |')
    md.append('|---|' + '---|' * 8)
    G = {}
    for reg in ('lp', 'sft'):
        for m in ('acc', 'kappa'):
            raw = []
            for name, fn in comps:
                A, Bv = fn(reg, m)
                raw.append((A.mean(), Bv.mean(), float(np.mean(Bv - A)), wilcoxon(A, Bv), int((paired_diff(A, Bv) > 0).sum())))
            adj = holm([x[3] for x in raw])
            G[(reg, m)] = [x + (float(adj[i]),) for i, x in enumerate(raw)]
    for i, (name, _) in enumerate(comps):
        cells = []
        for reg in ('lp', 'sft'):
            for m in ('acc', 'kappa'):
                A, Bv, d, p, w, ph = G[(reg, m)][i]
                cells += ['%.1f / %.1f' % (A, Bv), '%+.1f (%s / %s, %d)' % (d, fmt_p(p), fmt_p(ph), w)]
        md.append('| %s | %s |' % (name, ' | '.join(cells)))
    md.append('')

    # ------------------------------------------------------------------- gain of SFT over LP and dataset size
    ntr = {ds: next(iter(B.T[(ds, MODELS[0], 'lp', 0.0)].values()))['n_train'] for ds in ALL}
    sizes = np.array([ntr[ds] for ds in ALL])
    md.append('## Gain of SFT over LP (accuracy points) and training-set size\n')
    md.append('| model | Spearman rho (p) | fewer than 2,000 images (%d datasets) | 2,000 to 20,000 (%d) | more than 20,000 (%d) |' % (
        (sizes < 2000).sum(), ((sizes >= 2000) & (sizes <= 20000)).sum(), (sizes > 20000).sum()))
    md.append('|---|---|---|---|---|')
    for label, group in (('DINOv2 ViT-B/14', ['dino2_base']), ('ViT group (10)', VITS), ('CNN group (6)', CNNS)):
        gain = B.group(group, 'sft', 'acc') - B.group(group, 'lp', 'acc')
        rho, p = stats.spearmanr(sizes, gain)
        md.append('| %s | %.2f (%.3f) | %+.1f | %+.1f | %+.1f |' % (label, rho, p, gain[sizes < 2000].mean(), gain[(sizes >= 2000) & (sizes <= 20000)].mean(), gain[sizes > 20000].mean()))
    md.append('')

    # ------------------------------------------------------------------------- class balance and calibration
    rec_ds = []
    for ds in ALL:
        n = next(iter(B.T[(ds, MODELS[0], 'lp', 0.0)].values())).get('n_test_minority')
        if n is None or n >= 20:                      # ChestMNIST (multi-label): the positive class of every label
            rec_ds.append(ds)
    md.append('## Balanced accuracy, minority-class recall and expected calibration error (15 bins), %\n')
    md.append('Means over the 20 datasets; the minority-class recall is averaged over the %d datasets whose minority class has at least 20 test images (%s).\n' % (len(rec_ds), ', '.join(rec_ds)))
    md.append('| model | LP BAcc | LP Rec_min | LP ECE | SFT BAcc | SFT Rec_min | SFT ECE |')
    md.append('|---|---|---|---|---|---|---|')
    for bb in MODELS:
        vals = []
        for reg in ('lp', 'sft'):
            vals += [np.mean([B.score(ds, bb, reg, 'bacc') for ds in ALL]), np.nanmean([B.score(ds, bb, reg, 'rec_min') for ds in rec_ds]),
                     np.mean([B.score(ds, bb, reg, 'ece') for ds in ALL])]
        md.append('| %s | %s |' % (PAPER_NAME[bb], ' | '.join('%.1f' % v for v in vals)))
    md.append('')

    # ------------------------------------------------------------- resolution controls and medical FMs (if run)
    def extra(title, size_of, entries):
        """Overall means of additional runs; each entry is (label, backbone, strategies)."""
        X = Benchmark(load(a.records, size_of))
        rows = []
        for label, bb, regs in entries:
            if all(X.has(ds, bb, reg) for ds in ALL for reg in regs):
                cells = []
                for reg in ('lp', 'sft'):
                    cells += ['%.2f' % np.mean([X.score(ds, bb, reg, m) for ds in ALL]) if reg in regs else '-' for m in METRICS]
                rows.append('| %s | %s |' % (label, ' | '.join(cells)))
        if rows:
            md.append('## %s (overall means over the 20 datasets, %%)\n' % title)
            md.append('| model | LP Acc | LP AUC | LP F1 | LP Kappa | SFT Acc | SFT AUC | SFT F1 | SFT Kappa |')
            md.append('|---|' + '---|' * 8)
            md.extend(rows)
            md.append('')

    extra('Resolution control: DINOv2 ViT-B/14 at 224x224', lambda bb: 224, [('DINOv2 ViT-B/14 at 224x224', 'dino2_base', ('lp', 'sft'))])
    extra('Resolution control: SAM ViT-B/16 at 1024x1024 (linear probing)', lambda bb: 1024, [('SAM ViT-B/16 at 1024x1024', 'sam_base', ('lp',))])
    extra('Medical FMs under the same pipeline', lambda bb: 224, [('BiomedCLIP ViT-B/16', 'biomedclip', ('lp', 'sft')), ('MedSAM ViT-B/16', 'medsam', ('lp', 'sft'))])

    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(md) + '\n')
    print('written: %s and %s' % (os.path.join(a.out, 'summary.md'), os.path.join(a.out, 'per_dataset.csv')))


if __name__ == '__main__':
    main()
