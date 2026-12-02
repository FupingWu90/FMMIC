#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Collects the UKBB results and selects the encoder learning rate on the validation set.

    python tools/collect_results.py --root single_task --update ft        # single-task SFT (also: fz = linear probing, lora, scratch)
    python tools/collect_results.py --mtl_root . --update lora            # multi-task runs (also: ft)

--root / --mtl_root are the folders from which Common_Main.py / CAGrad_Main.py were started (they hold the result folders).

Single-task runs: <root>/<task>/L/<update>_<lr>/<backbone>_Iter<iters>/AdamW_lr0.001_0.9_bs<N>/seed<k>/testout_index.txt
(loss/sampler variants such as *_cb or *_lb are ignored).  For every (backbone, task, seed) the learning rate with the best
validation metric (macro-F1 for sex, MAE for regression; the metric that also selects the checkpoint during training) is
chosen, and the test results of that run are printed.  Only runs whose log ends with a test block are used.
Multi-task runs: <mtl_root>/Save_TrainL/Task[0, 4, 5, 6, 7, 8]/<update>_<lr>/<backbone>_Iter<iters>/<method>/<optim>/seed<k>/
--iters is the iteration budget of the runs (15,000 in the paper).
"""
import os, re, glob, argparse
TASKS = ['Sex', 'Age', 'HbA1c', 'bmi', 'glucose', 'SBP']
num = r'([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan)'   # a number, not followed by the '------' separators
OPTIM_DIR = re.compile(r'^AdamW_lr0\.001_0\.9_bs\d+$')


def blocks(txt):
    """Splits a testout_index.txt into ('val'|'test', text) blocks; a block starts at a line that is exactly 'val:' or 'test:'."""
    out, cur, kind = [], [], None
    for line in txt.split('\n'):
        s = line.strip()
        if s in ('val:', 'test:'):
            if kind is not None:
                out.append((kind, '\n'.join(cur)))
            kind, cur = s[:-1], []
        elif kind is not None:
            cur.append(line)
    if kind is not None:
        out.append((kind, '\n'.join(cur)))
    return out


def parse_single(f):
    bl = blocks(open(f).read())
    out = {'val': [], 'test': None}
    for kind, b in bl:
        if kind == 'val':
            m = re.search(r'MAE:' + num, b) or re.search(r'f1_macro:' + num, b)
            if m:
                out['val'].append(float(m.group(1)))
    tests = [b for kind, b in bl if kind == 'test']
    if not tests:
        return out
    b = tests[-1]                                         # the last test block (a re-run in the same folder appends)
    m = re.search(r'left MAE:' + num + r'.*?right MAE:' + num, b, re.S)
    if m:
        out['test'] = {'L': float(m.group(1)), 'R': float(m.group(2))}
    m = re.search(r'Accuracy left:' + num + r' right:' + num + r'.*?f1_macro left:' + num + r' right:' + num, b, re.S)
    if m:
        out['test'] = {'L': 100 * float(m.group(1)), 'R': 100 * float(m.group(2)), 'F1_L': float(m.group(3)), 'F1_R': float(m.group(4))}
    return out


def parse_mtl_test(f):
    """Metrics of the last test block of a multi-task log: {task: {key: value}}."""
    tests = [b for kind, b in blocks(open(f).read()) if kind == 'test']
    if not tests:
        return None
    res, task = {}, None
    for line in tests[-1].split('\n'):
        m = re.search(r'-{3,}\(\d+\)-{3,}(\w+)-{3,}metrics', line)
        if m:
            task = m.group(1); res[task] = {}; continue
        if task is not None:
            for k, v in re.findall(r'-{3,}(\w+):' + num, line):
                res[task].setdefault(k, float(v))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=None); ap.add_argument('--mtl_root', default=None)
    ap.add_argument('--update', default='ft'); ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--iters', type=int, default=15000)
    a = ap.parse_args()
    it = '_Iter%d' % a.iters
    if a.root:
        rows = {}
        for t in TASKS:
            for d in sorted(glob.glob(os.path.join(glob.escape(a.root), t, 'L', a.update + '_*', '*' + it, '*'))):
                if not OPTIM_DIR.match(os.path.basename(d)):
                    continue
                lr = os.path.basename(os.path.dirname(os.path.dirname(d))).split('_', 1)[1]
                bb = os.path.basename(os.path.dirname(d)).replace(it, '')
                for s in a.seeds:
                    f = os.path.join(d, 'seed%d' % s, 'testout_index.txt')
                    if not os.path.exists(f):
                        continue
                    r = parse_single(f)
                    if r['test'] is None or not r['val']:
                        continue                          # unfinished run
                    best_val = max(r['val']) if t == 'Sex' else min(r['val'])
                    rows.setdefault((bb, t, s), []).append((lr, best_val, r['test']))
        print('single-task %s: learning rate selected by the validation metric (finished runs only)' % a.update)
        for (bb, t, s), cand in sorted(rows.items()):
            pick = (lambda c: c[1]) if t == 'Sex' else (lambda c: -c[1])
            sel = max(cand, key=pick)
            alls = ' | '.join('%s: val %.4f test L %.3f R %.3f' % (c[0], c[1], c[2]['L'], c[2]['R']) for c in sorted(cand, key=lambda c: float(c[0])))
            print('%-12s %-8s seed%d  SELECTED lr=%s  test L %.3f R %.3f %s   [%s]'
                  % (bb, t, s, sel[0], sel[2]['L'], sel[2]['R'], ('F1 %.3f/%.3f' % (sel[2]['F1_L'], sel[2]['F1_R'])) if 'F1_L' in sel[2] else '', alls))
    if a.mtl_root:
        base = os.path.join(glob.escape(a.mtl_root), 'Save_TrainL', glob.escape('Task[0, 4, 5, 6, 7, 8]'))
        files = sorted(glob.glob(os.path.join(base, a.update + '_*', '*' + it, '*', '*', 'seed*', 'testout_index.txt')))
        print('multi-task %s: %d logs' % (a.update, len(files)))
        print('%-48s | %-25s | %s' % ('run', 'Sex acc L/R (F1 L/R)', 'MAE left/right: Age HbA1c BMI glucose SBP'))
        for f in files:
            r = parse_mtl_test(f)
            name = os.path.relpath(os.path.dirname(f), os.path.join(a.mtl_root, 'Save_TrainL', 'Task[0, 4, 5, 6, 7, 8]'))
            if not r:
                print('%-48s | not finished (no test block)' % name); continue
            sx = r.get('Sex', {})
            sex = '%.2f/%.2f (%.3f/%.3f)' % (sx.get('acc_L', float('nan')), sx.get('acc_R', float('nan')), sx.get('f1_L_macro', float('nan')), sx.get('f1_R_macro', float('nan')))
            reg = ' '.join('%.3f/%.3f' % (r.get(t, {}).get('mean_left', float('nan')), r.get(t, {}).get('mean_right', float('nan'))) for t in ('Age', 'HbA1c', 'bmi', 'glucose', 'SBP'))
            print('%-48s | %-25s | %s' % (name, sex, reg))


if __name__ == '__main__':
    main()
