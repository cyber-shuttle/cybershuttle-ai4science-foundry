"""Collect every results_*/<run>/metrics.json into one table.

Run from Car-Design-ShapeNetCar/:
    python scripts/summarize_results.py                       # results_poc (A5) and results_a6 (A6)
    python scripts/summarize_results.py results_poc results_a6 --out results_summary

Writes <out>.csv (one row per run) and <out>.md (the same table, plus mean +/- std over seeds for any
configuration that was run with more than one seed). Needs only the standard library.
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics

COLS = [
    ('run', 'Run', '{}'),
    ('rel_l2_press', 'Pressure err', '{:.4f}'),
    ('rel_l2_velo', 'Speed err', '{:.4f}'),
    ('c_d_rel_err', 'Drag err', '{:.4f}'),
    ('spearman_rho_d', 'Spearman rho', '{:.3f}'),
    ('gpu_ms', 'GPU ms/car', '{:.1f}'),
    ('cpu_ms', 'CPU ms/car', '{:.1f}'),
    ('infer_peak_extra_gpu_mem_mb', 'Extra GPU MB', '{:.0f}'),
    ('trainable_params', 'Trainable params', '{:,}'),
    ('frozen_params', 'Frozen params', '{:,}'),
    ('train_time_s', 'Train s', '{:.0f}'),
    ('best_holdout_epoch', 'Best epoch', '{}'),
]
NUMERIC = ['rel_l2_press', 'rel_l2_velo', 'c_d_rel_err', 'spearman_rho_d', 'gpu_ms', 'cpu_ms']


def load(dirs):
    rows = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, '*', 'metrics.json'))):
            m = json.load(open(path))
            m['source'] = d
            m['gpu_ms'] = 1000 * m['time_per_car_s'] if 'time_per_car_s' in m else None
            c = m.get('cpu_time_per_car_s')
            m['cpu_ms'] = 1000 * c if isinstance(c, (int, float)) else None
            m['seed'] = m['args']['seed']
            m['config'] = re.sub(r'_seed\d+$', '', m['run'])
            rows.append(m)
    return rows


def fmt(row, key, f):
    v = row.get(key)
    return '' if v is None else f.format(v)


def md_table(rows):
    head = [c[1] for c in COLS] + ['Source']
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        out.append('| ' + ' | '.join([fmt(r, k, f) for k, _, f in COLS] + [r['source']]) + ' |')
    return '\n'.join(out)


def seed_table(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r['config'], []).append(r)
    lines = ['| Configuration | Seeds | Pressure err | Speed err | Drag err | Spearman rho |', '|---|---|---|---|---|---|']
    found = False
    for cfg, g in groups.items():
        if len(g) < 2:
            continue
        found = True
        cells = []
        for k in ['rel_l2_press', 'rel_l2_velo', 'c_d_rel_err', 'spearman_rho_d']:
            vals = [x[k] for x in g if x.get(k) is not None]
            cells.append(f'{statistics.mean(vals):.4f} +/- {statistics.stdev(vals):.4f}' if len(vals) > 1 else '')
        lines.append(f'| {cfg} | {sorted(x["seed"] for x in g)} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines) if found else '(no configuration has more than one seed yet)'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('dirs', nargs='*', default=['results_poc', 'results_a6'])
    p.add_argument('--out', default='results_summary')
    a = p.parse_args()
    rows = load([d for d in a.dirs if os.path.isdir(d)])
    if not rows:
        raise SystemExit('no metrics.json found in ' + ', '.join(a.dirs))
    with open(a.out + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([c[0] for c in COLS] + ['source', 'seed'])
        for r in rows:
            w.writerow([r.get(k) for k, _, _ in COLS] + [r['source'], r['seed']])
    text = ('## All runs\n\n' + md_table(rows) + '\n\n## Mean +/- std over seeds (across all folders)\n\n'
            + seed_table(rows) + '\n')
    with open(a.out + '.md', 'w') as f:
        f.write(text)
    print(text)
    print(f'wrote {a.out}.csv and {a.out}.md ({len(rows)} runs)')


if __name__ == '__main__':
    main()
