#!/usr/bin/env python3
"""One row per GWAS run: the hyperparameters that differ between runs, and the final reconstruction metrics.
Reads the MLflow folders directly (no MLflow needed). A metric is its last logged value.
Usage: collect_run_info.py <mlruns dir> <metadata/runs.tsv> <out tsv>"""
import csv, os, sys
from concurrent.futures import ThreadPoolExecutor
MLRUNS, RUNS, OUT = sys.argv[1:4]
EXP = {'lv': '676890864642018688', 'rv': '921963483589422666'}
METRICS = ['val_recon_loss_c', 'val_recon_loss_s', 'val_rec_ratio_to_time_mean', 'test_recon_loss_c', 'test_recon_loss_s', 'test_rec_ratio_to_time_mean']
SKIP = {'platform', 'stopped_epoch', 'end_systole_file'}
def read(r):
    d = f"{MLRUNS}/{EXP[r['chamber']]}/{r['run_id']}"
    p = {k: open(f'{d}/params/{k}').read().strip() for k in os.listdir(f'{d}/params') if k not in SKIP}
    m = {k: open(f'{d}/metrics/{k}').read().split('\n')[:-1][-1].split()[1] if os.path.exists(f'{d}/metrics/{k}') else '' for k in METRICS}
    return ({'run': f"{r['chamber']}_{r['run_id'][:8]}", 'run_id': r['run_id'], 'chamber': r['chamber']}, p, m)
with ThreadPoolExecutor(8) as x:
    rows = list(x.map(read, csv.DictReader(open(RUNS), delimiter='\t')))
keys = sorted({k for _, p, _ in rows for k in p})
keys = [k for k in keys if len({p.get(k, '') for _, p, _ in rows}) > 1 or k.startswith('latent_dim')]
with open(OUT, 'w') as f:
    f.write('\t'.join(['run', 'run_id', 'chamber', *keys, *METRICS]) + '\n')
    for i, p, m in rows:
        f.write('\t'.join([*i.values(), *(p.get(k, '') for k in keys), *(m[k] for k in METRICS)]) + '\n')
