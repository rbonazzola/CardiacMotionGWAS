#!/usr/bin/env python3
"""Static vs dynamic index per locus (provisional: only signals with p < 1e-5 are available).
For each model and type: the best |z| in the locus (all its LD regions). For each type: the mean of its TOP best models.
index = (mean static - mean dynamic) / sqrt(2); ratio = mean z^2 static / mean z^2 dynamic (about the ratio of variance explained).
A model with nothing below 1e-5 counts as that limit (|z| = 4.42). "bound" is True when the weaker type needs that limit
in its top models: the index is then a minimum, not an estimate.
Loci with a p < 5e-8 signal in fewer than 10 models get no index (class "few_models").
Usage: static_dynamic_index_provisional.py <results dir> <annotated loci tsv> <out tsv> <lead_effects_p1e-5.tsv.gz> [TOP=10]"""
import sys, numpy as np, pandas as pd
R, LOCI, OUT, EFF = sys.argv[1:5]; TOP = int(sys.argv[5]) if len(sys.argv) > 5 else 10; T = 4.4172; MIN = 10; V = ['chr', 'pos', 'rsid', 'allele0', 'allele1']
m = pd.read_csv(f'{R}/gws_lead_per_phenotype_locus.tsv', sep='\t'); L = pd.read_csv(LOCI, sep='\t')
p = pd.read_csv(f'{R}/phenotype_summary.tsv', sep='\t').phenotype
c = pd.crosstab(p.str.rsplit('_', n=1).str[0], np.where(p.str.contains('_zs'), 'dynamic', 'static')); eq = set(c.index[c.static == c.dynamic])
of = L.regions.str.split(',').explode(); of = dict(zip(of, of.index)); m['z'] = (m.beta / m.se).abs(); m['locus'] = m.locus.map(of); assert m.locus.notna().all(); sig = m.groupby('locus').run.nunique()
e = pd.read_csv(EFF, sep='\t', header=None, names=['phenotype', *V, 'f', 'beta', 'se', 'log10p']).merge(m[V + ['locus']].drop_duplicates(), on=V)
e['z'] = (e.beta / e.se).abs(); e['run'] = e.phenotype.str.rsplit('_', n=1).str[0]; e['kind'] = np.where(e.phenotype.str.contains('_zs'), 'dynamic', 'static')
b = pd.concat([m, e]).groupby(['locus', 'kind', 'run']).z.max().reset_index(); B = {k: v.set_index('run').z.sort_values(ascending=False) for k, v in b.groupby(['locus', 'kind'])}; none = pd.Series(dtype=float)
def index(loc, keep=None):
    a = []
    for k in ('static', 'dynamic'):
        z = B.get((loc, k), none); z = (z[z.index.isin(keep)] if keep else z).values[:TOP]; a.append((np.r_[z, np.full(TOP - len(z), T)], len(z)))
    (s, ns), (d, nd) = a; return (s.mean() - d.mean()) / 2 ** .5, (s ** 2).mean() / (d ** 2).mean(), (nd if s.mean() > d.mean() else ns) < TOP, s.mean(), d.mean()
out = []
for r in L.itertuples():
    loc = r.Index; n = int(sig[loc])
    out.append((*index(loc), index(loc, eq)[0], n) if n >= MIN else (np.nan, np.nan, False, np.nan, np.nan, np.nan, n))
N = ['index', 'ratio', 'bound', 'z_static_top', 'z_dynamic_top', 'index_equal_n', 'n_models_signal']; L[N] = pd.DataFrame(out, index=L.index)
L['class'] = np.select([L['index'].isna(), (L['index'] >= 1.96) & (L.ratio >= 1.5), (L['index'] <= -1.96) & (L.ratio <= 1 / 1.5)], ['few_models', 'static', 'dynamic'], 'unclear')
L[['chr', 'pos', 'rsid', 'p', 'study_wide', 'nearest_gene', 'nearest_tss_gene', 'n_runs_lv_static', 'n_runs_lv_dynamic', *N, 'class']].sort_values('index', ascending=False).to_csv(OUT, sep='\t', index=False, float_format='%.5g')
