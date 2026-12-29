#!/usr/bin/env python3
"""Static vs dynamic index from the effects in every latent. The rule is fixed in INDEX_RULE.md.
Usage: static_dynamic_index.py <dir with lead_effects/*.tsv.gz> <annotated loci tsv> <out tsv>
Loci with a p < 5e-8 signal in fewer than 10 models get no index (class "few_models")."""
import glob, sys, numpy as np, pandas as pd
E, LOCI, OUT = sys.argv[1:4]; V = ['chr', 'pos', 'rsid', 'allele0', 'allele1']; L = pd.read_csv(LOCI, sep='\t'); MIN = 10
e = pd.concat([pd.read_csv(f, sep='\t', header=None, names=['ph', *V, 'f', 'beta', 'se', 'log10p']).merge(L[V], on=V) for f in sorted(glob.glob(f'{E}/*.tsv.gz'))])
assert not e.duplicated(['ph', *V]).any() and e[['beta', 'se']].notna().all().all()
e['run'] = e.ph.str.rsplit('_', n=1).str[0]; e['kind'] = np.where(e.ph.str.contains('_zs'), 'dynamic', 'static'); e['z'] = (e.beta / e.se).abs()
nph = e.ph.nunique(); assert len(e) == nph * len(L), f'{len(e)} rows, expected {nph} x {len(L)}'
c = e.drop_duplicates('ph').groupby(['run', 'kind']).size().unstack(); eq = c.index[c.static == c.dynamic]
b = e.groupby([*V, 'run', 'kind']).z.max(); TOP = 10
n = (e[e.log10p > -np.log10(5e-8)].groupby(V).run.nunique()).rename('n_models_signal')
def summ(b):  # mean of the TOP best models of each type
    t = b.sort_values(ascending=False).groupby([*V, 'kind']).head(TOP); z = t.groupby([*V, 'kind']).mean().unstack(); z2 = (t ** 2).groupby([*V, 'kind']).mean().unstack()
    r = pd.DataFrame(dict(index=(z.static - z.dynamic) / 2 ** .5, ratio=z2.static / z2.dynamic, z_static_top=z.static, z_dynamic_top=z.dynamic))
    r['class'] = np.where((r['index'] >= 1.96) & (r.ratio >= 1.5), 'static', np.where((r['index'] <= -1.96) & (r.ratio <= 1 / 1.5), 'dynamic', 'unclear')); return r
r = summ(b).join(summ(b[b.index.get_level_values('run').isin(eq)])[['index', 'class']].add_suffix('_equal_n'))
o = L[[*V, 'p', 'study_wide', 'nearest_gene', 'nearest_tss_gene', 'n_runs_lv_static', 'n_runs_lv_dynamic']].merge(r.reset_index(), on=V, validate='1:1'); assert len(o) == len(L)
o = o.merge(n.reset_index(), on=V, how='left'); o['n_models_signal'] = o.n_models_signal.fillna(0).astype(int); few = o.n_models_signal < MIN
o.loc[few, ['index', 'ratio', 'index_equal_n']] = np.nan; o.loc[few, ['class', 'class_equal_n']] = 'few_models'
o.sort_values('index', ascending=False).to_csv(OUT, sep='\t', index=False, float_format='%.4g')
s = o[o.study_wide]; print(nph, 'latents,', len(c), 'models,', len(eq), 'with equal counts;', s['class'].value_counts().to_dict(), '; class changes with equal counts:', (s['class'] != s.class_equal_n).sum())
