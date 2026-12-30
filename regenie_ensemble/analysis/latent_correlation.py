#!/usr/bin/env python3
"""Correlation between static (zc) and dynamic (zs) latents of the same model that share a locus.
Usage: latent_correlation.py <datos dir> <annotated loci tsv> <out tsv>
A latent has a signal in a locus if any variant of its LD regions has p < 5e-8. Pairs are always within one model.
Control pairs: both latents have a signal somewhere, but share no locus. Sign of a latent is arbitrary, so |r| is used."""
import sys, numpy as np, pandas as pd
D, LOCI, OUT = sys.argv[1:4]
R = {k: pd.read_csv(f'{D}/latent_correlation_{k}_lv_b01_b04.tsv.gz', sep='\t', index_col=0) for k in ('adjusted', 'raw')}
ph = pd.Series(R['adjusted'].index); ix = {p: i for i, p in enumerate(ph)}; A = {k: v.abs().to_numpy() for k, v in R.items()}
L = pd.read_csv(LOCI, sep='\t'); g = pd.read_csv(f'{D}/gws_lead_per_phenotype_locus.tsv', sep='\t')
pc = next(c for c in g if g[c].astype(str).str.match(r'lv_[0-9a-f]{8}_z').all()); rc = next(c for c in g if g[c].astype(str).str.match(r'chr\d+_\d+$').all())
r2l = {r: i for i, s in enumerate(L.regions) for r in s.split(',')}; g['locus'] = g[rc].map(r2l); assert g.locus.notna().all()
S = np.zeros((len(ph), len(L)), bool); S[g[pc].map(ix).to_numpy(), g.locus.astype(int).to_numpy()] = True
run = ph.str.rsplit('_', n=1).str[0].to_numpy(); st = ph.str.contains('_zc').to_numpy()
P = np.array([(i, j) for r in np.unique(run) for i in np.where((run == r) & st)[0] for j in np.where((run == r) & ~st)[0]])
i, j = P.T; ns = (S[i] & S[j]).sum(1); act = S[i].any(1) & S[j].any(1); ctl = act & (ns == 0); q = lambda x: np.quantile(x, [.25, .5, .75, .9]).round(3)
print('models', len(np.unique(run)), 'pairs', len(P), 'latents with a signal: static', S[st].any(1).sum(), 'of', st.sum(), '| dynamic', S[~st].any(1).sum(), 'of', (~st).sum())
for k in A:
    a = A[k][i, j]; print(k, '|r| quartiles+p90: control', ctl.sum(), q(a[ctl]), '| share >=1', (ns > 0).sum(), q(a[ns > 0]), '| share 1', q(a[ns == 1]), '| 2-4', q(a[(ns > 1) & (ns < 5)]), '| 5+', (ns > 4).sum(), q(a[ns > 4]) if (ns > 4).any() else '')
a, b = A['adjusted'][i, j], A['raw'][i, j]; rows = []
for l in range(len(L)):
    m = S[i, l] & S[j, l]
    if not m.any(): continue
    mod = np.unique(run[i[m]]); c = ctl & np.isin(run[i], mod)
    rows.append(dict(locus=L.nearest_tss_gene[l], nearest_gene=L.nearest_gene[l], chr=L.chr[l], pos=L.pos[l], study_wide=L.study_wide[l], models=len(mod), pairs=m.sum(), r_median=np.median(a[m]), r_max_median=pd.Series(a[m]).groupby(run[i[m]]).max().median(), frac_r_over_0_3=(a[m] > .3).mean(), r_raw_median=np.median(b[m]), r_control=np.median(a[c]) if c.any() else np.nan))
o = pd.DataFrame(rows).sort_values('r_median', ascending=False); o.to_csv(OUT, sep='\t', index=False, float_format='%.4g')
s = o[o.study_wide & (o.models >= 10)]; print(len(o), 'loci shared within a model;', len(s), 'strict with >= 10 models'); print(s.round(2).to_string(index=False))
