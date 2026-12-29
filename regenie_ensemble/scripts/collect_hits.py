"""Collect genome-wide significant hits (p < 5e-8) from extract_hits.sbatch output.

Usage: collect_hits.py <results dir> [--partial]
Loci = LD-independent regions (Berisa & Pickrell EUR hg19), as in CardiacMotionGWAS.
"""
import glob, os, sys
import numpy as np, pandas as pd
R = sys.argv[1]; partial = '--partial' in sys.argv
GWS = -np.log10(5e-8); STUDY = -np.log10(5e-8 / 3456)
BED = os.path.expanduser('~/scratch/src/GWAS_pipeline/data/ld_indep_regions/fourier_ls-all_EUR_hg19_named.bed')
COLS = ['phenotype','chr','pos','rsid','allele0','allele1','a1freq','info','n','beta','se','log10p']

hist = sorted(glob.glob(f'{R}/hist/*.tsv'))
if not partial and len(hist) != 264: sys.exit(f'expected 264 tasks, found {len(hist)}')
n, bins = {}, {}
for f in hist:
    d = pd.read_csv(f, sep='\t', header=None, names=['ph','k','v'], dtype={'k': str})
    for ph, v in d[d.k == 'n'][['ph','v']].itertuples(index=False): n[ph] = n.get(ph, 0) + v
    d = d[~d.k.isin(['n','na'])]
    for ph, g in d.groupby('ph'):
        np.add.at(bins.setdefault(ph, np.zeros(5001)), g.k.astype(int).values, g.v.values)
if not partial and len(n) != 3456: sys.exit(f'expected 3456 phenotypes, found {len(n)}')
# median of chi2(1) is 0.4549364; bins are 0.001 wide
lam = {ph: (np.searchsorted(np.cumsum(h), h.sum() / 2) + .5) / 1000 / 0.4549364 for ph, h in bins.items()}

bed = pd.read_csv(BED); bed['chr'] = bed.chr.astype(int); bed = bed.sort_values(['chr','start'])
out = []
for c in range(1, 23):
    fs = sorted(glob.glob(f'{R}/hits/*_c{c}.tsv.gz'))
    p = [pd.read_csv(f, sep='\t', header=None, names=COLS) for f in fs]
    p = [x[x.log10p > GWS] for x in p if len(x)]
    if not p: continue
    d = pd.concat(p); b = bed[bed.chr == c]
    i = np.searchsorted(b.start.values, d.pos.values, side='right') - 1
    d['locus'] = b.id.values[np.clip(i, 0, None)]   # variants beyond region edges go to the nearest preceding one
    out.append(d)
d = pd.concat(out, ignore_index=True)
s = d.phenotype.str.split('_', expand=True)
d['chamber'], d['run'] = s[0], s[0] + '_' + s[1]
d['kind'] = s[2].str[:2].map({'zc': 'static', 'zs': 'dynamic'})
assert d.kind.notna().all()
d.to_csv(f'{R}/gws_variants_all.tsv.gz', sep='\t', index=False)

lead = d.loc[d.groupby(['phenotype','locus']).log10p.idxmax()].sort_values(['chr','pos'])
lead.to_csv(f'{R}/gws_lead_per_phenotype_locus.tsv', sep='\t', index=False)
best = d.loc[d.groupby(['chr','pos','rsid','allele0','allele1']).log10p.idxmax()].sort_values(['chr','pos'])
cnt = d.groupby(['chr','pos','rsid','allele0','allele1']).phenotype.nunique().rename('n_phenotypes').reset_index()
best = best.merge(cnt).rename(columns={'phenotype': 'best_phenotype'})
best.to_csv(f'{R}/gws_variants_unique.tsv', sep='\t', index=False)
loc = d.loc[d.groupby('locus').log10p.idxmax()].set_index('locus')[['chr','pos','rsid','allele0','allele1','a1freq','info','beta','se','log10p','phenotype']]
loc = loc.rename(columns={'phenotype': 'best_phenotype'})
loc['n_variants'] = d.groupby('locus').rsid.nunique()
loc['n_phenotypes'] = d.groupby('locus').phenotype.nunique()
for ch in ('lv','rv'):
    for k in ('static','dynamic'):
        loc[f'n_runs_{ch}_{k}'] = d[(d.chamber == ch) & (d.kind == k)].groupby('locus').run.nunique()
loc = loc.fillna({c: 0 for c in loc if c.startswith('n_runs')}).astype({c: int for c in loc if c.startswith('n_runs')})
loc['study_wide'] = loc.log10p > STUDY
loc.sort_values(['chr','pos']).to_csv(f'{R}/gws_loci.tsv', sep='\t')
ph = pd.DataFrame({'n_variants': pd.Series(n), 'lambda_gc': pd.Series(lam)})
ph['n_gws_variants'] = d.groupby('phenotype').size(); ph['n_gws_loci'] = lead.groupby('phenotype').size()
ph.fillna(0).rename_axis('phenotype').to_csv(f'{R}/phenotype_summary.tsv', sep='\t')
print(f'phenotypes {len(n)}; with a hit {lead.phenotype.nunique()}; lambda median {ph.lambda_gc.median():.3f} max {ph.lambda_gc.max():.3f}')
print(f'variants per phenotype: min {ph.n_variants.min()} max {ph.n_variants.max()}')
print(f'unique GWS variants {len(best)}; loci {len(loc)}; loci at 5e-8/3456: {int(loc.study_wide.sum())}')
