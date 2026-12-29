#!/usr/bin/env python3
"""Build the self-contained GWAS explorer page (no server, no internet needed).
Usage: build_explorer.py <results dir> <annotated loci tsv> <ncbiRefSeqCurated.txt.gz> <out.html> [--note "text"]
<results dir> holds the output of collect_hits.py; <annotated loci tsv> comes from annotate_loci.py."""
import argparse, json, os
import pandas as pd
a = argparse.ArgumentParser(); [a.add_argument(x) for x in ('results', 'loci', 'genes', 'out')]; a.add_argument('--note', default=''); a.add_argument('--effects', help='lead_effects_p1e-5.tsv.gz')
a = a.parse_args(); R = lambda f: pd.read_csv(f'{a.results}/{f}', sep='\t')
L, lead, var, ph = pd.read_csv(a.loci, sep='\t'), R('gws_lead_per_phenotype_locus.tsv'), R('gws_variants_unique.tsv'), R('phenotype_summary.tsv')
g = pd.read_csv(a.genes, sep='\t', header=None, usecols=[1, 2, 3, 4, 5, 12], names=['tx', 'chr', 'strand', 's', 'e', 'gene'])
g = g[g.tx.str.startswith('NM_') & g.chr.str.fullmatch(r'chr\d+')]; g = g.assign(chr=g.chr.str[3:].astype(int))
g = g.groupby(['chr', 'gene', 'strand']).agg(s=('s', 'min'), e=('e', 'max')).reset_index(); g = g[g.e - g.s < 3e6]
of = L.regions.str.split(',').explode(); of = dict(zip(of, of.index)); lead['locus_id'] = lead.locus.map(of); assert lead.locus_id.notna().all()
runs = sorted(ph.phenotype.str.rsplit('_', n=1).str[0].unique()); ri = {r: i for i, r in enumerate(runs)}
leads, vs = dict(tuple(lead.sort_values('log10p', ascending=False).drop_duplicates(['locus_id', 'phenotype']).groupby('locus_id'))), dict(tuple(var.groupby('locus')))
K = lambda k: int(k == 'dynamic'); out = []; V = ['chr', 'pos', 'rsid', 'allele0', 'allele1']; sub = {}
if a.effects:  # best |z| per locus, model and type among signals with p < 1e-5
    e = pd.read_csv(a.effects, sep='\t', header=None, names=['ph', *V, 'f', 'beta', 'se', 'l']).merge(lead[V + ['locus_id']].drop_duplicates(), on=V)
    e['z'] = (e.beta / e.se).abs(); e['run'] = e.ph.str.rsplit('_', n=1).str[0]; e['k'] = e.ph.str.contains('_zs').astype(int)
    for (loc, ru, k), z in e.groupby(['locus_id', 'run', 'k']).z.max().items(): sub.setdefault(loc, []).append([ri[ru], k, round(z, 3)])
for r in L.itertuples():
    regions = r.regions.split(','); main = r.Index
    v = pd.concat([vs[x] for x in regions]).sort_values('pos'); d = leads[main].sort_values('log10p', ascending=False)
    lo, hi = v.pos.min(), v.pos.max(); pad = max(250_000, (hi - lo) * .1); lo, hi = int(max(0, lo - pad)), int(hi + pad)
    q = g[(g.chr == r.chr) & (g.e > lo) & (g.s < hi)].sort_values('s')
    out.append(dict(c=r.chr, p=r.pos, id=r.rsid, l=round(r.log10p, 2), a0=r.allele0, a1=r.allele1, f=round(r.a1freq, 4), inf=round(r.info, 3),
        g=r.nearest_gene, gd=r.dist_gene_kb, t=r.dist_tss_kb, tg=r.nearest_tss_gene, td=r.nearest_tss_kb, n=r.n_phenotypes, st=int(r.study_wide), x=sub.get(main, []),
        ls=r.n_runs_lv_static, ld=r.n_runs_lv_dynamic, rs=r.n_runs_rv_static, rd=r.n_runs_rv_dynamic, w=[lo, hi],
        v=[v.pos.tolist(), v.log10p.round(1).tolist(), [K(k) for k in v.kind], v.rsid.tolist(), v.beta.abs().round(4).tolist()],
        m=[[ri[x.run], x.phenotype.rsplit('_', 1)[1], round(x.log10p, 2), x.rsid, round(x.beta, 4), round(x.se, 4), round(200 * x.a1freq * (1 - x.a1freq) * x.beta ** 2, 4), round(abs(x.beta / x.se), 3)] for x in d.itertuples()],
        G=[[x.gene, x.s, x.e, x.strand] for x in q.itertuples()]))
assert len(out) == len(L)
D = dict(loci=out, runs=runs, nph=len(ph), nlv=sum(r[:2] == 'lv' for r in runs), nrv=sum(r[:2] == 'rv' for r in runs), note=a.note, floor=4.4172 if a.effects else 5.4513, total=3456)
class E(json.JSONEncoder):
    def default(s, o): return o.item()
t = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'template.html')).read()
j = json.dumps(D, cls=E, separators=(',', ':'), allow_nan=False).replace('</', '<\\/')
open(a.out, 'w').write(t.replace('/*DATA*/null', j)); print(len(out), 'loci', round(os.path.getsize(a.out) / 1e6, 1), 'MB')
