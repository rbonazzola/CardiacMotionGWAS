#!/usr/bin/env python3
"""
Merge the significant LD regions whose lead variants are closer than 1 Mb and annotate each locus with genes.

Usage: annotate_loci.py gws_loci.tsv out.tsv ncbiRefSeqCurated.txt.gz ncbiRefSeqSelect.txt.gz gws_lead_per_phenotype_locus.tsv
Gene tables (hg19): https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/

Each locus keeps the lead variant of its strongest region. The counts (n_variants, n_phenotypes, n_runs_*) are those of
all its regions; a phenotype or run with signals in several regions counts once.
nearest_gene / dist_gene_kb   protein-coding gene closest to the lead variant (0 = inside; ties: closest TSS)
dist_tss_kb                   lead variant minus the TSS of nearest_gene, signed by strand (negative = upstream)
nearest_tss_gene / _kb        gene whose TSS is closest, same sign convention
TSS = RefSeq Select transcript, or the longest curated transcript if the gene has none.
The nearest gene is a label, not evidence that the gene is causal.
"""
import sys

import pandas as pd

loci, out, curated, select, leads = sys.argv[1:6]


def load(path):
    g = pd.read_csv(path, sep="\t", header=None, usecols=[1, 2, 3, 4, 5, 12],
                    names=["tx", "chr", "strand", "s", "e", "gene"])
    g = g[g.tx.str.startswith("NM_") & g.chr.str.fullmatch(r"chr\d+")].copy()
    g["chr"] = g.chr.str[3:].astype(int)
    g["tss"] = (g.s + 1).where(g.strand == "+", g.e)
    return g


cur, sel = load(curated), load(select).drop_duplicates(["chr", "gene"])
body = cur.groupby(["chr", "gene"]).agg(s=("s", "min"), e=("e", "max")).reset_index()
body = body[body.e - body.s < 3e6]  # same symbol at distant places
key = ["chr", "gene"]
rest = cur[~cur.set_index(key).index.isin(sel.set_index(key).index)]
rest = rest.assign(l=rest.e - rest.s).sort_values("l", ascending=False).drop_duplicates(key)
tss = pd.concat([sel, rest])

d = pd.read_csv(loci, sep="\t").sort_values(["chr", "pos"])
group = ((d.chr != d.chr.shift()) | (d.pos - d.pos.shift() > 1e6)).cumsum()
regions = d.groupby(group).locus.agg(",".join)
n_variants = d.groupby(group).n_variants.sum()
s = pd.read_csv(leads, sep="\t")
s["g"] = s.locus.map(dict(zip(d.locus, group)))
assert s.g.notna().all(), "the two input files are not from the same results"
n_phenotypes = s.groupby("g").phenotype.nunique()
n_runs = s.groupby(["g", "chamber", "kind"]).run.nunique().unstack(["chamber", "kind"], fill_value=0)
d = d.loc[d.groupby(group).log10p.idxmax()].drop(columns="locus")
d.insert(0, "regions", regions.values)
d["n_variants"], d["n_phenotypes"] = n_variants.values, n_phenotypes.reindex(regions.index).values
for c in ("lv", "rv"):
    for k in ("static", "dynamic"):
        d[f"n_runs_{c}_{k}"] = n_runs[c, k].reindex(regions.index).values if (c, k) in n_runs else 0
d["p"] = 10 ** -d.log10p

rows = []
for r in d.itertuples():
    b = body[body.chr == r.chr]
    dist = (b.s - r.pos).clip(lower=0) + (r.pos - b.e).clip(lower=0)
    t = tss[tss.chr == r.chr]
    t = t.assign(d=(r.pos - t.tss).where(t.strand == "+", t.tss - r.pos))
    t = t.loc[t.d.abs().sort_values(kind="stable").index]
    near, any_ = t[t.gene.isin(b.gene[dist == dist.min()])].iloc[0], t.iloc[0]
    rows.append((near.gene, int(dist.min() / 1000), round(near.d / 1000, 1), any_.gene, round(any_.d / 1000, 1)))
d[["nearest_gene", "dist_gene_kb", "dist_tss_kb", "nearest_tss_gene", "nearest_tss_kb"]] = rows
d.sort_values("log10p", ascending=False).to_csv(out, sep="\t", index=False)
print(f"{len(d)} loci ({int(d.study_wide.sum())} study-wide) from {len(regions.str.split(',').explode())} regions")
