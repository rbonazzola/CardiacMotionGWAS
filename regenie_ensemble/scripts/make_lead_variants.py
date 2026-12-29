#!/usr/bin/env python3
"""List the lead variants (per phenotype and per LD region) that extract_lead_effects.sbatch reads.
Usage: make_lead_variants.py <results dir> <out tsv>"""
import sys
import pandas as pd
R, OUT = sys.argv[1:3]; K = ['chr', 'pos', 'rsid', 'allele0', 'allele1']
v = pd.concat([pd.read_csv(f'{R}/{f}', sep='\t')[K] for f in ('gws_lead_per_phenotype_locus.tsv', 'gws_loci.tsv')])
v.drop_duplicates().sort_values(['chr', 'pos']).to_csv(OUT, sep='\t', index=False)
