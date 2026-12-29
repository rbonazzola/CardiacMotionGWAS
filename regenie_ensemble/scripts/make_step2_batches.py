#!/usr/bin/env python3
"""
Step-2 batches: the 72 runs of each chamber pooled 12 at a time into one phenotype file
(pheno/batches/<chamber>_bNN.tsv) so the BGEN is decoded once per batch. pheno/batches/batches.tsv lists
batch, chamber, runs (comma-separated) and n_phenotypes.
"""
import os

import pandas as pd

H = os.path.expanduser("~/scratch/gwas")
RUNS_PER_BATCH = 12
runs = pd.read_csv(f"{H}/pheno/runs.tsv", sep="\t")
os.makedirs(f"{H}/pheno/batches", exist_ok=True)
rows = []
for chamber, g in runs.groupby("chamber", sort=False):
    for b, start in enumerate(range(0, len(g), RUNS_PER_BATCH), 1):
        part = g.iloc[start:start + RUNS_PER_BATCH]
        dfs = [pd.read_csv(f, sep="\t").set_index(["FID", "IID"]) for f in part.file]
        assert all(d.index.equals(dfs[0].index) for d in dfs)
        name = f"{chamber}_b{b:02d}"
        pd.concat(dfs, axis=1).reset_index().to_csv(f"{H}/pheno/batches/{name}.tsv", sep="\t", index=False)
        rows.append((name, chamber, ",".join(part.run_id), int(part.n_latents.sum())))
out = pd.DataFrame(rows, columns=["batch", "chamber", "runs", "n_phenotypes"])
out.to_csv(f"{H}/pheno/batches/batches.tsv", sep="\t", index=False)
print(out[["batch", "n_phenotypes"]].to_string(index=False))
