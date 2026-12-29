#!/usr/bin/env python3
"""
Basic covariates + BMI at the imaging visit (from snp_latent_assoc/ens_v2 covariates_imaging.csv:
weight 21002.2 / height 50.2, imaging-day fallbacks). Samples without BMI are dropped.
Output: <dir>/covariates_bmi.tsv (FID/IID = genetic IDs) and <dir>/keep_wb_bmi.txt (white British with BMI),
for <dir> = data (LV) or data/rv (argument).
"""
import os
import sys

import pandas as pd

H = os.path.expanduser("~/scratch")
D = f"{H}/gwas/" + (sys.argv[1] if len(sys.argv) > 1 else "data")
cov = pd.read_csv(f"{D}/covariates_basic.tsv", sep="\t")
idmap = pd.read_csv(f"{H}/prs_cardiac/data/id_map.tsv", sep="\t")
bmi = pd.read_csv(f"{H}/snp_latent_assoc/ens_v2/data/covars/covariates_imaging.csv", usecols=["ID", "bmi"])
bmi = bmi.rename(columns={"ID": "eid"}).merge(idmap, on="eid")[["geno_id", "bmi"]]
out = cov.merge(bmi, left_on="IID", right_on="geno_id", how="left").drop(columns="geno_id")
wb = set(pd.read_csv(f"{D}/keep_wb.txt", sep=r"\s+", header=None)[0])
miss = out.bmi.isna()
print(f"{len(out)} with basic covariates; {miss.sum()} lack BMI ({out.IID[miss].isin(wb).sum()} of them white British)")
out[~miss].to_csv(f"{D}/covariates_bmi.tsv", sep="\t", index=False)
keep = out.loc[~miss & out.IID.isin(wb), ["FID", "IID"]]
keep.to_csv(f"{D}/keep_wb_bmi.txt", sep="\t", index=False, header=False)
print(f"keep_wb_bmi.txt: {len(keep)}")
