#!/usr/bin/env python3
"""
REGENIE phenotype files for the ensemble_v2 latents (user decision 2026-11-14: all 72 LV + 72 RV runs,
z_c and z_s). One file per run, pheno/<chamber>/<run_id>.tsv: FID IID + every latent, rank-inverse-normal
transformed within that chamber's sample. Columns are named
<chamber>_<run_id[:8]>_<latent> so that runs can be pooled into one REGENIE step-2 batch (white British with BMI, data[/rv]/keep_wb_bmi.txt).
Covariates are not regressed out here: REGENIE gets them (covariates_bmi.tsv).
Also writes pheno/runs.tsv (chamber, run_id, n_latents, file).
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

H = os.path.expanduser("~/scratch")
EXPERIMENTS = {"lv": ("676890864642018688", "data"), "rv": ("921963483589422666", "data/rv")}
id_map = pd.read_csv(f"{H}/prs_cardiac/data/id_map.tsv", sep="\t").set_index("eid")["geno_id"]


def int_transform(x):
    return norm.ppf((rankdata(x) - 0.5) / len(x))


rows = []
for chamber, (exp, sample_dir) in EXPERIMENTS.items():
    keep = pd.read_csv(f"{H}/gwas/{sample_dir}/keep_wb_bmi.txt", sep="\t", header=None)[1]
    os.makedirs(f"{H}/gwas/pheno/{chamber}", exist_ok=True)
    files = sorted(glob.glob(f"{H}/src/CardiacMotion/mlruns/{exp}/*/artifacts/latents/latents.csv"))
    assert len(files) == 72, (chamber, len(files))
    for f in files:
        run_id = f.split("/")[-4]
        lat = pd.read_csv(f).set_index("ID")
        lat = lat[lat.index.isin(id_map.index)]
        lat.index = id_map.loc[lat.index].values
        lat = lat.loc[lat.index.isin(keep)]
        assert len(lat) == len(keep) and lat.notna().all().all(), (run_id, len(lat), len(keep))
        out = lat.apply(int_transform).add_prefix(f"{chamber}_{run_id[:8]}_")
        out.insert(0, "IID", out.index)
        out.insert(0, "FID", out.index)
        path = f"{H}/gwas/pheno/{chamber}/{run_id}.tsv"
        out.to_csv(path, sep="\t", index=False, float_format="%.6g")
        rows.append((chamber, run_id, lat.shape[1], path))
runs = pd.DataFrame(rows, columns=["chamber", "run_id", "n_latents", "file"])
runs.to_csv(f"{H}/gwas/pheno/runs.tsv", sep="\t", index=False)
print(runs.groupby("chamber").n_latents.agg(["count", "sum"]))
