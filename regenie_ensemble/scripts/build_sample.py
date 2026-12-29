#!/usr/bin/env python3
"""
GWAS sample for the CardiacMotion latents, keeping relatives (REGENIE models relatedness through the
step-1 LOCO predictions, so the unrelated subset 22020 is not applied; user decision 2026-10-18).

Filters, in order (eids = phenotype eids, as in the latents):
  latents -> genotyped (22001) -> in the genetic ID bridge -> reported sex (31) == genetic sex (22001)
  -> not a heterozygosity/missingness outlier (22027) -> no sex chromosome aneuploidy (22019)
  -> not excluded from kinship inference (22021 != -1) -> plausible LV volume-time curve
  (CardiacMotion/scripts/volume_curve_qc.py) -> age and centre at imaging present

Basic covariates: sex, age, age^2, sex*age, genotyping array, imaging centre, PC1-20 (22009).
Ancestry: two versions, white British only (22006 == 1; main) and all ancestries, as keep files.

Usage: build_sample.py [--chamber lv|rv]; the volume-curve QC is that of the chamber (RV added 2026-11-14).

Outputs (data/ for lv, as before; data/rv/ for rv):
  sample_funnel.tsv     subjects left after each filter
  sample_qc.tsv         one row per latent subject: every filter as a boolean, `in_gwas`, kinship class
  covariates_basic.tsv  FID IID + covariates for the subjects in_gwas, IDs = genetic IDs (REGENIE format)
  keep_wb.txt, keep_all.txt   FID IID of each sample version (REGENIE --keep)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HOME = os.path.expanduser("~")
ROOT = f"{HOME}/scratch/gwas"
N_PCS = 20
CHAMBERS = {"lv": "left_ventricle", "rv": "right_ventricle"}

parser = argparse.ArgumentParser()
parser.add_argument("--chamber", choices=CHAMBERS, default="lv")
chamber = parser.parse_args().chamber
OUT = f"{ROOT}/data" if chamber == "lv" else f"{ROOT}/data/{chamber}"
os.makedirs(OUT, exist_ok=True)

latents = sorted(glob.glob(f"{HOME}/scratch/src/CardiacMotion/mlruns/*/*/artifacts/latents/latents.csv"))[0]
ids = pd.Index(pd.read_csv(latents, usecols=["ID"]).ID, name="eid")
g = pd.read_csv(f"{ROOT}/data/ukb_genetic_qc_fields.tsv", sep="\t", low_memory=False).set_index("f.eid").reindex(ids)
img = pd.read_csv(f"{HOME}/scratch/snp_latent_assoc/ens_v2/data/covars/ukb_imaging_fields.tsv", sep="\t",
                  usecols=["f.eid", "f.31.0.0", "f.21003.2.0", "f.54.2.0"], low_memory=False).set_index("f.eid").reindex(ids)
id_map = pd.read_csv(f"{HOME}/scratch/prs_cardiac/data/id_map.tsv", sep="\t").set_index("eid")["geno_id"]
vqc = pd.read_csv(f"{HOME}/scratch/src/CardiacMotion/data/volume_qc_{CHAMBERS[chamber]}.csv").set_index("subject_id")

filters = {
    "genotyped": g["f.22001.0.0"].notna(),
    "in_id_bridge": ids.to_series(index=ids).isin(id_map.index),
    "sex_match": img["f.31.0.0"] == g["f.22001.0.0"],
    "not_het_miss_outlier": g["f.22027.0.0"].isna(),
    "no_sex_aneuploidy": g["f.22019.0.0"].isna(),
    "kinship_inferred": g["f.22021.0.0"] != -1,
    "plausible_volume_curve": vqc.plausible.reindex(ids).fillna(False).astype(bool),
    "age_centre_present": img["f.21003.2.0"].notna() & img["f.54.2.0"].notna(),
}
qc = pd.DataFrame(filters)
qc["in_gwas"] = qc.all(axis=1)
qc["in_22020"] = g["f.22020.0.0"] == 1
qc["kinship_22021"] = g["f.22021.0.0"]
qc["white_british"] = g["f.22006.0.0"] == 1
qc.to_csv(f"{OUT}/sample_qc.tsv", sep="\t")

left, rows = pd.Series(True, index=ids), [("latents", len(ids))]
for name in filters:
    left &= qc[name]
    rows.append((name, int(left.sum())))
funnel = pd.DataFrame(rows, columns=["step", "n"])
funnel["lost"] = -funnel.n.diff().fillna(0).astype(int)
funnel.to_csv(f"{OUT}/sample_funnel.tsv", sep="\t", index=False)
print(funnel.to_string(index=False))

s = qc.index[qc.in_gwas]
cov = pd.DataFrame(index=s)
cov["sex"] = g.loc[s, "f.22001.0.0"].astype(int)          # genetic sex, 1 = male
cov["age"] = img.loc[s, "f.21003.2.0"]
cov["age2"] = cov.age ** 2
cov["sex_age"] = cov.sex * cov.age
cov["array_axiom"] = (g.loc[s, "f.22000.0.0"] > 0).astype(int)  # negative batches = UK BiLEVE
centre = img.loc[s, "f.54.2.0"].astype(int)
cov = cov.join(pd.get_dummies(centre, prefix="centre", drop_first=True, dtype=int))
for k in range(1, N_PCS + 1):
    cov[f"PC{k}"] = g.loc[s, f"f.22009.0.{k}"]
assert cov.notna().all().all(), cov.columns[cov.isna().any()].tolist()

geno = id_map.loc[s].astype(int).values
cov.insert(0, "IID", geno)
cov.insert(0, "FID", geno)
cov.to_csv(f"{OUT}/covariates_basic.tsv", sep="\t", index=False)

# two sample versions (user decision 2026-10-18): white British only (main) and all ancestries
for version, mask in {"wb": qc.white_british[s].values, "all": np.ones(len(s), dtype=bool)}.items():
    cov.loc[mask, ["FID", "IID"]].to_csv(f"{OUT}/keep_{version}.txt", sep="\t", index=False, header=False)
    print(f"keep_{version}.txt: {mask.sum()}")
print(f"\nin_gwas: {len(s)} (white British {qc.white_british[s].sum()}, other {(~qc.white_british[s]).sum()}) | "
      f"with relatives (22021 >= 1): {(qc.kinship_22021[s] >= 1).sum()} | outside 22020: {(~qc.in_22020[s]).sum()}")
print(f"centres: {centre.value_counts().to_dict()}")
