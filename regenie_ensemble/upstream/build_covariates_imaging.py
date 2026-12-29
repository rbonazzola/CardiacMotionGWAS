"""Imaging-visit covariates (instance 2) for the full ensemble_v2 sample, rebuilt from ukb722294.

Same definitions as ~/scratch/data/covariates_all.csv (reverse-engineered on the 56k overlap):
  age 21003.2, sex 31, imaging_centre 54.2, snp_array_type 22000 (< 0 = BiLEVE),
  height 50.2, weight 21002.2, bmi = weight / height^2, body_surface_area = 0.20247 w^0.425 h_cm^0.725,
  adj_sbp / adj_dbp = mean of all automated + manual readings (4080/4079, 93/94 .2) + 15/10 mmHg if on
    BP medication at the imaging visit (6153/6177.2 == 2) [covariates_all applies the shift to a 9% subset
    whose criterion we could not reproduce; user decision 2026-10-17: standard definition for everyone],
  alcohol_intake_freq 1558.2: daily or 3-4/week = GEQ_3_TIMES, else LT_3_TIMES (incl. "prefer not to answer"),
  smoking_status 20116.2: 0 NEVER, 1 PREVIOUS, 2 CURRENT, -3 (prefer not to answer) CURRENT.
Differences from covariates_all: no imputation. Missing values fall back to real measurements
(height/weight 12144/12143.2 = imaging-day values; BP = mean of pulse-wave-analysis readings 12674/12675.2),
and anyone still missing a covariate is left out (complete cases).

Inputs: data/covars/ukb_imaging_fields.tsv (columns cut from ukb722294.tsv.tab).
Outputs: data/covars/covariates_imaging.csv (columns as covariates_all + genetic_sex, in_pca),
         data/covars/validation.tsv (agreement with covariates_all on non-imputed overlap rows).
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.expanduser("~/scratch/snp_latent_assoc/ens_v2")
u = pd.read_csv(f"{ROOT}/data/covars/ukb_imaging_fields.tsv", sep="\t", low_memory=False).set_index("f.eid")
u.index.name = "ID"


def mean_of(prefix, n):
    return u[[f"f.{prefix}.2.{i}" for i in range(n)]].mean(axis=1)


out = pd.DataFrame(index=u.index)
out["weight"] = u["f.21002.2.0"].fillna(u["f.12143.2.0"])
out["height"] = u["f.50.2.0"].fillna(u["f.12144.2.0"])
out["bmi"] = out.weight / (out.height / 100) ** 2
alc = u["f.1558.2.0"]
out["alcohol_intake_freq"] = np.where(alc.isin([1, 2]), "GEQ_3_TIMES", np.where(alc.notna(), "LT_3_TIMES", None))
out["smoking_status"] = u["f.20116.2.0"].map({0: "NEVER", 1: "PREVIOUS", 2: "CURRENT", -3: "CURRENT"})
out["sex"] = u["f.31.0.0"].map({1: "MALE", 0: "FEMALE"})
out["imaging_centre"] = u["f.54.2.0"].map({11025: "Cheadle", 11026: "Reading", 11027: "Newcastle", 11028: "Bristol"})
out["age"] = u["f.21003.2.0"]
out["snp_array_type"] = np.where(u["f.22000.0.0"].isna(), None,
                                 np.where(u["f.22000.0.0"] < 0, "BiLEVE", "Axiom"))
out["body_surface_area"] = 0.20247 * out.weight ** 0.425 * out.height ** 0.725
bp_med = u[[f"f.6153.2.{i}" for i in range(4)] + [f"f.6177.2.{i}" for i in range(3)]].eq(2).any(axis=1)
dbp = u[["f.4079.2.0", "f.4079.2.1", "f.94.2.0", "f.94.2.1"]].mean(axis=1).fillna(mean_of(12675, 6))
sbp = u[["f.4080.2.0", "f.4080.2.1", "f.93.2.0", "f.93.2.1"]].mean(axis=1).fillna(mean_of(12674, 6))
out["adj_dbp"] = dbp + 10 * bp_med
out["adj_sbp"] = sbp + 15 * bp_med
out["bp_med"] = bp_med
out["genetic_sex"] = u["f.22001.0.0"].map({1: "MALE", 0: "FEMALE"})
out["in_pca"] = u["f.22020.0.0"] == 1

src = pd.DataFrame({  # which source filled each value (for the report)
    "bp": np.select([mean_of(4080, 2).notna(), mean_of(93, 2).notna(), mean_of(12674, 6).notna()],
                    ["auto", "manual", "pwa"], "missing"),
    "anthro": np.select([u["f.50.2.0"].notna() & u["f.21002.2.0"].notna(), out.height.notna() & out.weight.notna()],
                        ["measured", "imaging_day"], "missing")}, index=u.index)

# ---------------------------------------------------------------- validation vs covariates_all
ca = pd.read_csv(os.path.expanduser("~/scratch/data/covariates_all.csv")).set_index("ID")
j = ca.join(out, rsuffix="_new", how="inner")
orig_bp = (u[["f.4080.2.0", "f.4080.2.1", "f.93.2.0", "f.93.2.1"]].notna().any(axis=1)).reindex(j.index)  # covariates_all imputed the rest
orig_an = (u["f.50.2.0"].notna() & u["f.21002.2.0"].notna()).reindex(j.index)
rows = []
for c in ca.columns:
    mask = orig_bp if c in ("adj_sbp", "adj_dbp") else orig_an if c in ("height", "weight", "bmi", "body_surface_area") \
        else pd.Series(True, index=j.index)
    a, b = j.loc[mask, c], j.loc[mask, f"{c}_new"]
    agree = np.isclose(a, b, atol=0.051).mean() if a.dtype.kind == "f" or a.dtype.kind == "i" else (a == b).mean()
    rows.append({"variable": c, "n_compared": int(mask.sum()), "agreement": agree})
val = pd.DataFrame(rows)
val.to_csv(f"{ROOT}/data/covars/validation.tsv", sep="\t", index=False, float_format="%.5f")
print(val.to_string(index=False))

cols = list(ca.columns)
complete = out[cols].notna().all(axis=1)
print(f"\nrows: {len(out)}  complete: {complete.sum()}")
print("BP source:", src.bp[complete].value_counts().to_dict())
print("height/weight source:", src.anthro[complete].value_counts().to_dict())
out[complete].to_csv(f"{ROOT}/data/covars/covariates_imaging.csv", float_format="%.6g")
