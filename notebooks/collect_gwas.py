# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: cardiac_motion
#     language: python
#     name: python3
# ---

# %%
import os, sys
from easydict import EasyDict
import matplotlib.pyplot as plt
import numpy as np
import mlflow
import ipywidgets as widgets
from ipywidgets import interact

import numpy as np
import seaborn as sns

import scipy

import pandas as pd
import mlflow

from scipy.cluster import hierarchy

from cardiac_motion_upe.run_helpers import EnsembleGWASResults

# scipy.spatial.distance.pdist() # to list possible distance metri

# %%
from cardiac_motion.utils.run_helpers import Run, compute_thickness_per_aha

# %% [markdown]
# ___

# %% [markdown]
# # Periodic CoMA

# %%
ensemble_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/All_partitions_spatiotemporal")
relevant_regions = set(ensemble_results.get_lead_snps().region)

# %%
ensemble_results.loci_summary(only_static=True, per_chamber=True).\
reset_index().groupby(["region", "chamber"]).min("min_P").\
reset_index().pivot(index="region", columns="chamber", values="min_P").\
sort_values("AO", ascending=True).head(30)

# %% [markdown]
# ___

# %% [markdown]
# # Cardiac volume-derived indices

# %%
volind_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/cardiac_indices_ed_and_es")
volind_results = volind_results.region_assocs_df[volind_results.region_assocs_df.region.apply(lambda x: x in relevant_regions)]
volind_log10p_df = (-np.log10(volind_results.pivot(index="region", values="P", columns="pheno")))

VOLIND_FILE = "/home/user/01_repos/CardiacMotionGWAS/results/log10p_cardiac_indices_ed_and_es.csv"
volind_log10p_df.to_csv(VOLIND_FILE)

# %% [markdown]
# ___

# %% [markdown]
# # Absolute and relative wall thickening

# %%
lvwt_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/LVWT")
lvwt_results_df = abs_thickening_results.region_assocs_df[lvwt_results_df.region_assocs_df.region.apply(lambda x: x in relevant_regions)]
lvwt_log10p_df = (-np.log10(lvwt_results_df.pivot(index="region", values="P", columns="pheno")))

# REL_THICKENING_FILE = "/home/user/01_repos/CardiacMotionGWAS/results/log10p_rel_thickening.csv"
# ABS_THICKENING_FILE = "/home/user/01_repos/CardiacMotionGWAS/results/log10p_abs_thickening.csv"

# best_logp_thickening_df = pd.merge(
#     pd.DataFrame(abs_wt_log10p_df.max(axis=1)), 
#     pd.DataFrame(rel_wt_log10p_df.max(axis=1)), 
#     left_index=True, right_index=True
# ).rename({"0_x": "abs_wall_thickening", "0_y": "rel_wall_thickening"}, axis=1)
# 
# best_logp_thickening_df.to_csv(f"{Paths.Repos.CARDIAC_MOTION_GWAS}/results/log10p_wall_thickening")

# %%
abs_thickening_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/absolute_wall_thickening")
abs_thickening_results = abs_thickening_results.region_assocs_df[abs_thickening_results.region_assocs_df.region.apply(lambda x: x in relevant_regions)]
abs_wt_log10p_df = (-np.log10(abs_thickening_results.pivot(index="region", values="P", columns="pheno")))

rel_thickening_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/relative_wall_thickening")
rel_thickening_results = rel_thickening_results.region_assocs_df[rel_thickening_results.region_assocs_df.region.apply(lambda x: x in relevant_regions)]
rel_wt_log10p_df = (-np.log10(rel_thickening_results.pivot(index="region", values="P", columns="pheno")))

REL_THICKENING_FILE = "/home/user/01_repos/CardiacMotionGWAS/results/log10p_rel_thickening.csv"
ABS_THICKENING_FILE = "/home/user/01_repos/CardiacMotionGWAS/results/log10p_abs_thickening.csv"

best_logp_thickening_df = pd.merge(
    pd.DataFrame(abs_wt_log10p_df.max(axis=1)), 
    pd.DataFrame(rel_wt_log10p_df.max(axis=1)), 
    left_index=True, right_index=True
).rename({"0_x": "abs_wall_thickening", "0_y": "rel_wall_thickening"}, axis=1)

best_logp_thickening_df.to_csv(f"{Paths.Repos.CARDIAC_MOTION_GWAS}/results/log10p_wall_thickening")

# %% [markdown]
# ___

# %% [markdown]
# # FWHM and end-systole timeframe

# %%
LVV_times_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/LVV_times")

# %%
LVV_times_results = LVV_times_results.region_assocs_df[LVV_times_results.region_assocs_df.region.apply(lambda x: x in relevant_regions)]
lvv_times_log10p_df = (-np.log10(LVV_times_results.pivot(index="region", values="P", columns="pheno")))

# %%
lvv_times_log10p_df = lvv_times_log10p_df.rename({"FWHM": "LV_FWHM", "midpoint": "LVV_minimum_tf"}, axis=1)

# %% [markdown]
# ___

# %% [markdown]
# # Concatenate GWAS results for all phenotypes

# %%
pd.concat([volind_log10p_df, best_p_thickening_df, lvv_times_log10p_df], axis=1).to_csv(
    f"{Paths.Repos.CARDIAC_MOTION_GWAS}/results/all_handcrafted_log10p.csv"
)

# %% [markdown]
# ___

# %% [markdown]
# # Collect fPCA GWAS results

# %%
fPCA_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/functional_PCs")

# %%
fPCA_results = fPCA_results.region_assocs_df[fPCA_results.region_assocs_df.region.apply(lambda x: x in relevant_regions)]

# %%
fPCA_log10p_df = (-np.log10(fPCA_results.pivot(index="region", values="P", columns="pheno")))

# %%
fPCA_log10p_df.to_csv(f"{Paths.Repos.CARDIAC_MOTION_GWAS}/results/fpca_log10p.csv")
