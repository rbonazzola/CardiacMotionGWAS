# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import os
import sys
import numpy as np
import pandas as pd
from typing import Dict
from tqdm import tqdm

import matplotlib.pyplot as plt
from ipywidgets import interact
import ipywidgets as widgets

from paths import Paths
from CardiacMotionGWAS.helpers import EnsembleGWASResults
from CardiacMotion.utils.run_helpers import Run, compute_thickness_per_aha

sys.path.append(Paths.Repos.REPOS_ROOT)

# %%
volume_df = get_cardiac_indices()
volume_df = volume_df.sort_index()


# %%
@interact
def show_volume_curve(id=widgets.Select(options=volume_df.index.get_level_values("case_id").unique()[:50])):
    
    kk = volume_df[volume_df.index.get_level_values("case_id") == id].iloc[:,0]
    plt.plot(kk.to_numpy());


# %%
exp_id = "3"

# %%
loci_df = fetch_loci_mapping()
dynamic_loci = loci_df[~loci_df.only_dynamic.isnull()].index


# %%
@interact
def show_volume_curve(region=widgets.Select(options=dynamic_loci), which_extreme=widgets.Checkbox()):
    
    assocs_for_region = region_assocs_df[(region_assocs_df.region == region) & (region_assocs_df.expid == "X3")].sort_values("P")
    runid, zvar = assocs_for_region.run.iloc[0], assocs_for_region.pheno.iloc[0]
    
    MLFLOW_TRACKING_URI = f"{Paths.Repos.CARDIAC_MOTION}/mlruns/"
    z_df = pd.read_csv(f"{MLFLOW_TRACKING_URI}/{exp_id}/{runid}/artifacts/latent_vector.csv")
    z_df = z_df.set_index("ID")
    z_df = z_df[zvar]
    # print()
    z_df = z_df.drop(set(ids_feos).intersection(z_df.index))
    
    ids_top = z_df[z_df > z_df.quantile(0.99)].index.to_list()
    ids_bottom = z_df[z_df < z_df.quantile(0.01)].index.to_list()
    
    if which_extreme:
        ids = set(ids_bottom).intersection(volume_df.index.get_level_values("case_id"))
    else:
        ids = set(ids_top).intersection(volume_df.index.get_level_values("case_id"))
    
    for id in list(ids)[:50]:        
        kk = volume_df[volume_df.index.get_level_values("case_id") == id].iloc[:,0]
        if len(kk) != 50:
            continue
        plt.plot(kk.to_numpy()/kk.iloc[0]);


# %%
ids = [x[:7] for x in os.listdir(f"{Paths.Repos.CARDIAC_MOTION}/notebooks/thicknesses/")]
aha_thickness_lst = []

for id in tqdm(ids):
    try:
      aha_thickness = np.load(f"{Paths.Repos.CARDIAC_MOTION}/notebooks/thicknesses/{id}_thickness_per_aha.npy")
      aha_thickness = pd.DataFrame(aha_thickness).reset_index().rename({"index": "timeframe"}, axis=1).assign(subject_id=lambda x: id).set_index(["subject_id", "timeframe"])
      aha_thickness_lst.append(aha_thickness)
    except FileNotFoundError:
        pass
    
aha_thickness_df = pd.concat(aha_thickness_lst)
aha_thickness_df.to_csv("aha_thickness.csv", index=True)

# %%
aha_thickness_df.index.get_level_values("subject_id") == 


# %%
@interact
def show_thickness_curve(
    region=widgets.Select(options=dynamic_loci), which_extreme=widgets.Checkbox(),
    aha_segment=widgets.IntSlider(min=0, max=17)
):
    
    assocs_for_region = region_assocs_df[(region_assocs_df.region == region) & (region_assocs_df.expid == "X3")].sort_values("P")
    runid, zvar = assocs_for_region.run.iloc[0], assocs_for_region.pheno.iloc[0]
    
    MLFLOW_TRACKING_URI = f"{os.environ['HOME']}/01_repos/CardiacMotion/mlruns/"
    z_df = pd.read_csv(f"{MLFLOW_TRACKING_URI}/{exp_id}/{runid}/artifacts/latent_vector.csv")
    z_df = z_df.set_index("ID")
    z_df = z_df[zvar]
    # print()
    z_df = z_df.drop(set(ids_feos).intersection(z_df.index))
    
    ids_top = z_df[z_df > z_df.quantile(0.99)].index.to_list()
    ids_bottom = z_df[z_df < z_df.quantile(0.01)].index.to_list()
    
    if which_extreme:        
        ids = set(ids_bottom).intersection(aha_thickness_df.index.get_level_values("subject_id").unique().astype(int))
    else:
        ids = set(ids_top).intersection(aha_thickness_df.index.get_level_values("subject_id").unique().astype(int))
    
    # volume_df[volume_df.index.get_level_values("case_id") == id].iloc[:,0]
    for id in list(ids)[:10]: 
        # print(aha_thickness_df.index.get_level_values("subject_id") == str(id))
        kk = aha_thickness_df[aha_thickness_df.index.get_level_values("subject_id") == str(id)].iloc[:,aha_segment]
        # print(kk)
        if len(kk) != 50:
            continue
        plt.plot(kk.to_numpy()/kk.iloc[0]);
        plt.ylim([0.9, 3])


# %%
normalized_vols = volume_df.groupby("case_id").transform(lambda x: x/x.iloc[0])
t_above_1 = (normalized_vols["LVEDV (mL)"] > 1).groupby("case_id").aggregate(sum)
ids_feos = t_above_1[t_above_1 > 5].index
ids_feos


# %%
@interact
def show_volume_curve(id=widgets.Select(options=ids_feos)):
    
    kk = volume_df[volume_df.index.get_level_values("case_id") == id].iloc[:,0]
    plt.plot(kk.to_numpy());
