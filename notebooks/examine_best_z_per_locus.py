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

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import mlflow

import ipywidgets as widgets
from ipywidgets import interact

import seaborn as sns
from scipy.cluster import hierarchy

import datetime
import pytz

from easydict import EasyDict

# %%
import cardio_mesh

from cardiac_motion import MLFLOW_URI
from cardiac_motion.utils.run_helpers import get_runs, Run
from cardiac_motion.config.Constants import SYNTHETIC_DATASET_PARAMS_MLFLOW

import cardiac_motion_upe
from cardiac_motion_upe.run_helpers import EnsembleGWASResults

# %%
from scipy.spatial import ConvexHull

def compute_convex_hull_volume(meshes):
    
    if isinstance(meshes, list) or len(meshes.shape) == 3:
        return [ compute_convex_hull_volume(mesh) for mesh in meshes ]
    
    elif len(meshes.shape) == 2:
        return ConvexHull(meshes).volume / 1000


# %%
runs_df = get_runs().drop(SYNTHETIC_DATASET_PARAMS_MLFLOW, axis=1)

# %%
ensemble_results = EnsembleGWASResults(
    root_dir=f"{cardiac_motion_upe.GWAS_RESULTS_DIR}/Unsupervised_spatiotemporal", 
    # top_n_runs_per_chamber=None, from_cached=True
)

# %% jupyter={"outputs_hidden": true}
# ensemble_results.region_assocs_df.query("chamber == 'LA'").sort_values("P").head(40)

# %%
VARIABLE_TYPE = "dynamic"
idx_min_p_per_region = ensemble_results.region_assocs_df[(ensemble_results.region_assocs_df.P < 1e-9) & (ensemble_results.region_assocs_df.variable_type == VARIABLE_TYPE)].groupby(["region", "chamber"]).P.idxmin()

ensemble_results.region_assocs_df.loc[idx_min_p_per_region].to_csv(
    f"{cardiac_motion_upe.BASE_DIR}/results/best_assoc_per_region_only_dynamic.csv"
)

# %%
ensemble_results.region_assocs_df

# %%
ensemble_results.region_assocs_df = ensemble_results.region_assocs_df.set_index("run")

# %%
kk = ensemble_results.region_assocs_df.query("chamber == 'LV' and region == 'chr7_78'").sort_values("P").head(5).set_index("run")

# %%
for index in kk.index:
    # ensemble_results.region_assocs_df.loc[index]
    
    runid = index # ensemble_results.region_assocs_df.loc[index, "run"]
    zvar = ensemble_results.region_assocs_df.loc[index, "pheno"]
    
    runinfo = runs_df.loc[runs_df.index.get_level_values("run_id") == runid]
    run = Run(runinfo, load_model=False)
    run.plot_volume_curves(zvar=zvar)

# %% jupyter={"outputs_hidden": true}
ensemble_results.region_assocs_df.loc[idx_min_p_per_region].sort_values("P").head(50)

# %%
voxelized_shapes = run.load_voxelizations()

# %%
filtered_shapes = voxelized_shapes[(voxelized_shapes.index.get_level_values("z_var") == z) & (voxelized_shapes.index.get_level_values("value") == j)]

# %% [markdown]
# # Volume curves for LA

# %%
runid = ensemble_results.region_assocs_df.iloc[499836].run

# %%
runid

# %%
runinfo = runs_df.loc[runid]

# %%
run = Run(runinfo, load_model=True)

# %%
z_grid = run.generate_synthetic_shapes_z_grid()

# %%
assoc_info = ensemble_results.region_assocs_df.loc[
    (ensemble_results.region_assocs_df.chamber == "LA") & 
    (ensemble_results.region_assocs_df.P < 5e-8) & 
    pd.Series(map(lambda x: x in {"chr12_40", "chr16_40"}, ensemble_results.region_assocs_df.region))
].sort_values("P").iloc[0]

# %%
ensemble_results.region_assocs_df.loc[
    (ensemble_results.region_assocs_df.chamber == "LA") & 
    (ensemble_results.region_assocs_df.P < 5e-8) & 
    pd.Series(map(lambda x: x in {"chr12_40", "chr16_40"}, ensemble_results.region_assocs_df.region))
].sort_values("P").drop(["pheno", "CHR", "expid", "run"], axis=1)

# %%
runs_df = runs_df.set_index("run_id", drop=False)
runinfo = runs_df.loc[assoc_info.run]

# %%
shapes = list(run.generate_synthetic_shapes_z_grid().values())

# %%
compute_convex_hull_volume(shapes)

# %%
run.synthetic_shapes[("z015", 0)]

# %%
time_axis = np.array(range(50))/50
plt.figure(figsize=(8, 6))

volume_for_lambda = {
    _lambda: [ x/1000 for x in compute_convex_hull_volume(run.synthetic_shapes[(assoc_info.pheno, _lambda)]) ]
    for _lambda in range(-3, 4)
}

num_colors = len(volume_for_lambda)
colors = plt.cm.get_cmap('viridis', num_colors)

min_volume = min(min(volume_for_lambda.values()))
max_volume = max(max(volume_for_lambda.values()))

for i, _lambda in enumerate(range(-3, 4)):
    plt.plot(time_axis, volume_for_lambda[_lambda], color=colors(i))
    
plt.text(-0.2, (min_volume+max_volume)/2, 'LA volume (mL)', va='center', rotation='vertical', fontfamily="serif", fontsize="x-large")
plt.text(0.43, min_volume - (max_volume-min_volume)*0.15, 'time', va='center', rotation='horizontal', fontfamily="serif", fontsize="x-large")
plt.show()

# %%
regions = ["chr12_40", "chr1_124", "chr15_35", "chr7_78", "chr16_40", "chr6_7", "chr6_82", "chr12_2", "chr12_17", "chr12_23", "chr3_28", "chr8_82", "chr22_7", "chr20_22"]

@interact
def show_volume_curves_for_locus(region=widgets.Dropdown(options=regions)):
    
    assocs_for_region = ensemble_results.get_results_for_region(region, only_dynamic=True, exp_ids=["4","5"])
    runinfo = assocs_for_region.iloc[0]
    run = Run(runinfo, load_model=True, load_dataloader=False)
    
    global volumes
    volumes = run.plot_volume_curves(zvar=runinfo.pheno)
    thicknesses = run.compute_aha_thickness(zvar=runinfo.pheno, segments=1)
    
    display(
        results.region_assocs_df[
            (results.region_assocs_df.run == runinfo.run_id) & 
            (results.region_assocs_df.pheno == runinfo.pheno) & 
            (results.region_assocs_df.P < 5e-8) & (results.region_assocs_df.variable_type == "dynamic")
        ].sort_values("P")
    )


# %% [markdown]
# ___

# %%
x = next(iter(run.dataloader))['s_t'].to("cuda:0")
z, savg_hat, st_hat = run.model(x[:, range(0, 50, 5), :, :])

# %%
subject = 4
thickness     = np.array(compute_thickness_per_aha(x.cpu().detach().numpy()[subject]))
thickness_hat = np.array(compute_thickness_per_aha(st_hat[subject].cpu().detach().numpy()))


# %%
@interact
def show_curves(aha_segment=widgets.IntSlider(min=0,max=16)):
    plt.plot(thickness[:, aha_segment], color="blue");
    plt.plot(thickness_hat[:, aha_segment], color="red");


# %%
time_axis = list(np.array(range(50))/50)

# %%
# results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/cardiac_indices_ed_and_es")

# %%
# relevant_regions = set(ensemble_results.get_lead_snps().region)
# results_cardiac_indices = results.region_assocs_df[results.region_assocs_df.region.apply(lambda x: x in relevant_regions)]
# results_cardiac_indices = results_cardiac_indices[ results_cardiac_indices.pheno != "MEAN"]
# len(results_cardiac_indices.region.unique())

# %%
(-np.log10(results_cardiac_indices.pivot(index="region", values="P", columns="run"))).to_csv(
    "/home/user/01_repos/CardiacMotionGWAS/results/log10p_cardiac_indices_ed_and_es.csv"
)
