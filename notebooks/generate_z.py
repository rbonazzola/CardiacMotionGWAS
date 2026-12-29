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
import os, sys; os.chdir(f"{os.environ['HOME']}/01_repos")

import pickle as pkl
import yaml
from pprint import pprint
from argparse import Namespace
import logging

import numpy as np

# %%
from CardiacMotion.utils.run_helpers import Run, get_runs

# %% [markdown]
# ___

# %% [markdown]
# - Load run.
# - Generate synthetic shapes
# - subset for only myocardium

# %%
runs_df = get_runs(only_finished=False)

# %%
runs_df_filtered = runs_df.loc[ (runs_df["metrics.training_recon_loss_c"] < 2) ] #  & (runs_df["params.dataset_static_representative"] == "end_diastole") ]
# runs_df.loc[ (runs_df["metrics.training_recon_loss_s"] < 5) & (runs_df["params.dataset_static_representative"] == "end_diastole")]

# %%
# runs_df[["params.latent_dim_c", "params.latent_dim_s"]]

# %%
run = Run(runs_df.iloc[0], load_dataloader=False, batch_size=128)

# %%
for i in range(len(runs_df)):
    
    try:
        run = Run(runs_df.iloc[i], load_dataloader=False, batch_size=128)
        run.generate_z_df()
    except Exception as e:
        print(e)
        continue
