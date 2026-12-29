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
import pandas as pd
import ipywidgets as widgets
from ipywidgets import interact
import matplotlib.pyplot as plt

from skfda import FDataGrid, FData
from skfda.preprocessing.dim_reduction import FPCA

from skfda.representation.basis import (
    BSplineBasis,
    FourierBasis,
    MonomialBasis,
)

# %% [markdown]
# Read values an impute sequence with up to 2 missing values

# %%
cardiac_indices_df = pd.read_csv("data/cardiac_indices_mine_61390.csv")
lvv_wide_df = cardiac_indices_df.pivot(index="ID", columns="timeframe", values="LVV")
rvv_wide_df = cardiac_indices_df.pivot(index="ID", columns="timeframe", values="RVV")
lvm_wide_df = cardiac_indices_df.pivot(index="ID", columns="timeframe", values="LVM")

na_count_df = lvv_wide_df.isna().apply(lambda x: x.sum(), axis=1)
ids_to_impute = na_count_df[(na_count_df > 0) & (na_count_df < 3)].index
ids_with_missing = na_count_df[(na_count_df > 0)].index

def cyclic_interp(row):
    cyclic_row = row.tolist() + [row[1]]  # Create a cyclic row
    cyclic_row = pd.Series(cyclic_row, index=range(1,51+1))
    cyclic_row.interpolate(method='linear', inplace=True)
    # print(cyclic_row)
    return cyclic_row[:-1]  # Return without the last value (cyclic repetition)

# Apply cyclic interpolation to the DataFrame
lvv_df_imputed = pd.DataFrame(lvv_wide_df.loc[ids_to_impute].apply(cyclic_interp, axis=1), columns=lvv_wide_df.columns)
rvv_df_imputed = pd.DataFrame(rvv_wide_df.loc[ids_to_impute].apply(cyclic_interp, axis=1), columns=rvv_wide_df.columns)
lvm_df_imputed = pd.DataFrame(lvm_wide_df.loc[ids_to_impute].apply(cyclic_interp, axis=1), columns=lvm_wide_df.columns)

lvv_wide_df = pd.concat([lvv_wide_df.drop(ids_with_missing), lvv_df_imputed])
lvm_wide_df = pd.concat([lvm_wide_df.drop(ids_with_missing), lvm_df_imputed])
rvv_wide_df = pd.concat([rvv_wide_df.drop(ids_with_missing), rvv_df_imputed])

# %%
(lvm_wide_df.std(1) / lvm_wide_df.mean(1)).hist(bins=100);

# %%
lvv_wide_df / rvv_wide_df


# %%
@interact
def plot_curves(i=widgets.IntSlider(max=1000)):
    
    plt.plot(lvv_wide_df.iloc[i,:])
    plt.plot(rvv_wide_df.iloc[i,:])
    plt.plot(lvm_wide_df.iloc[i,:])


# %%
@interact
def plot_curves(i=widgets.IntSlider(max=1000)):
    # plt.plot(lvv_wide_df.iloc[i,:])
    # plt.plot(rvv_wide_df.iloc[i,:])
    plt.plot(lvv_wide_df.iloc[i,:] / rvv_wide_df.iloc[i,:])


# %% [markdown]
# # Compute functional PCs

# %% [markdown]
# ___

# %% [markdown]
# Using 50 time points

# %%
lvv_wide_df / rvv_wide_df

# %%
fpca1 = FPCA(n_components=10, components_basis=FourierBasis)
fpca2 = FPCA(n_components=5, components_basis=FourierBasis)
fpca3 = FPCA(n_components=10, components_basis=FourierBasis)
fpca4 = FPCA(n_components=20, components_basis=FourierBasis)

lvv_pcs = fpca1.fit_transform(FDataGrid(lvv_wide_df))
lvm_pcs = fpca2.fit_transform(FDataGrid(lvm_wide_df))
rvv_pcs = fpca3.fit_transform(FDataGrid(rvv_wide_df))
lvv2rvv_pcs = fpca4.fit_transform(FDataGrid(lvv_wide_df/rvv_wide_df))

lvv_pcs_df = pd.DataFrame(lvv_pcs, columns=["LVV_FPC" + str(t).zfill(3) for t in range(1, 10+1)], index=lvv_wide_df.index)
lvm_pcs_df = pd.DataFrame(lvm_pcs, columns=["LVM_FPC" + str(t).zfill(3) for t in range(1, 5+1)], index=lvm_wide_df.index)
rvv_pcs_df = pd.DataFrame(rvv_pcs, columns=["RVV_FPC" + str(t).zfill(3) for t in range(1, 10+1)], index=rvv_wide_df.index)
lvv2rvv_pcs_df = pd.DataFrame(lvv2rvv_pcs, columns=["LVV2RVV_FPC" + str(t).zfill(3) for t in range(1, 20+1)], index=lvv_wide_df.index)

# %%
fpcs_df = pd.concat([lvv_pcs_df, lvm_pcs_df, rvv_pcs_df], axis=1)

# %%
fpcs_df.to_csv("data/functional_PCs_lvv_lvm_rvm.csv")

# %%
lvv2rvv_pcs_df.to_csv("data/functional_PCs_lvv2rvv.csv")

# %% [markdown]
# ___

# %% [markdown]
# Using 10 time points

# %%
timepoints = range(1, 50, 5)

# %%
fpca1_10tf = FPCA(n_components=10, components_basis=FourierBasis)
fpca2_10tf = FPCA(n_components=5, components_basis=FourierBasis)
fpca3_10tf = FPCA(n_components=10, components_basis=FourierBasis)

lvv_pcs = fpca1_10tf.fit_transform(FDataGrid(lvv_wide_df[timepoints]))
lvm_pcs = fpca2_10tf.fit_transform(FDataGrid(lvm_wide_df[timepoints]))
rvv_pcs = fpca3_10tf.fit_transform(FDataGrid(rvv_wide_df[timepoints]))

lvv_pcs_10tf_df = pd.DataFrame(lvv_pcs, columns=["LVV_FPC" + str(t).zfill(3) for t in range(1, 10+1)], index=lvv_wide_df.index)
lvm_pcs_10tf_df = pd.DataFrame(lvm_pcs, columns=["LVM_FPC" + str(t).zfill(3) for t in range(1, 5+1)], index=lvm_wide_df.index)
rvv_pcs_10tf_df = pd.DataFrame(rvv_pcs, columns=["RVV_FPC" + str(t).zfill(3) for t in range(1, 10+1)], index=rvv_wide_df.index)

# %%
fpcs_10tf_df = pd.concat([lvv_pcs_10tf_df, lvm_pcs_10tf_df, rvv_pcs_10tf_df], axis=1)

# %%
fpcs_10tf_df.to_csv("data/functional_PCs_lvv_lvm_rvm_10tf.csv")

# %% [markdown]
# ___

# %% [markdown]
# #### Interpretation of functional PCs

# %%
import numpy as np
import ipywidgets as widgets
from ipywidgets import interact

# %%
quantiles = [0.05, 0.15, 0.35, 0.5, 0.65, 0.85, 0.95]
z_quantiles = np.quantile(lvv2rvv_pcs, quantiles, axis=0)

@interact
def plot_curve(
    z_var=widgets.IntSlider(min=0,max=19)):
    # z_var=widgets.Dropdown(options={f"z_{i+1}": i for i in range(10) })):
    #z_value=widgets.IntSlider(min=-3, max=3)
    
    for z_value in range(z_quantiles.shape[0]):
        
        z_value = z_quantiles[z_value, z_var]
        
        z = z_value * np.identity(20)[:,z_var]
        
        # z = np.array([0] * fpca1.n_components)
        curve = fpca4.inverse_transform(z)
        curve = [x[0] for x in curve.data_matrix[0]]
        
        plt.plot(curve)

# %%
