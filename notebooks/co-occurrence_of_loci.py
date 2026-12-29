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

# import mlflow
import ipywidgets as widgets
from ipywidgets import interact

import numpy as np
import seaborn as sns

import scipy
# scipy.spatial.distance.pdist() # to list possible distance metrics
from scipy.cluster import hierarchy

from backports import tarfile

# %%
from cardiac_motion_upe import EnsembleGWASResults, fetch_loci_mapping

from cardiac_motion_upe import (
    EnsembleGWASResults, 
    BASE_DIR,
    GWAS_RESULTS_DIR
)

import cardiac_motion
from cardiac_motion.utils.mlflow_read_helpers import Run

# %%
loci_mapping = fetch_loci_mapping()

# %%
gwas_dir = f"{GWAS_RESULTS_DIR}/Unsupervised_spatiotemporal"
results = EnsembleGWASResults(gwas_dir)
results.filter_results("static_representative == 'temporal_mean' and is_variational == False")
results.keep_top_n_per_chamber(5, inplace=True)

# %%
results.region_assocs_df

# %%
#cooccurrence = signif_df.dot(signif_df.transpose())

VARIABLE_TYPE = "dynamic"
CHAMBER = "BV"

kk = results.region_assocs_df.query("variable_type == @VARIABLE_TYPE")# and chamber == @CHAMBER")
log10p_matrix = -np.log10(kk.pivot(index=["run", "pheno"], columns="region", values="P"))
signif_df = (log10p_matrix > 7.3).astype(int)
signif_df = signif_df.drop(loci_mapping.index[~loci_mapping["duplicated"].isnull()], axis=1)

cooccurrence = signif_df.transpose().dot(signif_df)

cooccurrence = cooccurrence.loc[
    np.diagonal(cooccurrence) > 3,
    np.diagonal(cooccurrence) > 3
    #cooccurrence.columns[cooccurrence.sum() > 100],
    #cooccurrence.columns[cooccurrence.sum() > 100]
]

counts = np.kron(    
    np.ones((len(np.diagonal(cooccurrence)))).reshape(-1,1),
    np.diagonal(cooccurrence).reshape(1,-1)
)

cooccurrence_freq = cooccurrence / counts

# %%
# dendrogram = hierarchy.linkage(cooccurrence, method='average', metric="sqeuclidean", optimal_ordering=True)
dendrogram = hierarchy.linkage(cooccurrence, method='average', optimal_ordering=True)

reordered_matrix = cooccurrence_freq.iloc[
    hierarchy.leaves_list(dendrogram), 
    hierarchy.leaves_list(dendrogram)
]

counts_per_locus = counts[0, :].astype(int)[hierarchy.leaves_list(dendrogram)]

subsetted_matrix = reordered_matrix

fig, axes = plt.subplots(figsize=(20, 15))

plt.xticks(fontsize=16)  # Adjust fontsize as desired
plt.yticks(fontsize=16)  # Adjust fontsize as desired

# sns.heatmap(
#     subsetted_matrix,
#     cmap='Greys', xticklabels="", yticklabels="",
#     # xticklabels=loci_mapping.loc[subsetted_matrix.columns, "candidate_gene"], 
#     # yticklabels=loci_mapping.loc[subsetted_matrix.columns, "candidate_gene"],    
#     ax = axes,    
# );

gene_names = loci_mapping.loc[subsetted_matrix.columns, "candidate_gene"]
gene_names_with_counts = [ f"{gene} ({counts_per_locus[i]})" for i, gene in enumerate(gene_names)]

heatmap = sns.heatmap(
    subsetted_matrix,
    cmap='Greys',
    xticklabels=gene_names, 
    yticklabels=gene_names_with_counts,    
    ax = axes,    
);

fig = plt.gcf()
# ax = fig.axes[-1]
# plt.colorbar(label='Fraction of co-occurrence')

plt.xlabel('locus $i$', fontsize=20)
plt.ylabel('locus $j$', fontsize=20)

plt.title('Co-occurrence rate: #(locus $i$ AND locus $j$) / #(locus $j$)\n', fontsize=25)

cbar = heatmap.collections[0].colorbar
cbar.ax.tick_params(labelsize=18)
# cbar.set_label('Fraction of co-occurrence (# locus $i$ / # locus $j$)', fontsize=20)

plt.savefig(
    os.path.join(BASE_DIR, "figures", "GWAS_cooccurrence_heatmap.png"),
    bbox_inches="tight",
    dpi=300
)

# %%
reordered_matrix#.iloc[:5,:5]

# %%
REGION = "chr12_69"
reordered_matrix.loc[[REGION], :].transpose().sort_values(ascending=False, by=REGION)
