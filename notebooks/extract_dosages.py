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
from paths import Paths

import numpy as np
import pandas as pd

from tqdm import tqdm
import pybgen

from helpers import EnsembleGWASResults

# %%
GWAS_RESULTS_DIR = "/mnt/data/workshop/workshop-user1/output/GWAS/All_partitions_spatiotemporal/"
results = EnsembleGWASResults(GWAS_RESULTS_DIR)

# %%
snps_df = results.get_lead_snps()

# %%
BGEN_PATH = "/mnt/data/workshop/workshop-user1/datasets/UKBB/genotypes/imputed/full/ukb22828_c{chromosome}_b0_v3.bgen"

dosages = []
snps = []

for chromosome in tqdm(range(1, 22+1)):
    _dosages = []
    filename = BGEN_PATH.format(chromosome=chromosome)
    bgen = pybgen.pybgen.PyBGEN(filename)
    variants = snps_df[snps_df.CHR == chromosome].SNP
    for variant in variants:
        _dosages.append(bgen.get_variant(variant)) 
    snps.extend([dosage[0][0].name for i, dosage in enumerate(_dosages)])
    dosages.extend([dosage[0][1] for i, dosage in enumerate(_dosages)])
    
dosages = np.array(dosages)

# %%
samples = "/mnt/data/workshop/workshop-user1/datasets/UKBB/genotypes/imputed/full/487000_samples.txt"
samples_df = pd.read_csv(samples, header=None)
samples_df = samples_df.rename({0: "ID"}, axis=1)
samples_df.ID = samples_df.ID.astype(int)

# %%
dosages_df = pd.DataFrame(dosages.T)
dosages_df.columns = snps
dosages_df.index = samples_df.ID
dosages_df.to_csv(f"{Repos.CARDIAC_MOTION_GWAS}/data/dosages.csv")

# %%

# %%

# %%
