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
import os

import ipywidgets as widgets
from ipywidgets import interact

import numpy as np
import pandas as pd
from IPython import embed

import matplotlib.pyplot as plt
import seaborn as sns

# import cardiac_motion
# import cardiac_motion_upe

from cardiac_motion.utils.mlflow_read_helpers import *

from cardiac_motion_upe import (
    EnsembleGWASResults, 
    BASE_DIR,
    GWAS_RESULTS_DIR
)

# %% [markdown]
# ___

# %% [markdown]
# Collect the region-wise summaries

# %%
gwas_dir = f"{GWAS_RESULTS_DIR}/Unsupervised_spatiotemporal"
results = EnsembleGWASResults(gwas_dir)
# chambers = ['LV', 'RV', 'BV']
results.filter_results("static_representative == 'temporal_mean' and is_variational == False")
results.keep_top_n_per_chamber(5, inplace=True)

# %% [markdown]
# ___

# %%
# display( results.region_assocs_df['params.dataset_static_representative'].value_counts().to_frame() )
# display( results.region_assocs_df.chamber.value_counts().to_frame() )
# display( results.loci_count(attributes=['chamber']) )

# %%
results.region_assocs_df.loc[~results.region_assocs_df.sort_values("SNP").duplicated("SNP")]


# %%
@interact
def show_results_chamber(chamber=widgets.Select(options=EnsembleGWASResults.possible_chambers), variable_type=widgets.Select(options=['static', 'dynamic'])):
    
    df = ( results.
        summarize_loci_hits(extra_columns=["chamber"], collapse_attributes=["run"]).
        query("chamber == @chamber and variable_type == @variable_type").
        sort_values("min_P").
        query("(count >= 2) or (min_P < 5e-8/80)") )

    print(df.shape)
    display(df)


# %%
for chamber in EnsembleGWASResults.possible_chambers:
    for variable_type in ['static', 'dynamic']:
        counts_df = ( results.
            summarize_loci_hits(extra_columns=["chamber"], collapse_attributes=["run"]).
            query("chamber == @chamber and variable_type == @variable_type").
            sort_values("min_P").
            query("(count >= 3) or (min_P < 5e-8/80)") )
        # print(counts_df.shape)
        try:
            table_tex_code = results.create_count_table_tex(counts_df, tex_file=f"{chamber}_{variable_type}.tex")
        except:
            pass

 # %%
 results.summarize_loci_hits(extra_columns=["chamber"], collapse_attributes=["run"])

# %%
import gwas_pipeline

genes_df = gwas_pipeline.gene_prioritization.fetch_gene_positions(only_protein_coding=True)

# %%
snps_df = EnsembleGWASResults.add_snp_data(
    results.summarize_loci_hits(extra_columns=["chamber"], collapse_attributes=["run"]).query("variable_type == 'static'"), # "chamber == 'LV'
    results.snp_data
)
snps_df = snps_df.assign(CHR=snps_df.region.apply(lambda x: x.split("_")[0].split("chr")[1]))

df = gwas_pipeline.gene_prioritization.find_genes_near_snps(genes_df, snps_df, window_size=5e4)
df = df.drop_duplicates(subset=["ensembl_gene_id"])

# %%
df.ensembl_gene_id.to_list()
genes = [ str(x) for x in df.ensembl_gene_id.to_list()]
# genes = [ str(x) for x in df.hgnc_symbol.to_list()]
enrichment_df = gwas_pipeline.gene_prioritization.run_enrichment(genes)


# %%
def annotate_with_intersection_genes(df, input_genes, gp_result):
    """
    Add a column to the enrichment dataframe with the genes from the query
    that appear in each enriched term.

    Parameters:
    - df: DataFrame returned by g:Profiler (already filtered/sorted if needed)
    - input_genes: list of query genes (ENSEMBL IDs)
    - gp_result: full g:Profiler result DataFrame (as returned by gp.profile)

    Returns:
    - df with an added 'intersection_genes' column
    """
    input_genes_set = set(input_genes)
    
    # Make sure term_id is in the DataFrame
    if 'term_id' not in df.columns:
        raise ValueError("DataFrame must include 'term_id' column.")

    # Create a mapping: term_id → all associated genes
    term_gene_map = {
        row['term_id']: set(row['intersections'].split(","))
        for _, row in gp_result.iterrows()
        if row['term_id'] in df['term_id'].values
    }

    # Add column with intersection genes from the input list
    df['intersection_genes'] = df['term_id'].apply(
        lambda tid: ", ".join(sorted(term_gene_map.get(tid, set()) & input_genes_set))
    )

    return df



# %%
# gwas_pipeline.gene_prioritization.filter_snps_inside_genes(df).drop_duplicates(subset=["ensembl_gene_id", "SNP"])

# %%
enrichment_df

# %%
enrichment_df = enrichment_df.rename({"name": "term_name", "native": "term_id"}, axis=1)

# %%
import requests

def get_genes_for_term(term_id, organism='hsapiens'):
    """
    Queries the g:Profiler API to retrieve all genes annotated with a given term.

    Parameters:
    - term_id: string, e.g. 'GO:0006915' or 'REAC:R-HSA-73884'
    - organism: Ensembl organism name, default is 'hsapiens'

    Returns:
    - A list of gene IDs (ENSEMBL format) annotated to that term
    """
    url = "https://biit.cs.ut.ee/gprofiler/api/convert/annotation"
    payload = {
        "organism": organism,
        "term": term_id
    }
    
    response = requests.post(url, json=payload)
    response.raise_for_status()
    
    data = response.json()
    
    # Extract ENSEMBL gene IDs from response
    gene_ids = [item["ensgs"] for item in data["data"] if "ensgs" in item]
    
    # Flatten the list (each item["ensgs"] is a list)
    gene_ids_flat = [gene for sublist in gene_ids for gene in sublist]

    return list(set(gene_ids_flat))  # remove duplicates



# %%
# get_genes_for_term(enrichment_df.native[0])

# %%
annotate_with_intersection_genes(enrichment_df, genes, enrichment_df)

# %%
enrichment_df

# %%
import math 

def save_latex_table(df, output_file="enrichment_table.tex"):
    """
    Generates and saves a LaTeX table from a g:Profiler enrichment result DataFrame.

    Parameters:
    - df: DataFrame with enrichment results
    - output_file: name of the .tex file to save
    """
    
    def build_pvalue_str(x):
        if x == 0:
            return "$0$"
        exponent = int(math.floor(math.log10(x)))
        mantissa = x / (10 ** exponent)
        return f"${mantissa:.1f} \\times 10^{{{exponent}}}$"

    # Select and rename relevant columns
    table_df = df[[
        'source', 'term_name', 'p_value', 'intersection_size', 'term_size'
    ]].rename(columns={
        'source': 'Source',
        'name': 'Term',
        'p_value': 'p-value',
        'intersection_size': 'Intersection size',
        'term_size': 'Term size'
    })

    # Format p-values
    table_df['p-value'] = table_df['p-value'].apply(build_pvalue_str)

    # Generate LaTeX code
    latex_code = table_df.to_latex(
        index=False,
        escape=False,
        caption="Top enriched terms from g:Profiler analysis.",
        label="tab:enrichment",
        column_format="llrrr",
        longtable=False
    )

    # Save to file
    with open(output_file, "w") as f:
        f.write(latex_code)

    print(f"LaTeX table saved to: {output_file}")


# %%
df.ensembl_gene_id

#gwas_pipeline.gene_prioritization.save_latex_table(enrichment_df)# , "gprofiler_enrichment_table.tex")
save_latex_table(enrichment_df)# , "gprofiler_enrichment_table.tex")

# %%
counts_per_chamber = results.get_counts_per_chamber(p_threshold=5e-8)

FACTOR = 2
MOSTLY_DYNAMIC    =  ( counts_per_chamber["dynamic"].sum(axis=1) > counts_per_chamber["static"].sum(axis=1)*FACTOR  )
MOSTLY_STATIC     =  ( counts_per_chamber["static"].sum(axis=1)  > counts_per_chamber["dynamic"].sum(axis=1)*FACTOR )
BOTH_DYN_AND_STAT = ~( counts_per_chamber["static"].sum(axis=1)  > counts_per_chamber["dynamic"].sum(axis=1)*FACTOR) & ~(counts_per_chamber["dynamic"].sum(axis=1) > counts_per_chamber["static"].sum(axis=1)*FACTOR )

counts_per_chamber.loc[MOSTLY_DYNAMIC]   .to_csv(f"{BASE_DIR}/results/counts_mostly_dynamic.csv")
counts_per_chamber.loc[MOSTLY_STATIC]    .to_csv(f"{BASE_DIR}/results/counts_mostly_static.csv")
counts_per_chamber.loc[BOTH_DYN_AND_STAT].to_csv(f"{BASE_DIR}/results/counts_both_static_and_dynamic.csv")

# %%
counts_per_chamber.loc[BOTH_DYN_AND_STAT]

# %%
counts_per_chamber.loc[MOSTLY_STATIC]

# %%
counts_per_chamber.loc[MOSTLY_DYNAMIC]

# %% [markdown]
# ___

# %%

# %%
EnsembleGWASResults.create_count_table_tex(
    counts_df = results.reset_index().query("chamber == 'BV' and variable_type == 'static'")
)

# %%
results.create_gwas_summary_table(
    results.region_assocs_df,
    f"{BASE_DIR}/results/gwas_summary_table.csv",
    p_threshold=5e-8
)

# %% jupyter={"source_hidden": true}
log10p_dynamic_df = -np.log10(results.loci_summary(only_dynamic=True).reset_index().groupby("region").min("min_P").sort_values("min_P")[["min_P"]])
log10p_static_df  = -np.log10(results.loci_summary(only_static=True) .reset_index().groupby("region").min("min_P").sort_values("min_P")[["min_P"]])

log10p_dynamic_df
log10p_static_df
# log10p_static_df.to_csv("results/log10p_static.csv")
# log10p_dynamic_df.to_csv("results/log10p_dynamic.csv")

# %%
gwas_dir = f"{GWAS_RESULTS_DIR}/All_partitions_spatiotemporal_afterNov2023/"

results = EnsembleGWASResults(gwas_dir)
( results.region_assocs_df.
      query("P < 5e-10").
      groupby(by=["run", "variable_type", "region"]).
      aggregate({"CHR":"count", "P": "min"}).
      rename({"CHR":"count", "P":"min_P"}, axis=1).
      sort_values("count", ascending=False).
      sort_values("min_P", ascending=True) )

# %%
# region_count_df.sort_values("min_P").reset_index().to_csv("../00_CardiacMotionRL/analysis/loci_pvals_static_vs_dynamic.csv")

# %%
region_count_df = region_count_df.reset_index()
region_count_df = pd.merge(loci_mapping[["candidate_gene"]], region_count_df, left_index=True, right_on='region', how='right')
region_count_df.query("variable_type" == "dynamic").sort_values("min_P").head(30)

# %%
import gwas_pipeline

# %%
dir(gwas_pipeline)

# %%
COUNT_THR = 5
PVALUE_GW_THR = 5e-8
PVALUE_SW_THR = 5e-10

region_count_df[
    ((region_count_df["count"] >= COUNT_THR) & (region_count_df.min_P < PVALUE_GW_THR)) | (region_count_df.min_P < PVALUE_SW_THR)
].sort_values("min_P")

# %% [markdown]
# ___

# %% [markdown]
# # Newer runs ($n_z^c=16$ and $n_z^s=16$)

# %%
GWAS_RESULTS_DIR_NEWER = "/mnt/data/workshop/workshop-user1/output/GWAS/All_partitions_spatiotemporal_afterNov2023/"
results_newer = EnsembleGWASResults(GWAS_RESULTS_DIR_NEWER)
results_newer.counts_per_chamber()

# %%
COL_ORDER = [(variable_type, chamber) for variable_type in ["dynamic", "static"] for chamber in ["BV", "LV", "RV", "LA", "RA"]]

counts_per_chamber = results.loci_count(per_chamber=True).\
  reset_index().\
  pivot(index="region", values="count", columns=["variable_type", "chamber"]).\
  fillna(0).astype(int)[COL_ORDER]

# %% [markdown]
# ___

# %%
GWAS_RESULTS_DIR = "/mnt/data/workshop/workshop-user1/output/GWAS/relative_wall_thicknening/"
results = EnsembleGWASResults(GWAS_RESULTS_DIR)

# %%
results.region_assocs_df[(results.region_assocs_df.P < 5e-8)]

# %% [markdown]
# ___

# %% [markdown]
# Export all SNPs

# %%
import itertools

snps_list = []

significant_regions_df = region_count_df[
    ((region_count_df.min_P < 5e-8) & (region_count_df["count"] > 5)) | 
    (region_count_df.min_P < 1.5e-10)
]

for locus in significant_regions_df.index.to_list():
    snps_list.append(region_assocs_df.iloc[
        (region_assocs_df.index.get_level_values('region') == locus) 
        & (region_assocs_df.P < 5e-8).values,
    ])    
    # print(snps_list[-1])

with open("/home/rodrigo/SNPs.txt", "wt") as snps_file:
    snps_file.write(
      "\n".join(
        list(set([x for x in itertools.chain(*[x.SNP.values for x in snps_list])]))
      )
    )

# %%
pd.concat(snps_list)[~pd.concat(snps_list).sort_values("SNP").duplicated("SNP")].\
    reset_index().\
    loc[:,["CHR", "BP", "region", "SNP"]].\
    to_csv("/home/rodrigo/01_repos/CardiacGWAS/significant_SNPs.csv")

# %% [markdown]
# This will filter the rows for the best associations per region:

# %%
region_assocs_df.query("P < 1e-7"].to_csv("snp_associations_lt_1e-7.csv")

# %%
kk = region_assocs_df.reset_index().set_index("SNP").loc[loci_mapping_df.lead_SNP.to_list()]
kk[~kk.duplicated("AF")]["AF"].to_csv("/home/rodrigo/Downloads/MAFs.txt")

# %%
idx_min = region_assocs_df.groupby("region").P.idxmin()
idx_min = idx_min[significant_regions]

LEAD_SNPS_FILE = "/home/rodrigo/01_repos/CardiacMotionGWAS/results/snps_for_biomart__one_per_region.txt"
region_assocs_df.iloc[idx_min, [3,4,5,6]].reset_index(drop=True).sort_values(["CHR", "BP"]).to_csv(
    LEAD_SNPS_FILE, index=False
)

# %% [markdown]
# ___

# %%
regions_w = widgets.Select(options=sorted(results.get_significant_regions()))

@interact
def show_results_for_region(region=regions_w):
    display(results.get_results_for_region(region))


# %%
by_region_and_snp_df = {}

for region in tqdm(region_assocs_df.index.get_level_values("region").unique()):
    
    df = region_assocs_df.iloc[
        (region_assocs_df.index.get_level_values('region') == region) 
        & (region_assocs_df.P < 5e-7).values,
    ].sort_values("P")
    
    if df.shape[0] < 5:
        continue
    
    # print(region)
    by_region_and_snp_df[region] = df


# %%
@interact
def get_lead_snp_count(locus=regions_w):    
    
    return region_assocs_df.iloc[
        (region_assocs_df.index.get_level_values('region') == locus) 
        & (region_assocs_df.P < 5e-8).values,
    ].sort_values("P").head(20)


# %%
### Replication results generated using this script: CardiacGWAS/replication.R

# %%
with open("/home/rodrigo/01_repos/CardiacGWAS/manuscript/tables/replication_table.tex", "wt") as repl_f:
    dd = pd.read_csv("/home/rodrigo/01_repos/CardiacGWAS/results/replication_results.csv")
    dd['replication p-value'] = [f"${str(round(float(x[0]), 1))} \times 10^{{{int(x[1])}}}$" for x in dd['replication p-value'].apply(lambda x: f"{x:.2e}".split("e"))]
    table_code = dd.to_latex(escape=False, index=False)
    table_code = table_code.replace("_", "\_")
    repl_f.write(table_code)

# %% [markdown]
# ___

# %% [markdown]
# Count loci

# %%
condition = (loci_mapping.PCA != "YES") & (loci_mapping.exclude != "YES") & (loci_mapping.suggestive_significance != "YES") & (loci_mapping.handcrafted.isnull())

# %%
loci_mapping.query("PCA != 'YES' and exclude != 'YES' and suggestive_significance != 'YES' and handcrafted.isnull()")
