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

# %% [markdown]
#
# # Left ventricle bullseye
#
# This example demonstrates how to create the 17 segment model for the left
# ventricle recommended by the American Heart Association (AHA).
#
# .. redirect-from:: /gallery/specialty_plots/leftventricle_bulleye
#
# See also the :doc:`/gallery/pie_and_polar_charts/nested_pie` example.
#

# %% jupyter={"outputs_hidden": false}
from cardiac_mesh.lv_aha_quantification import bullseye_plot

# %%
from easydict import EasyDict

os.chdir(f"{os.environ['HOME']}/01_repos")
from CardiacMotionGWAS.helpers import EnsembleGWASResults, fetch_loci_mapping
from CardiacMotion.utils.run_helpers import Run, compute_thickness_per_aha
from paths import Paths

lvwt_results = EnsembleGWASResults(root_dir=f"{Paths.Data.gwas_results}/LVWT")
snp_info = lvwt_results.region_assocs_df.loc[lvwt_results.region_assocs_df.groupby("SNP").P.idxmin()]
snp_info = snp_info.iloc[:,[2,4,3,1,4,5,6]]
# assocs_for_relevant_regions = lvwt_results.region_assocs_df[lvwt_results.region_assocs_df.region.apply(lambda region: region in relevant_regions)]
# lead_snp_df = assocs_for_raelevant_regions.loc[assocs_for_relevant_regions.groupby("region").P.idxmin()]
# lead_snp_df = lead_snp_df.sort_values(["CHR", "BP"])

snp_info_dict = EasyDict(snp_info.set_index("SNP").to_dict())

# %%
pvals_df = pd.read_csv("/home/user/01_repos/CardiacMotionGWAS/results/LVWT_pvals.csv")
pvals_df = pvals_df.set_index(["magnitude", "rel_or_abs", "phase", "segment"])
log_pvals = -np.log10(pvals_df)

log_pvals_thickness_ed = log_pvals.transpose()["thickness", "absolute", "ED"]
log_pvals_thickness_ed = log_pvals_thickness_ed.drop("avg", axis=1)

log_pvals_thickness_es = log_pvals.transpose()["thickness", "absolute", "ES"]
log_pvals_thickness_es = log_pvals_thickness_es.drop("avg", axis=1)
log_pvals_thickness_es['aha01'] = log_pvals_thickness_es.apply(lambda row: 0.67*row.aha06+0.33*row.aha03, axis=1)
log_pvals_thickness_es['aha02'] = log_pvals_thickness_es.apply(lambda row: 0.33*row.aha06+0.67*row.aha03, axis=1)
log_pvals_thickness_es['aha08'] = log_pvals_thickness_es.apply(lambda row: 0.5*row.aha07+0.5*row.aha09, axis=1)
log_pvals_thickness_es['aha11'] = log_pvals_thickness_es.apply(lambda row: 0.5*row.aha10+0.5*row.aha12, axis=1)
log_pvals_thickness_es = log_pvals_thickness_es[sorted(log_pvals_thickness_es.columns)]

log_pvals_thickness_rel_ed = log_pvals.transpose()["thickness", "relative", "ED"]
log_pvals_thickness_rel_ed = log_pvals_thickness_rel_ed.drop("avg", axis=1)

log_pvals_thickness_rel_es = log_pvals.transpose()["thickness", "relative", "ES"]
log_pvals_thickness_rel_es = log_pvals_thickness_rel_es.drop("avg", axis=1)

log_pvals_thickening_abs = log_pvals.transpose()["thickening", "absolute"]
# log_pvals_thickening_abs = log_pvals_thickening_abs.drop("avg", axis=1)

log_pvals_thickening_rel = log_pvals.transpose()["thickening", "relative"]
# log_pvals_thickening_rel = log_pvals_thickening_rel.drop("avg", axis=1)

# %%
# Make a figure and axes with dimensions as desired.

cmap = mpl.cm.viridis
norm = mpl.colors.Normalize(vmin=0, vmax=15)

for i, (snp, row) in enumerate(list(log_pvals_thickness_ed.iterrows())[0:1]):
    
    fig = plt.figure(figsize=(70, 10), layout="constrained")
    fig.get_layout_engine().set(wspace=.3, w_pad=.2)
    fig.canvas.manager.set_window_title('Left Ventricle Bulls Eyes (AHA)')
    
    axs = fig.subplots(1, 6, subplot_kw=dict(projection='polar'))
    axs = [axs]
    
    snp = log_pvals_thickness_ed.index[i]
    data_ed = log_pvals_thickness_ed.iloc[i]
    data_es = log_pvals_thickness_es.iloc[i]
    data_rel_ed = log_pvals_thickness_rel_ed.iloc[i]
    data_rel_es = log_pvals_thickness_rel_es.iloc[i]
    data_thickening_abs = log_pvals_thickening_abs.iloc[i]
    data_thickening_rel = log_pvals_thickening_rel.iloc[i]
    
    axs[0][0].text(-0.1, 0.1, f"{snp}\nchr. {snp_info_dict.CHR[snp]}, pos. {snp_info_dict.BP[snp]}", fontsize=50, va='center', ha='center', rotation=0)
    
    # fig.colorbar(
    #   mpl.cm.ScalarMappable(cmap=cmap, norm=norm),
    #   cax=axs[0][0].inset_axes([0, -.15, 1, .1]),
    #   orientation='horizontal', label='-log10(p)'
    # )
    # print(data_es)
    # Create the 17 segment model
    bullseye_plot(axs[0][0], data_ed, cmap=cmap, norm=norm)
    bullseye_plot(axs[0][1], data_es, cmap=cmap, norm=norm)
    bullseye_plot(axs[0][2], data_rel_ed, cmap=cmap, norm=norm)
    bullseye_plot(axs[0][3], data_rel_es, cmap=cmap, norm=norm)
    bullseye_plot(axs[0][4], data_thickening_abs, cmap=cmap, norm=norm)
    bullseye_plot(axs[0][5], data_thickening_rel, cmap=cmap, norm=norm)
    
    
    filename = f'CardiacMotionGWAS/bullseye/chr{str(snp_info_dict.CHR[snp]).zfill(2)}_{str(snp_info_dict.BP[snp]).zfill(9)}_{snp}.eps'
    plt.savefig(filename, format='eps')

    plt.show()

# %%

# %%
