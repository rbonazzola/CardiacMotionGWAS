library(tidyverse)
library(corrplot)
library(googlesheets4)

CARDIAC_GWAS_REPO <- "~/01_repos/CardiacMotionGWAS/"
setwd(CARDIAC_GWAS_REPO)

spreadsheet_url <- "https://docs.google.com/spreadsheets/d/1XvVDFZSvcWWyVaLaQuTpglOqrCGB6Kdf6c78JJxymYw/gviz/tq?tqx=out:csv&sheet=loci_mapping"
loci_data <- googlesheets4::read_sheet(spreadsheet_url)
loci_data <- loci_data %>% dplyr::filter(is.na(duplicated))

SNPS_LOCATIONS = "~/01_repos/CardiacMotionGWAS/results/snps_for_biomart__one_per_region.txt"
snps_locations = read.csv(SNPS_LOCATIONS)

our_log10p_df <- read_csv("/home/rodrigo/01_repos/CardiacMotionGWAS/results/log10p_dynamic.csv")
# our_log10p_df <- read_csv("/home/rodrigo/01_repos/CardiacMotionGWAS/results/log10p_static.csv")
our_log10p_df <- inner_join(our_log10p_df, snps_locations)

ecg_df <- read_csv("/home/rodrigo/01_repos/CardiacMotionGWAS/data/data_tmp/unadjusted_1ec1956c84c/unadjusted.snpstats.csv")
best_ecg_df <- ecg_df %>% dplyr::select(SNP, maxLogP)

cardiac_indices_df <- read_csv("/home/rodrigo/01_repos/CardiacMotionGWAS/results/all_handcrafted_log10p.csv")
# cardiac_indices_df <- read_csv("/home/rodrigo/01_repos/CardiacMotionGWAS/results/fpca_log10p.csv")
cardiac_indices_df <- cbind(cardiac_indices_df %>% select(-region) %>% apply(1, max), cardiac_indices_df)
cardiac_indices_df <- cardiac_indices_df %>% select(-LVM_MEAN)
cardiac_indices_df <- cardiac_indices_df %>% rename(LVM=LVM_ED)

# cardiac_indices_df <- cardiac_indices_df %>% select(-LVM_FPC001, -LVM_FPC002, -LVM_FPC003, -LVM_FPC004, -LVM_FPC005)
colnames(cardiac_indices_df)[1] <- "Best from rest"

# joined_df <- inner_join(our_log10p_df, cardiac_indices_df)
joined_df <- inner_join(our_log10p_df, ecg_df)
assocs_df <- joined_df %>% rename("Best from ensemble"=min_P, "Best from ECG"=maxLogP) %>% dplyr::select(region, "Best from ensemble", "Best from ECG")

print(assocs_df)
print(cardiac_indices_df)

assocs_df <- inner_join(assocs_df, cardiac_indices_df)
assocs_df <- assocs_df %>% dplyr::select(-region)

# assocs_df <- joined_df %>% rename("Best from ensemble"=min_P) %>% dplyr::select(-CHR, -SNP, -BP, -region)
# assocs_df <- joined_df %>% rename("Best from ECG"=maxLogP)

#best_from_ecg=maxLogP) %>% dplyr::select(best_from_ensemble, best_from_ecg)
assocs_mtx <- as.matrix(assocs_df)

rownames(assocs_mtx) <- sapply(joined_df$region, function(region) as.character(loci_data[loci_data$region == region, "candidate_gene"]))
assocs_mtx <- assocs_mtx[rownames(assocs_mtx) != "character(0)",]

assocs_mtx <- assocs_mtx - 2.316
assocs_mtx_capped = assocs_mtx
assocs_mtx_capped[assocs_mtx_capped > 15 ] = 15
assocs_mtx_capped[assocs_mtx_capped < 0 ] = 0

FILENAME <- "previous_gwas_ecg.eps"
# FILENAME <- "previous_gwas_fpca.eps"
setEPS()
postscript(FILENAME, width = 10, height = 18)

assocs_mtx_capped <- assocs_mtx_capped[1:35, ]

ordered_cols <- c("Best from ensemble", "Best from ECG", "Best from rest", "LVEDV", "RVEDV", "LVESV","RVESV", "LVM", "LVEF", "RVEF", "LVSV", "RVSV", "LV_FWHM", "LVV_minimum_tf", "abs_wall_thickening", "rel_wall_thickening")
assocs_mtx_capped <- assocs_mtx_capped[, ordered_cols]


best_assoc_per_region_df <- read.csv("/home/rodrigo//01_repos/CardiacMotionGWAS/results/best_assoc_per_region_only_dynamic.csv")

corrplot(
  # t(assocs_mtx_capped),
  assocs_mtx_capped,
  method="color",
  is.corr = FALSE, 
  tl.cex = 1.5, cl.cex = 1.5, tl.col = "black", tl.srt = 75, 
  #col = c(rev(COL1("Reds", 100)), COL1("Blues", 100)),
  col = COL2("RdBu", 200),
  addgrid.col = 'white'
  # cl.pos = 'r'
)

dev.off()