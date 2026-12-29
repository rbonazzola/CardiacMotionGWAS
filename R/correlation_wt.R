library(dplyr)
library(corrplot)

spreadsheet_url <- "https://docs.google.com/spreadsheets/d/1XvVDFZSvcWWyVaLaQuTpglOqrCGB6Kdf6c78JJxymYw/gviz/tq?tqx=out:csv&sheet=loci_mapping"
loci_data <- googlesheets4::read_sheet(spreadsheet_url)
loci_data <- loci_data %>% dplyr::filter(is.na(duplicated))

abs_wt = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/data/absolute_wall_thickening.csv")
rel_wt = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/data/relative_wall_thickening.csv")

z_vars = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/output/latent_vector_all_chambers.csv")

best_assoc_per_region_df <- read.csv("/home/rodrigo//01_repos/CardiacMotionGWAS/results/best_assoc_per_region_only_dynamic.csv")
phenos <- apply(best_assoc_per_region_df, 1, function(row) g("{row[15]}_{row[2]}_{row[3]}"))
ids <- rel_wt$ID %>% intersect(., z_vars$ID) %>% intersect(., rel_wt$ID) %>% intersect(., abs_wt$ID)
ids <- as.character(ids)

rownames(z_vars) <- as.integer(z_vars$ID)
z_vars <- z_vars %>% select(-ID)
z_vars <- z_vars[ids, unique(phenos)]

rownames(abs_wt) <- as.character(abs_wt$ID)

# lvv_times <- lvv_times %>% select(-ID)
# lvv_times <- lvv_times[ids,]

handcrafted_indices <- inner_join(abs_wt, rel_wt)
rownames(handcrafted_indices) <- handcrafted_indices$ID
handcrafted_indices <- handcrafted_indices %>% select(-ID)
handcrafted_indices <- handcrafted_indices[ids,]

mapping <- best_assoc_per_region_df$region
names(mapping) <- phenos

corr_matrix = cor(z_vars, handcrafted_indices)
rownames(corr_matrix) <- mapping[rownames(corr_matrix)]

# hc <- hclust(dist(corr_matrix))

# reordered_matrix <- corr_matrix[hc$order,]

corr_matrix <- corr_matrix * sign(corr_matrix[, "absolute_wall_thickness_aha01"])

rownames(corr_matrix) <- sapply(rownames(corr_matrix), function(region) as.character(loci_data[loci_data$region == region, "candidate_gene"]))
corr_matrix <- corr_matrix[rownames(corr_matrix) != "character(0)",]

# corr_matrix <- corr_matrix[order(-corr_matrix[,"midpoint"]),]
corr_matrix <- corr_matrix[order(-corr_matrix[,"absolute_wall_thickness_aha01"]),]

FILENAME <- "correlation_wt.eps"
# FILENAME <- "previous_gwas_fpca.eps"
setEPS()
postscript(FILENAME, width = 13, height = 10)

corr_matrix <- as.data.frame(corr_matrix)
#corr_matrix <- corr_matrix %>% select(-LVM_MEAN)
#corr_matrix <- corr_matrix %>% rename(LVM=LVM_ED)

colnames(corr_matrix) <- gsub(pattern = ".*ness_", "", colnames(corr_matrix)) %>% toupper()

corrplot::corrplot(
  as.matrix(corr_matrix), 
  #method="color",
  #addgrid.col = 'white',
  tl.cex = 1.5, cl.cex = 1.5, 
  tl.col = "black", tl.srt = 75
)

dev.off()