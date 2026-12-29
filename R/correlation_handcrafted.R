library(dplyr)
library(corrplot)
library(glue)

spreadsheet_url <- "https://docs.google.com/spreadsheets/d/1XvVDFZSvcWWyVaLaQuTpglOqrCGB6Kdf6c78JJxymYw/gviz/tq?tqx=out:csv&sheet=loci_mapping"
loci_data       <- googlesheets4::read_sheet(spreadsheet_url)
loci_data       <- loci_data %>% dplyr::filter(is.na(duplicated))

abs_wt      = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/data/absolute_wall_thickening.csv")
rel_wt      = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/data/relative_wall_thickening.csv")
volind      = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/data/cardiac_indices_ed_and_es.csv")
lvv_times   = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/data/LVV_FWHM.csv")
# z_vars    = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/output/latent_vector_all_chambers.csv")
z_vars_orig = read.csv("/home/rodrigo/01_repos/CardiacMotionGWAS/output/merged_latent_vector_all_runs.csv")

ids <- volind$ID %>% intersect(., z_vars_orig$ID) %>% intersect(., rel_wt$ID) %>% intersect(., abs_wt$ID) %>% intersect(., lvv_times$ID) 
ids <- as.character(ids)

rownames(z_vars_orig) <- as.integer(z_vars_orig$ID)
z_vars_orig           <- z_vars_orig %>% select(-ID)
z_vars_orig           <- z_vars_orig[ids,]

for (VARIABLE_TYPE in c("dynamic", "static")) {
  best_assoc_per_region_df <- read.csv(glue("/home/rodrigo/01_repos/CardiacMotionGWAS/results/best_assoc_per_region_only_{VARIABLE_TYPE}.csv"))
  best_assoc_per_region_df <- best_assoc_per_region_df %>% filter(P < 5e-9)
  best_per_chamber_df_lst <- split(best_assoc_per_region_df, best_assoc_per_region_df$chamber)
  
  rownames(lvv_times)            = as.character(lvv_times$ID)
  handcrafted_indices            = inner_join(lvv_times, volind)
  rownames(handcrafted_indices)  = handcrafted_indices$ID
  handcrafted_indices            = handcrafted_indices %>% select(-ID)
  handcrafted_indices            = handcrafted_indices[ids,]
  
  patch_phenos <- function(df) {
    sapply(
      strsplit(df$full_pheno, "_"), 
      function(x) x[2:1] %>% paste0(collapse="_")
    )
  }
  
  for (chamber in names(best_per_chamber_df_lst)) {
  
      best_per_chamber_df <- best_per_chamber_df_lst[[chamber]]
      phenos <- patch_phenos(best_per_chamber_df)
    
      # ids <- volind$ID %>% intersect(., z_vars$ID) %>% intersect(., rel_wt$ID) %>% intersect(., abs_wt$ID) %>% intersect(., lvv_times$ID) 
      # ids <- as.character(ids)
      
      # rownames(z_vars) <- as.integer(z_vars$ID)
      # z_vars           <- z_vars %>% select(-ID)
      # z_vars           <- z_vars[ids, unique(phenos)]
      
      z_vars <- z_vars_orig[, unique(phenos)]
      
      mapping <- best_per_chamber_df$region
      names(mapping) <- phenos
      
      corr_matrix = cor(z_vars, handcrafted_indices)
      rownames(corr_matrix) <- mapping[rownames(corr_matrix)]
      
      # hc <- hclust(dist(corr_matrix))
      # reordered_matrix <- corr_matrix[hc$order,]
      corr_matrix <- corr_matrix * sign(corr_matrix[, "FWHM"])
      
      # Replace current row names ("region") by gene names.
      rownames(corr_matrix) <- sapply(
        rownames(corr_matrix), 
        function(region) as.character(loci_data[loci_data$region == region, "candidate_gene"])
      )
      
      corr_matrix <- corr_matrix[rownames(corr_matrix) != "character(0)",]
      
      corr_matrix <- corr_matrix[order(-corr_matrix[, "midpoint"]), ]
      
      FILENAME <- "correlation_z_{VARIABLE_TYPE}_handcrafted_{chamber}.eps" %>% glue::glue()
      # FILENAME <- "previous_gwas_fpca.eps"
      setEPS()
      postscript(FILENAME, width = 10, height = 18)
      
      corr_matrix <- as.data.frame(corr_matrix)
      corr_matrix <- corr_matrix %>% select(-LVM_MEAN)
      corr_matrix <- corr_matrix %>% rename(LVM=LVM_ED)
  
      print(corr_matrix)
      
      corrplot::corrplot(
        as.matrix(corr_matrix), 
        #method="color",
        #addgrid.col = 'white',
        tl.cex = 1, cl.cex = 1.5, 
        tl.col = "black", tl.srt = 75
      )
      
      dev.off()
      
  }
}