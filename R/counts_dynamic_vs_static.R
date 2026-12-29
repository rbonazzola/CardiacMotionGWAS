library(corrplot)

setwd("~/01_repos/CardiacMotionGWAS/results")

files = c(
  "counts_mostly_dynamic.eps"="counts_mostly_dynamic.csv",
  "counts_mostly_static.eps"="counts_mostly_static.csv",
  "counts_both_static_and_dynamic.eps"="counts_both_static_and_dynamic.csv"
)

for (filename in names(files)) {
  
    # print(list.files("."))
    print(files[filename])
    counts_df = read.csv(files[filename], skip = 1)
    rownames(counts_df) <- counts_df[,1]
    counts_df = counts_df[,2:ncol(counts_df)]
    counts_df[counts_df > 10] <- 10
    
    FILENAME <- filename
    # FILENAME <- "previous_gwas_fpca.eps"
    setEPS()
    postscript(FILENAME, width = 13, height = 10)
    
    corrplot::corrplot(
      as.matrix(counts_df), 
      #method="color",
      #addgrid.col = 'white',
      tl.cex = 1.5, cl.cex = 1.5, 
      tl.col = "black", tl.srt = 75,
      method="color",
      is.corr = FALSE, 
      cl.length = 6 # max(counts_df)+1
    )
    
    dev.off()
}