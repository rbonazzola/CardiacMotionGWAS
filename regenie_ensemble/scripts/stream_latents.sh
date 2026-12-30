#!/bin/bash
# Write the covariates and latents of some step 2 batches to stdout (gzip, tab-separated), without the ID columns.
# Rows are in the order of the phenotype files. Covariates are NA for subjects that are not in the GWAS sample.
# The output is individual-level data: pipe it to analysis/latent_matrix.py and do not save it.
# Usage: stream_latents.sh <data dir: data or data/rv> <batch> [<batch> ...]
set -euo pipefail
cd "${GWAS_DIR:-$HOME/scratch/gwas}"
D=$1; shift
FILES=()
for b in "$@"; do
  while read -r ch run; do FILES+=("pheno/$ch/$run.tsv"); done < <(awk -F'\t' -v b="$b" '$1==b { n=split($3, r, ","); for (i=1; i<=n; i++) print $2, r[i] }' pheno/batches/batches.tsv)
done
[ ${#FILES[@]} -gt 0 ] || { echo "no runs found" >&2; exit 1; }
N=$(for f in "${FILES[@]}"; do cut -f1,2 "$f" | md5sum; done | sort -u | wc -l)
[ "$N" = 1 ] || { echo "the phenotype files list different subjects or a different order" >&2; exit 1; }
covariates() {
  awk -v OFS='\t' '
    FILENAME==ARGV[1] { keep[$2]=1; next }
    FILENAME==ARGV[2] { s=""; for (i=3; i<=NF; i++) s = s (i>3 ? OFS : "") (FNR==1 ? "cov_" $i : $i)
                        if (FNR==1) { head=s; for (i=3; i<=NF; i++) na = na (i>3 ? OFS : "") "NA" } else if ($2 in keep) cov[$2]=s
                        next }
    FNR==1 { print head; next }
    { print ($2 in cov) ? cov[$2] : na }' "$D/keep_step1.txt" "$D/covariates_bmi.tsv" <(cut -f1,2 "${FILES[0]}")
}
latents() {
  paste "${FILES[@]}" | awk -F'\t' -v OFS='\t' '
    NR==1 { for (i=1; i<=NF; i++) if ($i!="FID" && $i!="IID") k[++n]=i }
    { s=$k[1]; for (j=2; j<=n; j++) s = s OFS $k[j]; print s }'
}
paste <(covariates) <(latents) | nice gzip -1
