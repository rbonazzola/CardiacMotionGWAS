#!/bin/bash
# Genetic QC fields (22000-22029, incl. 40 PCs in 22009) for every participant, from the main
# phenotype release. eids are phenotype eids (same as the CardiacMotion latents).
set -euo pipefail
TAB=~/scratch/data/ukbb/ukb722294.tsv.tab
OUT=~/scratch/gwas/data/ukb_genetic_qc_fields.tsv
cols=$(head -1 "$TAB" | tr '\t' '\n' | grep -nE '^(f\.eid|f\.220(0[0-9]|1[0-9]|2[0-9])\.)' | cut -d: -f1 | paste -sd,)
cut -f"$cols" "$TAB" > "$OUT"
echo "wrote $OUT: $(wc -l < "$OUT") rows, $(head -1 "$OUT" | tr '\t' '\n' | wc -l) columns"
