#!/bin/bash
#SBATCH -p multicore
#SBATCH -n 8
#SBATCH -t 1-00:00
#SBATCH -J bgen2pgen
#SBATCH -a 1-22
#SBATCH -o logs/bgen2pgen_%a.log
# Imputed BGEN -> pgen for the GWAS: white British with BMI, union of the LV and RV samples, MAF >= 0.001 and INFO >= 0.8 (from mfi).
set -euo pipefail
cd ~/scratch/gwas
C=$SLURM_ARRAY_TASK_ID
I=~/scratch/data/ukbb/genetics/imputed
SIF=~/scratch/gwas/containers/nf-gwas_v1.0.11.sif
mkdir -p pgen/tmp
awk '$6>=0.001 && $8>=0.8{print $2}' $I/mfi/ukb_mfi_chr${C}_v3.txt > pgen/tmp/extract_c${C}.txt
apptainer exec --env LC_ALL=C,LANG=C -B /mnt,/net,/scratch $SIF plink2 \
  --bgen $I/ukb22828_c${C}_b0_v3.bgen ref-first --sample $I/sample/ukb22828_c1_b0_v3_s487276.sample \
  --keep data/keep_wb_bmi_lv_rv_union.txt --extract pgen/tmp/extract_c${C}.txt \
  --threads $SLURM_NTASKS --memory 30000 --make-pgen --out pgen/ukb_imp_wb_c${C}
