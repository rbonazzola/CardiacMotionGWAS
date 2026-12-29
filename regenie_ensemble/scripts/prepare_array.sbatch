#!/bin/bash
#SBATCH -p multicore
#SBATCH -n 8
#SBATCH -t 0-06:00
#SBATCH -J prep_array
#SBATCH -o logs/prepare_array_%j.log
# Step-1 genotypes: array calls chr1-22 merged for the LV+RV white British sample, then the usual
# REGENIE step-1 QC (MAF >= 0.01, MAC >= 100, missingness <= 10% per SNP and sample, HWE p >= 1e-15).
set -euo pipefail
cd ~/scratch/gwas
G=~/scratch/data/ukbb/genetics/calls
SIF=~/scratch/gwas/containers/nf-gwas_v1.0.11.sif
run() { apptainer exec --env LC_ALL=C,LANG=C -B /mnt,/net,/scratch "$SIF" "$@"; }
: > array/merge_list.txt
for C in $(seq 1 22); do
  echo "$G/ukb22418_c${C}_b0_v2.bed $G/bim/ukb_snp_chr${C}_v2.bim $G/fam/ukb22418_c1_b0_v2_s488244.fam" >> array/merge_list.txt
done
run plink --merge-list array/merge_list.txt --keep data/keep_wb_bmi_lv_rv_union.txt \
  --threads $SLURM_NTASKS --memory 30000 --make-bed --out array/ukb_array_wb
run plink2 --bfile array/ukb_array_wb --maf 0.01 --mac 100 --geno 0.1 --hwe 1e-15 --mind 0.1 \
  --write-snplist --write-samples --no-id-header --threads $SLURM_NTASKS --out array/qc_pass
wc -l array/qc_pass.snplist array/qc_pass.id
