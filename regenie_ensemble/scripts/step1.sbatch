#!/bin/bash
#SBATCH -p multicore,multicore_small
#SBATCH -n 8
#SBATCH -t 0-12:00
#SBATCH -J regenie_s1
#SBATCH -a 1-144%40
#SBATCH -o logs/step1_%a.log
# REGENIE step 1, one task per latent run (task N = row N of pheno/runs.tsv), on the QC'd array calls.
set -euo pipefail
cd ~/scratch/gwas
read -r CH RUN NL PHENO < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" pheno/runs.tsv)
D=data; [ "$CH" = rv ] && D=data/rv
SIF=~/scratch/gwas/containers/nf-gwas_v1.0.11.sif
run() { apptainer exec --env LC_ALL=C,LANG=C -B /mnt,/net,/scratch "$SIF" "$@"; }
mkdir -p step1/$CH tmp
# chamber sample minus anyone dropped by the array --mind filter (written by the first task to get here)
if [ ! -s $D/keep_step1.txt ]; then
  awk 'NR==FNR{ok[$2]=1; next} ($2 in ok)' array/qc_pass.id $D/keep_wb_bmi.txt > $D/keep_step1.txt.$$
  mv -n $D/keep_step1.txt.$$ $D/keep_step1.txt; rm -f $D/keep_step1.txt.$$
fi
COV=$D/covariates_bmi.tsv
COVS=$(head -1 $COV | cut -f3- | tr '\t' ',')
run regenie --step 1 --bed array/ukb_array_wb --extract array/qc_pass.snplist \
  --keep $D/keep_step1.txt \
  --phenoFile $PHENO --covarFile $COV --covarColList $COVS \
  --bsize 1000 --lowmem --lowmem-prefix tmp/s1_${RUN} --gz --threads $SLURM_NTASKS --out step1/$CH/$RUN
rm -f tmp/s1_${RUN}*
