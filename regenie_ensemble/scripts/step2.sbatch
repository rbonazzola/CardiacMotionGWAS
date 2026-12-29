#!/bin/bash
#SBATCH -p multicore,multicore_small
#SBATCH -n 8
#SBATCH -t 2-00:00
#SBATCH -J regenie_s2
#SBATCH -a 1-264%60
#SBATCH -o logs/step2_%a.log
# REGENIE step 2 on the imputed BGENs (MAF >= 0.001, INFO >= 0.8 from mfi): task = (batch, chromosome),
# 12 batches (pheno/batches/batches.tsv) x 22 autosomes; chromosome varies fastest.
set -euo pipefail
cd ~/scratch/gwas
T=$((SLURM_ARRAY_TASK_ID - 1))
C=$((T % 22 + 1))
read -r BATCH CH RUNS NP < <(sed -n "$((T / 22 + 2))p" pheno/batches/batches.tsv)
D=data; [ "$CH" = rv ] && D=data/rv
I=~/scratch/data/ukbb/genetics/imputed
SIF=~/scratch/gwas/containers/nf-gwas_v1.0.11.sif
run() { apptainer exec --env LC_ALL=C,LANG=C -B /mnt,/net,/scratch "$SIF" "$@"; }
mkdir -p step2/$BATCH tmp
if [ ! -s tmp/extract_imp_c$C.txt ]; then
  awk '$6>=0.001 && $8>=0.8{print $2}' $I/mfi/ukb_mfi_chr${C}_v3.txt > tmp/extract_imp_c$C.txt.$$
  mv -n tmp/extract_imp_c$C.txt.$$ tmp/extract_imp_c$C.txt; rm -f tmp/extract_imp_c$C.txt.$$
fi
for R in ${RUNS//,/ }; do cat step1/$CH/${R}_pred.list; done > tmp/pred_${BATCH}_c$C.list
COV=$D/covariates_bmi.tsv
COVS=$(head -1 $COV | cut -f3- | tr '\t' ',')
run regenie --step 2 --bgen $I/ukb22828_c${C}_b0_v3.bgen --ref-first \
  --sample $I/sample/ukb22828_c1_b0_v3_s487276.sample --extract tmp/extract_imp_c$C.txt \
  --keep $D/keep_step1.txt --phenoFile pheno/batches/$BATCH.tsv --covarFile $COV --covarColList $COVS \
  --pred tmp/pred_${BATCH}_c$C.list --bsize 400 --minMAC 20 --threads $SLURM_NTASKS --gz \
  --out step2/$BATCH/c$C
