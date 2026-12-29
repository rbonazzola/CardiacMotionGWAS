#!/bin/bash
#SBATCH -p multicore
#SBATCH -n 32
#SBATCH -t 0-04:00
#SBATCH -J rv_volumes
#SBATCH -o logs/rv_volumes_%j.log
# RV volume-time curves (closed RV+PVP+TVP surface) for the volume-curve QC before the GWAS.
source ~/miniforge3/etc/profile.d/conda.sh
conda activate cardio
cd ~/scratch/src/CardiacMotion
python scripts/compute_lv_volumes.py --bvalues_dir /net/scratch/t19767rb/src/CardiacSegmentation/.cache/params.h5 \
  --partition right_ventricle --method closed_surface --output data/rv_volumes_right_ventricle.csv --n_workers $SLURM_NTASKS
