#!/bin/bash
#SBATCH -p serial
#SBATCH -t 0-01:00
#SBATCH -J gwas_collect
#SBATCH -o logs/collect_hits.log
set -euo pipefail
cd ~/scratch/gwas
~/miniforge3/envs/cardio/bin/python3 scripts/collect_hits.py results
