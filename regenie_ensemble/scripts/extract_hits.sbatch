#!/bin/bash
#SBATCH -p serial
#SBATCH -t 0-01:00
#SBATCH -J gwas_hits
#SBATCH -a 1-264%40
#SBATCH -o logs/hits_%a.log
# Filter REGENIE step 2 output: task = (batch, chromosome), same numbering as step2.sbatch.
# Writes, per task, variants with p < 1e-5 and a per-phenotype chi2 histogram (for lambda GC).
# Test: OUT=results/test LIMIT=4 SLURM_ARRAY_TASK_ID=22 bash scripts/extract_hits.sbatch
set -euo pipefail
cd ~/scratch/gwas
T=$((SLURM_ARRAY_TASK_ID - 1)); C=$((T % 22 + 1))
BATCH=$(sed -n "$((T / 22 + 2))p" pheno/batches/batches.tsv | cut -f1)
OUT=${OUT:-results}; LIMIT=${LIMIT:-0}
mkdir -p $OUT/hits $OUT/hist
P=${BATCH}_c$C
mapfile -t FILES < <(ls step2/$BATCH | grep "^c${C}_.*\.regenie\.gz$")
[ "$LIMIT" -gt 0 ] && FILES=("${FILES[@]:0:$LIMIT}")
H=$OUT/hits/$P.tsv.gz; G=$OUT/hist/$P.tsv
: > $G.tmp
for f in "${FILES[@]}"; do
  ph=${f#c${C}_}; ph=${ph%.regenie.gz}
  zcat step2/$BATCH/$f | awk -v ph=$ph -v hist=$G.tmp -v OFS='\t' '
    NR==1 { if ($12!="CHISQ" || $13!="LOG10P") { print "bad header" > "/dev/stderr"; exit 1 } next }
    $13=="NA" { na++; next }
    { n++; b=int($12*1000); if (b>5000) b=5000; h[b]++ }
    $13+0>=5 { print ph,$1,$2,$3,$4,$5,$6,$7,$8,$10,$11,$13 }
    END { print ph,"n",n+0 >> hist; print ph,"na",na+0 >> hist; for (b in h) print ph,b,h[b] >> hist }'
done | gzip > $H.tmp
mv $H.tmp $H; mv $G.tmp $G
echo "done $P files=${#FILES[@]}"
