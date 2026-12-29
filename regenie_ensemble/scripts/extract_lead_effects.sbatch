#!/bin/bash
#SBATCH -p serial
#SBATCH -t 0-00:20
#SBATCH -J gwas_leads
#SBATCH -a 1-88%40
#SBATCH -o logs/leads_%a.log
# Effects of a fixed list of variants in EVERY phenotype, significant or not.
# Task = (batch, chromosome), same numbering as step2.sbatch; 1-88 = lv_b01..lv_b04.
# All files of a chromosome hold the same variants in the same order, so the lines are located once and then read by number;
# each file is checked: same number of rows and same variant IDs, or the task fails.
# Test: OUT=results/test_leads LIMIT=3 SLURM_ARRAY_TASK_ID=21 bash scripts/extract_lead_effects.sbatch
set -euo pipefail
cd ~/scratch/gwas
T=$((SLURM_ARRAY_TASK_ID - 1)); C=$((T % 22 + 1))
BATCH=$(sed -n "$((T / 22 + 2))p" pheno/batches/batches.tsv | cut -f1)
VARS=${VARS:-results/lead_variants.tsv}; OUT=${OUT:-results/lead_effects}; LIMIT=${LIMIT:-0}
mkdir -p $OUT; P=${BATCH}_c$C; O=$OUT/$P.tsv.gz
W=$(mktemp -d); trap 'rm -rf $W' EXIT
mapfile -t FILES < <(ls step2/$BATCH | grep "^c${C}_.*\.regenie\.gz$")
[ "$LIMIT" -gt 0 ] && FILES=("${FILES[@]:0:$LIMIT}")
awk -v c=$C 'NR>1 && $1==c { print $1,$2,$3,$4,$5 }' $VARS | sort -u > $W/want
WANT=$(wc -l < $W/want)
[ "$WANT" -gt 0 ] || { echo "no variants on chromosome $C"; exit 1; }
zcat step2/$BATCH/${FILES[0]} | awk -v w=$W/want 'BEGIN { while ((getline l < w) > 0) s[l]=1 }
  FNR==1 { if ($10!="BETA" || $11!="SE" || $13!="LOG10P") { print "bad header" > "/dev/stderr"; exit 1 } next }
  (($1" "$2" "$3" "$4" "$5) in s) { print NR, $3 }' > $W/lines
[ "$(wc -l < $W/lines)" -eq "$WANT" ] || { echo "found $(wc -l < $W/lines) of $WANT variants"; exit 1; }
for f in "${FILES[@]}"; do
  ph=${f#c${C}_}; ph=${ph%.regenie.gz}
  # awk stops after the last line it needs; zcat then ends with SIGPIPE, so only the awk status counts
  { zcat step2/$BATCH/$f 2>/dev/null || true; } | awk -v ph=$ph -v l=$W/lines -v n=$WANT -v OFS='\t' '
    BEGIN { while ((getline x < l) > 0) { split(x, a, " "); id[a[1]]=a[2] } }
    NR in id { if ($3 != id[NR]) { print "variant order differs in " ph > "/dev/stderr"; bad=1; exit 1 }
               print ph,$1,$2,$3,$4,$5,$6,$10,$11,$13; if (++k == n) exit }
    END { if (bad || k != n) { print "incomplete: " ph, k+0 "/" n > "/dev/stderr"; exit 1 } }'
done | gzip > $O.tmp
mv $O.tmp $O
echo "done $P files=${#FILES[@]} variants=$WANT"
