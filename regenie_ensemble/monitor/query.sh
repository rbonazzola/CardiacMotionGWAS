# Runs on CSF3 (read only). $1 = array job, $2 = collect job
export SLURM_TIME_FORMAT=%s
echo "@now $(date +%s)"
sacct -n -X -P -S now-30days -j $1,$2 -o JobID,State,Elapsed,Start,End,NodeList 2>/dev/null | sed 's/^/@acct /'
squeue -h -r -u $USER -o '%i|%T|%M|%l|%r|%N|%j|%P' | sed 's/^/@q /'
squeue -h -t PD -p serial -o '%Q' | awk -v m="$(squeue -h -t PD -j $1 -o %Q 2>/dev/null | sort -n | tail -1)" '{n++; if(m!="" && $1>m) a++} END{print "@ahead", (m==""?"-":a+0), n+0}'
sinfo -h -N -p serial -o '%N|%T|%C' | sed 's/^/@node /'
squeue -h -u $USER -j $1 -t PD --start -o '%S' 2>/dev/null | grep -v N/A | sort | head -1 | sed 's/^/@start /'
echo "@files $(ls ~/scratch/gwas/results/hist | grep -c 'tsv$')"
echo "@end"
