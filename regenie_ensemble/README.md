# GWAS of the CardiacMotion latents with REGENIE (ensemble_v2)

Genome-wide association of 3,456 latent phenotypes (static `z_c` and dynamic `z_s`) from 144 CardiacMotion
runs: 72 of the left ventricle (LV) and 72 of the right ventricle (RV). UK Biobank, white British, relatives
kept, autosomes only, hg19.

| | LV | RV |
|---|---|---|
| Runs / phenotypes | 72 / 1,728 | 72 / 1,728 |
| Subjects analysed | 75,763 | 75,635 |

## Status

| Step | State |
|---|---|
| 1-7. Sample, phenotypes, REGENIE steps 1 and 2 | Done, 2026-10-18 to 2026-11-21 |
| 8-9. Extraction and collection of hits | Submitted 2026-12-29 (jobs 27115234, 27115235); **not finished when this was written** (106 of 264 tasks) |
| 10. Gene annotation | Run only on a provisional subset (batches `lv_b01` to `lv_b04`, 1,200 latents) |
| 11. Effects of the lead variants in every latent | Submitted 2026-12-29 for the same subset (job 27116747); **not started when this was written** |
| 12-13. Static/dynamic index and explorer | Provisional, from signals with p < 1e-5 |

## Where things are

The work directory is `~/scratch/gwas` on CSF3 (University of Manchester). All paths below are relative to it.

**CSF3 deletes scratch files that are not read or written for 90 days, and scratch has no backup.** Copy
`results/` to permanent storage when step 9 finishes. The full step 2 output (76,032 files, about 1.8 TB) is
only on scratch.

| Folder here | Content |
|---|---|
| `scripts/` | Everything run in `~/scratch/gwas/scripts` |
| `scripts/unused/` | BGEN to PGEN conversion: started and cancelled; no result depends on it |
| `analysis/` | Static/dynamic index and the explorer page (run outside CSF3) |
| `monitor/` | Local page that shows the progress of the jobs |
| `upstream/` | Copies of scripts from other projects that made inputs of this GWAS |
| `metadata/` | Batches, runs and subjects left after each filter (counts only) |

## Inputs

| Input | Path on CSF3 |
|---|---|
| Latents | `~/scratch/src/CardiacMotion/mlruns/<exp>/<run>/artifacts/latents/latents.csv`; experiments `676890864642018688` (LV), `921963483589422666` (RV) |
| UKB phenotypes | `~/scratch/data/ukbb/ukb722294.tsv.tab` |
| Array genotypes | `~/scratch/data/ukbb/genetics/calls` (field 22418) |
| Imputed genotypes | `~/scratch/data/ukbb/genetics/imputed` (field 22828, v3) |
| ID bridge | `~/scratch/prs_cardiac/data/id_map.tsv` (`eid`, `geno_id`) |
| LD regions | `~/scratch/src/GWAS_pipeline/data/ld_indep_regions/fourier_ls-all_EUR_hg19_named.bed` |

**Phenotype eids and genotype IDs are different.** Never join them directly: use the ID bridge.

Software: REGENIE 3.4, PLINK 1.90b6.21 and PLINK 2.00a2.3 from the container
`docker://quay.io/genepi/nf-gwas:v1.0.11`. Only the container is used, not the nf-gwas pipeline. Python: conda
environment `cardio`.

## Steps

```bash
cd ~/scratch/gwas
```

**0. Container**

```bash
cd containers && apptainer pull nf-gwas_v1.0.11.sif docker://quay.io/genepi/nf-gwas:v1.0.11 && cd ..
```

**1. Volume-curve QC** (from `~/scratch/src/CardiacMotion`). Excludes subjects with an implausible volume-time
curve. The LV volumes were computed on another cluster (Codon).

```bash
sbatch runs/submit_rv_volumes.sh
python scripts/volume_curve_qc.py --volumes data/lv_volumes_left_ventricle.csv --output data/volume_qc_left_ventricle.csv
python scripts/volume_curve_qc.py --volumes data/rv_volumes_right_ventricle.csv --output data/volume_qc_right_ventricle.csv --esv_min_ml 4.4
```

**2. Genetic QC fields**

```bash
bash scripts/extract_genetic_qc_fields.sh
```

**3. Sample and covariates**, for each chamber

```bash
python scripts/build_sample.py --chamber lv
python scripts/build_sample.py --chamber rv
python scripts/add_bmi.py data
python scripts/add_bmi.py data/rv
```

Filters: genotyped, in the ID bridge, reported sex equals genetic sex, no heterozygosity/missingness outliers,
no sex chromosome aneuploidy, kinship inferred, plausible volume curve, age and centre present, white British,
BMI present. BMI comes from `upstream/build_covariates_imaging.py`.

`data/keep_wb_bmi_lv_rv_union.txt` is the union of `data/keep_wb_bmi.txt` and `data/rv/keep_wb_bmi.txt`
(76,120 subjects). No saved script makes it.

**4. Phenotypes.** Rank-based inverse normal transform within each chamber sample. Covariates are not regressed
out here; REGENIE receives them.

```bash
python scripts/build_phenotypes.py
python scripts/make_step2_batches.py
```

**5. Array genotypes for step 1.** MAF >= 0.01, MAC >= 100, missingness <= 10%, HWE p >= 1e-15: 620,552 SNPs.

```bash
sbatch scripts/prepare_array.sbatch
```

**6. REGENIE step 1.** One task per run (144).

```bash
sbatch scripts/step1.sbatch
```

**7. REGENIE step 2.** One task per batch and chromosome: 12 batches x 22 = 264. Task
`t` is batch `(t-1) div 22 + 1` and chromosome `(t-1) mod 22 + 1`. Variants with MAF >= 0.001 and INFO >= 0.8
in the UKB MFI files; 14,877,647 variants per phenotype in the output.

```bash
sbatch --dependency=afterok:<step 1 job> scripts/step2.sbatch
```

Output: `step2/<batch>/c<chr>_<phenotype>.regenie.gz`. Phenotypes are named `<lv|rv>_<first 8 of run id>_<latent>`.

**8. Extract hits.** Same task numbering. Keeps variants with p < 1e-5 and a chi-square histogram per phenotype.

```bash
J=$(sbatch --parsable scripts/extract_hits.sbatch)
```

Time limits of waiting tasks were later reduced by chromosome with `scontrol` (chr 1-6: 45 min; 7-8: 40;
9-12: 30; 13-18: 25; 19-20: 20; 21-22: 15). The script keeps 1 hour.

**9. Collect hits.** Stops if any task or phenotype is missing.

```bash
sbatch -d afterok:$J scripts/collect_hits.sbatch
```

| File in `results/` | Content |
|---|---|
| `gws_variants_unique.tsv` | One row per variant with p < 5e-8, with its best phenotype |
| `gws_variants_all.tsv.gz` | Every significant variant-phenotype pair |
| `gws_lead_per_phenotype_locus.tsv` | Lead variant per phenotype and LD region |
| `gws_loci.tsv` | One row per LD region |
| `phenotype_summary.tsv` | Lambda GC, variants and loci per phenotype |
| `hits/` | Variants with p < 1e-5 |

**10. Annotate loci.** Needs internet for the two UCSC gene tables, so it was run outside CSF3.

```bash
python scripts/annotate_loci.py gws_loci.tsv loci_annotated.tsv ncbiRefSeqCurated.txt.gz ncbiRefSeqSelect.txt.gz \
  gws_lead_per_phenotype_locus.tsv
```

**11. Effects of the lead variants in every latent**, significant or not. The default array covers `lv_b01` to `lv_b04`.

```bash
python scripts/make_lead_variants.py results results/lead_variants.tsv
sbatch scripts/extract_lead_effects.sbatch
```

Output: `results/lead_effects/<batch>_c<chr>.tsv.gz` (phenotype, chr, pos, id, allele0, allele1, freq, beta, se, log10p).

**12. Static/dynamic index.** The rule is in `analysis/INDEX_RULE.md`. `static_dynamic_index_provisional.py` is the
provisional version (p < 1e-5 only); `static_dynamic_index.py` needs the output of step 11. The index orders loci; it is not
a formal test. It uses the maximum |z| over latents, which grows with the number of latents, so a replacement based on
all latents and control variants is under discussion.

**12b. Counts, filters and LaTeX table.** `cardiac_motion_upe/regenie.py` counts the runs with a signal per locus, filters runs by
hyperparameter or reconstruction error, and writes the table of loci. `metadata/run_info.tsv` has one row per run and was made on
CSF3 with `scripts/collect_run_info.py`. Tests: `python -m pytest tests`.

```python
from cardiac_motion_upe.regenie import RegenieEnsembleResults, fetch_candidate_genes
r = RegenieEnsembleResults("results", "loci_annotated.tsv")
r.filter_runs("static_representative == 'temporal_mean'").loci_table()
r.keep_top_n_per_chamber(20).to_latex("loci.tex", strict=True, candidate_genes=fetch_candidate_genes())
```

When a locus joins several LD regions, all the counts include all its regions. The provisional index (step 12) also takes the best
signal of each type from any of them, so the static and the dynamic signal can be different variants.

**12c. Correlation between latents.** `analysis/latent_correlation.py` compares static and dynamic latents of the same model that
share a locus with pairs that share none. Its input matrices are the correlations between latents after the GWAS covariates were
regressed out. Make them first, outside CSF3 (only latent-level results are saved):

```bash
ssh csf 'bash -s' -- data lv_b01 lv_b02 lv_b03 lv_b04 < scripts/stream_latents.sh | python analysis/latent_matrix.py <out dir> lv_b01_b04
```

**13. Explorer.** Builds one HTML file with the loci, regions and effects. It needs no server.

```bash
python analysis/explorer/build_explorer.py <results dir> loci_annotated.tsv ncbiRefSeqCurated.txt.gz explorer.html \
  --effects lead_effects_p1e-5.tsv.gz
```

`lead_effects_p1e-5.tsv.gz` holds the rows of `hits/` for the variants of step 11, with the same columns as its output.

## Decisions

- **Relatives kept.** REGENIE models relatedness, so the unrelated subset (field 22020) is not applied.
- **White British only.** `build_sample.py` also writes an all-ancestry version, which was not analysed.
- **Covariates:** sex, age, age², sex x age, array, imaging centre, PC1-20 and BMI.
- **Thresholds:** genome-wide 5e-8; study-wide 5e-8 / 3,456. The second is conservative, because the latents are
  correlated.
- **Loci:** LD-independent regions (Berisa & Pickrell, EUR). Step 10 merges regions with leads closer than 1 Mb.
  There is no clumping or conditional analysis, so one locus can contain several signals.

## Known limitations

- **Height is not a covariate.** The provisional results include known height and bone loci (for example near
  *HMGA2*, *EFEMP1* and *GDF5*), which can reflect body size.
- **RV volumes are too small.** The median end-diastolic volume is about one third of the expected value, and the
  cause is unknown. The QC metrics are relative to stroke volume, but `--esv_min_ml` is an absolute threshold.
- **Heart rate is not a covariate**, and it can contribute to the dynamic latents.
- **The X chromosome is not included.**

## Problems found

- REGENIE stops in the container without `LC_ALL=C`; the scripts set it.
- In the first step 1 submission (job 24739267), 24 tasks failed because the script stopped when `keep_step1.txt`
  already existed. The script was corrected and tasks 3-144 were run again as job 24740314. Step 2 is job 24740315.
