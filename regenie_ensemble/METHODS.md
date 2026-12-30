# Methods for the paper: sample and association analysis

Part 1 is text for the manuscript. Part 2 gives the source of each statement. Part 3 lists what is missing.
Items in **[brackets]** must be filled in before submission.

## 1. Text

### Study sample

We analysed UK Biobank participants with cardiac magnetic resonance images from the first imaging visit
(application **[number]**). Latent variables were available for 95,950 participants. We excluded participants
without genotype data, with a mismatch between reported and genetic sex, with outlying heterozygosity or
missingness, with sex chromosome aneuploidy, or excluded from kinship inference by UK Biobank. We also excluded
participants with an implausible ventricular volume-time curve, and those without age, assessment centre or body
mass index (BMI) at the imaging visit (Table S1).

The volume-curve criterion was applied to each ventricle separately. A curve was implausible if it was noisy
(circular total variation above 1.3 times that of a single contraction-relaxation cycle), had a single-frame spike
(deviation from the 3-frame median above 15% of stroke volume), did not start and end near end-diastole (boundary
volume below 70% of stroke volume above the minimum), or had a collapsed cavity (end-systolic volume below 10 ml for
the left ventricle and 4.4 ml for the right ventricle). A low ejection fraction was not a reason for exclusion.

The analysis was restricted to participants of White British ancestry, defined by UK Biobank from self-reported
ethnic background and principal component analysis of the genotypes (field 22006) [1]. Related participants were
retained, because the association model accounts for relatedness. The final sample had 75,763 participants for the
left ventricle and 75,635 for the right ventricle. Of these, 23,532 (31.1%) and 23,492 (31.1%) had at least one
relative (third degree or closer) in the whole UK Biobank cohort (field 22021).

**Table S1. Participants left after each filter.**

| Filter | UK Biobank field | LV, n | LV, excluded | RV, n | RV, excluded |
|---|---|---:|---:|---:|---:|
| Latent variables available | - | 95,950 | - | 95,950 | - |
| Genotype data available | 22001 | 93,855 | 2,095 | 93,855 | 2,095 |
| Linked to the genetic data set | - | 93,630 | 225 | 93,630 | 225 |
| Reported sex equals genetic sex | 31, 22001 | 93,583 | 47 | 93,583 | 47 |
| No outlying heterozygosity or missingness | 22027 | 93,583 | 0 | 93,583 | 0 |
| No sex chromosome aneuploidy | 22019 | 93,544 | 39 | 93,544 | 39 |
| Included in kinship inference | 22021 | 93,543 | 1 | 93,543 | 1 |
| Plausible volume-time curve | - | 91,569 | 1,974 | 91,426 | 2,117 |
| Age and centre at imaging available | 21003, 54 | 91,154 | 415 | 91,013 | 413 |
| White British ancestry | 22006 | 77,747 | 13,407 | 77,621 | 13,392 |
| BMI at imaging available | 21002, 50 | 75,763 | 1,984 | 75,635 | 1,986 |
| Array missingness per participant of 10% or less | 22418 | 75,763 | 0 | 75,635 | 0 |

### Phenotypes and covariates

The phenotypes were 3,456 latent variables from 144 models (72 per ventricle). Each latent variable was transformed
to a normal distribution by rank (rank-based inverse normal transform, offset 0.5) within the sample of its
ventricle. The covariates were sex, age, age², sex × age, genotyping array, imaging centre, BMI and the first 20
genetic principal components provided by UK Biobank (field 22009). Age, centre and BMI were those of the imaging visit.

### Genome-wide association analysis

We used REGENIE v3.4 [2], which accounts for relatedness and population structure with a whole-genome regression
model. In step 1, we fitted the model on 620,552 autosomal array variants with minor allele frequency (MAF) ≥ 0.01,
minor allele count ≥ 100, missingness ≤ 10% and Hardy-Weinberg P ≥ 1 × 10⁻¹⁵ (PLINK 2.0 [3]; block size 1,000). In
step 2, we tested 14,877,647 imputed autosomal variants with MAF ≥ 0.001 and imputation INFO ≥ 0.8 in UK Biobank, with
an additive model and the leave-one-chromosome-out predictions from step 1. Positions are in GRCh37.

Genome-wide significance was P < 5 × 10⁻⁸. Study-wide significance was P < 1.45 × 10⁻¹¹ (5 × 10⁻⁸ / 3,456). This
Bonferroni threshold is conservative, because the latent variables are correlated. We assigned variants to
approximately independent linkage disequilibrium regions of European ancestry [4], and merged regions with lead
variants closer than 1 Mb into one locus.

### Limitations to state

- Height and heart rate were not covariates. Some signals can reflect body size or heart rate.
- The principal components were computed by UK Biobank on the whole cohort, not on this sample. They can miss
  fine-scale structure within Great Britain.
- BMI is heritable. Adjustment for it can bias the effect of variants that also affect BMI.
- REGENIE does not model the environment shared by relatives explicitly.
- We did not perform clumping or conditional analysis. One locus can contain several independent signals.
- The X chromosome was not analysed.

### References

1. Bycroft C, et al. The UK Biobank resource with deep phenotyping and genomic data. *Nature* 562, 203-209 (2018).
   doi:10.1038/s41586-018-0579-z
2. Mbatchou J, et al. Computationally efficient whole-genome regression for quantitative and binary traits.
   *Nat Genet* 53, 1097-1103 (2021). doi:10.1038/s41588-021-00870-7
3. Chang CC, et al. Second-generation PLINK: rising to the challenge of larger and richer datasets.
   *GigaScience* 4, 7 (2015). doi:10.1186/s13742-015-0047-8
4. Berisa T, Pickrell JK. Approximately independent linkage disequilibrium blocks in human populations.
   *Bioinformatics* 32, 283-285 (2016). doi:10.1093/bioinformatics/btv546

## 2. Sources

| Statement | Source |
|---|---|
| Filters and their order | `scripts/build_sample.py`, `scripts/add_bmi.py` |
| Counts to the age and centre filter | `metadata/sample_funnel_lv.tsv`, `metadata/sample_funnel_rv.tsv` |
| Counts of the last three filters, participants with relatives | `keep_wb.txt`, `keep_wb_bmi.txt`, `keep_step1.txt`, `sample_qc.tsv` in `data/` and `data/rv/` on CSF3 (counted 2026-12-30) |
| Final sample sizes, number of array and imputed variants | `README.md` |
| Volume-curve criterion | `upstream/volume_curve_qc.py` (RV threshold: `--esv_min_ml 4.4`) |
| Definition of field 22006 | [UK Biobank Showcase, field 22006](https://biobank.ndph.ox.ac.uk/ukb/field.cgi?id=22006) |
| BMI: weight (21002) / height (50)², or the imaging-day values (12143, 12144) if missing | `upstream/build_covariates_imaging.py` |
| Rank transform | `scripts/build_phenotypes.py` |
| Array variant filters | `scripts/prepare_array.sbatch` |
| REGENIE options | `scripts/step1.sbatch`, `scripts/step2.sbatch` |
| Loci | `scripts/annotate_loci.py` |

## 3. Missing

| Item | How to get it |
|---|---|
| Relatives within the analysed sample | UK Biobank kinship file. Field 22021 refers to the whole cohort |
| Application number | Author |
| Description of the models, images and meshes | Not covered here |
| Number of loci | After the hit extraction of the 12 batches |

**Sensitivity analysis without relatives (not done).** Field 22020 marks 62,946 (LV) and 62,852 (RV) participants of the final
samples as used by UK Biobank to compute the principal components. That set has no close relatives. The lead variants could be
tested again in it.
