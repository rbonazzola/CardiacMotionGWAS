# Rule for the static/dynamic index

Fixed on 2026-12-29, before the results of job 27116747 (betas of all the latents) were available.

1. Variant: the lead variant of each locus (lowest p over all the latents). It is the same for both types and all the models.
2. Per model and type: the largest |z| over its latents, with z = beta / SE. All the latents are used, with no p threshold.
3. Per type: the mean |z| of the 10 best models of that type (they can be different models for each type).
   Index = (static mean - dynamic mean) / sqrt(2). It is computed only if at least 10 models have p < 5e-8 at that variant, in
   either type.
4. S/D ratio = mean static z^2 / mean dynamic z^2, over the same 10 best models.
5. "Clear": |index| >= 1.96 and ratio >= 1.5 (or <= 1/1.5).
6. Control: repeat with the models that have the same number of latents of each type. Report the loci that change class.

Limits: the index orders loci; it is not a formal test. Taking the best of several latents raises both |z|: with no real effect, the
maximum of 8 to 16 latents is about 2. The lead variant can favour the type where it was chosen.
Using the 10 best models raises both means further, and the index compares the best that each type achieves, not the typical value.

Changes (all on 2026-12-29, before the complete results, requested by the user; the second was chosen after seeing the partial data,
p < 1e-5): minimum of 10 models; mean of the 10 best models instead of the median of all.
