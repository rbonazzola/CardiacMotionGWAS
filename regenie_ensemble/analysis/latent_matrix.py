#!/usr/bin/env python3
"""Correlation between latents, before and after regressing out the GWAS covariates.
Reads the output of scripts/stream_latents.sh from stdin and saves only latent-level results:
  latent_correlation_raw_<tag>.tsv.gz, latent_correlation_adjusted_<tag>.tsv.gz, latent_r2_covariates_<tag>.tsv
Usage: ssh <cluster> 'bash -s' -- data lv_b01 lv_b02 < scripts/stream_latents.sh | latent_matrix.py <out dir> <tag>"""
import os, sys
import numpy as np, pandas as pd


def residuals(y, c):
    """Residuals of the columns of y on c plus an intercept, and the R2 of each column."""
    c = c[:, c.std(0) > 0]; c = (c - c.mean(0)) / c.std(0); y = y - y.mean(0)
    e = y - c @ np.linalg.lstsq(c, y, rcond=None)[0]
    return e, 1 - e.var(0) / y.var(0)


def main(out, tag):
    d = pd.read_csv(sys.stdin.buffer, sep='\t', compression='gzip', dtype=np.float32, na_values=['NA'])
    cov = [c for c in d if c.startswith('cov_')]; lat = [c for c in d if not c.startswith('cov_')]
    assert cov and lat and all('_zc' in c or '_zs' in c for c in lat), 'unexpected columns'
    keep = d[cov].notna().all(axis=1); print(len(d), 'rows,', keep.sum(), 'in the GWAS sample,', len(cov), 'covariates,', len(lat), 'latents')
    d = d[keep]; assert d[lat].notna().all().all(), 'missing latent values'
    y = d[lat].to_numpy(np.float64); e, r2 = residuals(y, d[cov].to_numpy(np.float64))
    for name, x in (('raw', y), ('adjusted', e)):
        path = f'{out}/latent_correlation_{name}_{tag}.tsv.gz'; tmp = path.replace('.tsv.gz', '.tmp.tsv.gz')
        pd.DataFrame(np.corrcoef(x.T), index=lat, columns=lat).to_csv(tmp, sep='\t', float_format='%.5f'); os.replace(tmp, path)
    pd.DataFrame({'latent': lat, 'r2_covariates': r2}).to_csv(f'{out}/latent_r2_covariates_{tag}.tsv', sep='\t', index=False, float_format='%.5f')


if __name__ == '__main__':
    main(*sys.argv[1:3])
