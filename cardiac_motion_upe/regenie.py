"""Results of the REGENIE GWAS of the ensemble latents (see regenie_ensemble/README.md).

Counts in how many runs each locus appears, filters runs by hyperparameter or by reconstruction error, and writes
the LaTeX table of loci. It needs only pandas: no MLflow, no gwas_pipeline and no network, except in
fetch_candidate_genes().

    from cardiac_motion_upe.regenie import RegenieEnsembleResults
    r = RegenieEnsembleResults("results", "loci_annotated.tsv")
    r.filter_runs("static_representative == 'temporal_mean' and w_kl == 0").loci_table()
    r.keep_top_n_per_chamber(20).to_latex("loci.tex", strict=True)
"""
import copy
import os

import numpy as np
import pandas as pd

RUN_INFO = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "regenie_ensemble", "metadata", "run_info.tsv")
GENES_URL = "https://docs.google.com/spreadsheet/ccc?key=1XvVDFZSvcWWyVaLaQuTpglOqrCGB6Kdf6c78JJxymYw&output=csv"
GW = 5e-8
N_LATENTS = 3456  # all the latents tested; the strict threshold does not change when runs are filtered


def fetch_candidate_genes(source=GENES_URL):
    """Curated candidate gene per LD region, from the shared spreadsheet or from a CSV copy of it.
    Rows marked as duplicated, and rows with a region name in place of a gene, are left out. A "*" in a name is kept."""
    df = pd.read_csv(source)
    df = df[df["duplicated"].isna()].dropna(subset=["candidate_gene"])
    return df[~df["candidate_gene"].str.fullmatch(r"chr\w+_\d+")].set_index("region")["candidate_gene"]


def pvalue_tex(log10p, digits=1):
    """-log10(p) as LaTeX. It works from the logarithm, so it is also correct for p < 1e-308."""
    exponent = int(np.floor(-log10p))
    mantissa = round(10 ** (-log10p - exponent), digits)
    if mantissa >= 10:
        mantissa, exponent = 1.0, exponent + 1
    return f"${mantissa:.{digits}f} \\times 10^{{{exponent}}}$"


def _tex(text):
    return str(text).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


class RegenieEnsembleResults:
    """
    results_dir : folder with gws_lead_per_phenotype_locus.tsv and phenotype_summary.tsv (collect_hits.py).
    loci_file   : loci annotated by annotate_loci.py. Its "regions" column says which LD regions form one locus.
    run_info    : one row per run with hyperparameters and metrics (collect_run_info.py).

    signals : one row per phenotype and LD region with p < 5e-8.
    runs    : the runs in the results, after the filters.
    """

    def __init__(self, results_dir, loci_file, run_info=RUN_INFO):
        self.annotation = pd.read_csv(loci_file, sep="\t")
        self.annotation.index.name = "locus_id"
        locus_of = self.annotation["regions"].str.split(",").explode()
        locus_of = pd.Series(locus_of.index, index=locus_of.values)

        self.signals = pd.read_csv(f"{results_dir}/gws_lead_per_phenotype_locus.tsv", sep="\t")
        self.signals["locus_id"] = self.signals["locus"].map(locus_of)
        missing = self.signals.loc[self.signals["locus_id"].isna(), "locus"].unique()
        if len(missing):
            raise ValueError(f"{len(missing)} LD regions are not in {loci_file} (for example {missing[0]}). Are both files from the same results?")

        # A run without any signal must still count in the total, so the list comes from the phenotypes, not from the signals.
        tested = pd.read_csv(f"{results_dir}/phenotype_summary.tsv", sep="\t")["phenotype"].str.rsplit("_", n=1).str[0].unique()
        info = pd.read_csv(run_info, sep="\t").set_index("run", verify_integrity=True)
        unknown = set(tested) - set(info.index)
        if unknown:
            raise ValueError(f"{len(unknown)} runs are not in {run_info} (for example {sorted(unknown)[0]}).")
        self.runs = info.loc[sorted(tested)]

    def _keep(self, runs):
        new = copy.copy(self)
        new.runs = runs
        new.signals = self.signals[self.signals["run"].isin(runs.index)]
        return new

    def filter_runs(self, query):
        """New object with the runs that match a pandas query on `runs`."""
        return self._keep(self.runs.query(query))

    def keep_top_n_per_chamber(self, n, metric="test_recon_loss_s"):
        """New object with the n runs of each chamber with the LOWEST value of the metric (reconstruction error).
        The test metrics come from the saved model; the val metrics come from the last epoch, before it was restored."""
        return self._keep(self.runs.sort_values(metric).groupby("chamber").head(n).sort_index())

    def count_runs(self, by=("chamber", "static_representative", "w_kl")):
        return self.runs.groupby(list(by)).size().rename("n_runs").reset_index()

    def loci_table(self, by=("chamber", "kind"), p_threshold=GW, strict=False, min_runs=1, candidate_genes=None):
        """
        One row per locus: its best variant in these runs, and the number of runs with a signal.

        by              : columns of `signals` or `runs` that split the count, e.g. ("kind", "w_kl").
        strict          : only loci with p < 5e-8 / 3456 in these runs.
        candidate_genes : output of fetch_candidate_genes(); without it, "gene" is the gene with the nearest TSS.
        """
        if p_threshold > GW:
            raise ValueError("The input has only signals with p < 5e-8.")
        by = list(by)
        extra = [c for c in by if c not in self.signals.columns]
        s = self.signals.join(self.runs[extra], on="run") if extra else self.signals
        s = s[s["log10p"] > -np.log10(p_threshold)]

        best = s.sort_values("log10p", ascending=False).drop_duplicates("locus_id").set_index("locus_id")
        t = best[["chr", "pos", "rsid", "allele0", "allele1", "a1freq", "beta", "se", "log10p", "phenotype"]]
        t = t.join(self.annotation[["regions", "nearest_gene", "nearest_tss_gene"]])
        t["gene"] = t["nearest_tss_gene"]
        if candidate_genes is not None:
            names = t["regions"].map(lambda x: ", ".join(dict.fromkeys(candidate_genes[r] for r in x.split(",") if r in candidate_genes.index)))
            t["gene"] = names.where(names != "", t["gene"])
        t["n_runs"] = s.groupby("locus_id")["run"].nunique()
        if by:
            counts = s.groupby(["locus_id", *by])["run"].nunique().unstack(by, fill_value=0).sort_index(axis=1)
            counts.columns = ["n_runs_" + "_".join(map(str, c if isinstance(c, tuple) else (c,))) for c in counts.columns]
            t = t.join(counts)
        t = t[t["n_runs"] >= min_runs]
        if strict:
            t = t[t["log10p"] > -np.log10(GW / N_LATENTS)]
        return t.sort_values(["n_runs", "log10p"], ascending=False)

    def to_latex(self, tex_file=None, caption="Loci associated with the cardiac motion latents.", label="table:gwas_loci", **kwargs):
        """LaTeX table of loci_table(**kwargs). It needs the packages booktabs, graphicx and adjustbox.
        The effect allele (EA) is allele1 of REGENIE. Effects are in SD of the latent, x100; their sign is arbitrary between runs."""
        t = self.loci_table(**kwargs)
        if t.empty:
            raise ValueError("No loci left after the filters.")
        out = pd.DataFrame({
            "chr.": t["chr"], "position": t["pos"], "gene": [rf"\textit{{{_tex(g)}}}" for g in t["gene"]], "variant": t["rsid"].map(_tex),
            "NEA": t["allele0"], "EA": t["allele1"], r"EAF (\%)": (100 * t["a1freq"]).map("{:.1f}".format),
            r"$\hat{\beta} \pm \mathrm{se}$ ($\times 100$)": [f"${100 * b:.2f} \\pm {100 * s:.2f}$" for b, s in zip(t["beta"], t["se"])],
            r"min. $p$": t["log10p"].map(pvalue_tex), "runs": t["n_runs"]})
        for c in t.columns[t.columns.str.startswith("n_runs_")]:
            out[_tex(c[len("n_runs_"):].replace("_", " ").replace("lv", "LV").replace("rv", "RV"))] = t[c]
        body = out.to_latex(escape=False, index=False, column_format="rrll" + "l" * 2 + "r" * (out.shape[1] - 6)).strip()
        code = "\n".join([r"\begin{table*}", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
                          r"\begin{adjustbox}{max width=\textwidth}", body, r"\end{adjustbox}", r"\end{table*}", ""])
        if tex_file is not None:
            with open(tex_file, "w") as f:
                f.write(code)
        return code
