import sys

import pandas as pd
import pytest

from cardiac_motion_upe.regenie import RegenieEnsembleResults, pvalue_tex


@pytest.fixture
def results(tmp_path):
    runs = ["lv_a", "lv_b", "lv_c", "rv_d"]
    pd.DataFrame({"phenotype": [f"{r}_{z}" for r in runs for z in ("zc01", "zs02")]}).to_csv(tmp_path / "phenotype_summary.tsv", sep="\t", index=False)
    # Locus 0 joins two LD regions. lv_a has a signal in both and must count once. lv_c has no signal at all.
    rows = [("lv_a", "zc01", "static", "chr1_1", 10, 20.0), ("lv_a", "zc02", "static", "chr1_2", 20, 9.0), ("lv_b", "zs01", "dynamic", "chr1_2", 20, 30.0),
            ("rv_d", "zs01", "dynamic", "chr1_1", 10, 8.0), ("lv_b", "zc01", "static", "chr2_1", 5, 7.5)]
    s = pd.DataFrame(rows, columns=["run", "z", "kind", "locus", "pos", "log10p"])
    s = s.assign(phenotype=s.run + "_" + s.z, chamber=s.run.str[:2], chr=1, rsid="rs" + s.pos.astype(str), allele0="A", allele1="G", a1freq=.25, beta=-.05, se=.005)
    s.to_csv(tmp_path / "gws_lead_per_phenotype_locus.tsv", sep="\t", index=False)
    pd.DataFrame({"regions": ["chr1_1,chr1_2", "chr2_1"], "nearest_gene": ["G1", "G2"], "nearest_tss_gene": ["T1", "T2"]}).to_csv(tmp_path / "loci.tsv", sep="\t", index=False)
    pd.DataFrame({"run": runs, "chamber": ["lv", "lv", "lv", "rv"], "w_kl": [0, 1, 1, 0], "test_recon_loss_s": [3., 2., 1., 9.]}).to_csv(tmp_path / "info.tsv", sep="\t", index=False)
    return RegenieEnsembleResults(tmp_path, tmp_path / "loci.tsv", tmp_path / "info.tsv")


def test_counts_each_run_once_per_locus(results):
    t = results.loci_table()
    assert t["n_runs"].tolist() == [3, 1]
    assert t.loc[0, ["n_runs_lv_static", "n_runs_lv_dynamic", "n_runs_rv_dynamic"]].tolist() == [1, 1, 1]
    assert t.loc[0, "phenotype"] == "lv_b_zs01"


def test_filters_return_new_objects_and_update_the_lead(results):
    f = results.filter_runs("w_kl == 0")
    assert f.loci_table().loc[0, "phenotype"] == "lv_a_zc01"
    assert len(results.runs) == 4 and len(results.loci_table()) == 2


def test_top_n_takes_the_lowest_error_not_the_first_rows(results):
    assert results.keep_top_n_per_chamber(1).runs.index.tolist() == ["lv_c", "rv_d"]


def test_count_by_hyperparameter_and_strict(results):
    assert results.loci_table(by=["w_kl"]).loc[0, ["n_runs_0", "n_runs_1"]].tolist() == [2, 1]
    assert results.loci_table(by=[], strict=True).index.tolist() == [0]


def test_candidate_genes_fall_back_to_the_nearest_tss(results):
    t = results.loci_table(candidate_genes=pd.Series({"chr1_2": "CURATED"}))
    assert t["gene"].to_dict() == {0: "CURATED", 1: "T2"}


def test_latex(results, tmp_path):
    code = results.to_latex(tmp_path / "t.tex")
    assert (tmp_path / "t.tex").read_text() == code
    assert r"$-5.00 \pm 0.50$" in code and r"\textit{T1}" in code
    with pytest.raises(ValueError):
        results.filter_runs("run == 'lv_c'").to_latex()


@pytest.mark.parametrize("x, tex", [(20.0, r"$1.0 \times 10^{-20}$"), (7.5, r"$3.2 \times 10^{-8}$"), (9.0001, r"$1.0 \times 10^{-9}$"), (400.5, r"$3.2 \times 10^{-401}$")])
def test_pvalue(x, tex):
    assert pvalue_tex(x) == tex


def test_import_does_not_load_the_old_code():
    assert "ensemble_helpers" not in sys.modules and "mlflow" not in sys.modules
