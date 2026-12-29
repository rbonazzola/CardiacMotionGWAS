import os, sys

# The older modules import each other without the package name.
sys.path.append(PKG_DIR := os.path.dirname(os.path.realpath(__file__)))

BASE_DIR = os.path.dirname(PKG_DIR)

GWAS_RESULTS_DIR = os.getenv("GWAS_RESULTS_DIR", os.path.join(BASE_DIR, "results/gwas"))

# These names load on first use: ensemble_helpers reads MLflow and a spreadsheet when it is imported,
# and cardiac_motion_upe.regenie needs neither.
_LAZY = {"EnsembleGWASResults": "ensemble_helpers", "fetch_loci_mapping": "loci_helpers"}


def __getattr__(name):
    if name not in _LAZY:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    if name == "EnsembleGWASResults":
        assert os.path.exists(GWAS_RESULTS_DIR), f"{GWAS_RESULTS_DIR=} does not exist. You can set an environment variable with this name containing the correct path."

    from importlib import import_module
    return getattr(import_module(_LAZY[name]), name)
