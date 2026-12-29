#!/usr/bin/env python3
"""
Segmentation quality from the plausibility of each subject's volume-time curve (the output of
scripts/compute_lv_volumes.py: one row per subject, vol_frame01..vol_frameNN over one cardiac cycle).

The metrics are invariant to time warping, because the 50 frames span one RR interval and heart rate
legitimately changes the systole/diastole ratio (a population-shape model such as fPCA flags long
diastasis, i.e. low heart rate, as abnormal and would bias a GWAS). All are relative to the stroke
volume SV = max - min:
  tv_excess: circular total variation / (2 SV) - 1. A single-dip cycle goes down SV and up SV, so 0;
             noise, single-frame glitches and double cycles (~1) raise it.
  spike:     largest deviation of a frame from the circular 3-frame median, / SV.
  edge:      volume around the cycle boundary (frames 1-2 and N-1..N) above the minimum, / SV; ~1 if the
             cycle starts and ends near end diastole, low for phase-shifted or inverted curves.

Thresholds were picked by inspecting curves at each quantile on the LV table of 2026-09-26 (see
LOGBOOK.md). Smooth curves with low EF looked genuine, so EF only sets a flag, not an exclusion.

Usage (from the repo root):
    python scripts/volume_curve_qc.py --volumes data/lv_volumes_left_ventricle.csv \
        --output data/volume_qc_left_ventricle.csv
"""
import argparse
import logging

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

logger = logging.getLogger("volume_curve_qc")

THRESHOLDS = {"tv_excess": 0.3, "spike": 0.15, "edge": 0.7, "esv_ml": 10.0, "ef_low": 0.3}


def curve_metrics(volumes: np.ndarray) -> pd.DataFrame:
    '''
    volumes: (N, T) volume of every frame of one cycle -> tv_excess, spike, edge per subject.
    '''
    sv = volumes.max(axis=1) - volumes.min(axis=1)
    tv = np.abs(np.diff(volumes, axis=1, append=volumes[:, :1])).sum(axis=1)
    spike = np.abs(volumes - median_filter(volumes, size=(1, 3), mode="wrap")).max(axis=1)
    boundary = (volumes[:, :2].mean(axis=1) + volumes[:, -2:].mean(axis=1)) / 2
    return pd.DataFrame({
        "tv_excess": tv / (2 * sv) - 1,
        "spike": spike / sv,
        "edge": (boundary - volumes.min(axis=1)) / sv,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--volumes", required=True, help="volume table from compute_lv_volumes.py (.csv or .parquet)")
    parser.add_argument("--output", required=True, help="QC table (.csv or .parquet)")
    parser.add_argument("--esv_min_ml", type=float, default=THRESHOLDS["esv_ml"],
                        help="collapsed-cavity threshold; the RV closed-surface volumes are ~1/3 of true RV volumes, "
                             "so use ~4.4 ml there (0.2 x median ESV, as 10 ml is for the LV)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    table = pd.read_parquet(args.volumes) if args.volumes.endswith(".parquet") else pd.read_csv(args.volumes)
    volumes = table.filter(like="vol_frame").to_numpy()
    qc = pd.concat([table[["subject_id", "edv_ml", "esv_ml", "ef", "es_frame"]], curve_metrics(volumes)], axis=1)

    qc["flag_noisy"] = qc.tv_excess > THRESHOLDS["tv_excess"]
    qc["flag_spike"] = qc.spike > THRESHOLDS["spike"]
    qc["flag_phase"] = qc.edge < THRESHOLDS["edge"]
    qc["flag_collapsed"] = qc.esv_ml < args.esv_min_ml
    qc["plausible"] = ~qc[["flag_noisy", "flag_spike", "flag_phase", "flag_collapsed"]].any(axis=1)
    qc["flag_low_ef"] = qc.ef < THRESHOLDS["ef_low"]  # informative only

    (qc.to_parquet if args.output.endswith(".parquet") else qc.to_csv)(args.output, index=False)
    n = len(qc)
    for col in [c for c in qc if c.startswith("flag_")]:
        logger.info("%-15s %6d (%.2f%%)", col, qc[col].sum(), 100 * qc[col].mean())
    logger.info("Wrote %s | plausible %d / %d (%.2f%% excluded)", args.output, qc.plausible.sum(), n,
                100 * (1 - qc.plausible.mean()))


if __name__ == "__main__":
    main()
