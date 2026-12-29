# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import datetime
import pytz

from CardiacMotion.utils.run_helpers import Run, get_runs

# %%
REFERENCE_DATE = pytz.utc.localize(datetime.datetime(2024, 1, 1, 0, 0, 0))

runs_df = get_runs(only_finished=True)

# %%
runs_df.shape
