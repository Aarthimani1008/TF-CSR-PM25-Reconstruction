# TF-CSR Stage 1 — Core implementation

This folder contains a first-stage Python implementation of the core workflow described in the paper **“TF-CSR: Reliability-Guided Spatiotemporal Reconstruction of Missing PM₂.₅ Observations in a Multi-Station Monitoring Network.”**

## Included

- Hourly station-panel construction and basic data audit.
- Station-wise missingness and contiguous missing-block summaries.
- Temporal linear-interpolation and spatial IDW candidate functions.
- Feature construction using the feature groups listed in the paper.
- Two independently fitted `HistGradientBoostingRegressor` candidate-error models.
- Predicted-error selection and single-candidate fallback.
- MAE/RMSE calculation.

## Important reproducibility note

This is a **Stage 1 core-code package**, not yet a verified reproduction of the paper's reported metrics. The previously inspected research notebook contains RG-ASR and other adaptive/hybrid experiments in its later April 2025 cells; those are not substituted for TF-CSR. The paper's final TF-CSR candidate-error workflow must be run against the original prepared candidate-level training and evaluation tables to verify the reported results.

The paper specifies the target for each candidate-error model as `log(1 + absolute_error)` and specifies these model parameters: learning rate 0.03, 150 iterations, maximum leaf nodes 7, minimum samples per leaf 20, L2 regularisation 5.0 and random state 20261111.

## Expected canonical columns

The panel builder accepts input columns named `station`, `timestamp`, and `pm25` by default. Candidate-level model training expects:

- `actual`
- `temporal_prediction`
- `spatial_prediction`
- `timestamp`
- `gap_duration`
- `gap_position`
- `relative_gap_position`
- `available_neighbour_count`
- `neighbour_mean`
- `neighbour_std`

The implementation derives hour-of-day, day-of-month and absolute temporal–spatial disagreement. Confirm the exact source-column mapping and feature construction against the final experiment-generation code before claiming exact reproduction.

## Install

```bash
python -m pip install -r requirements.txt
```

## Import

Run from the project root with `PYTHONPATH=src`, or install the package in editable mode after adding packaging metadata:

```python
from tf_csr.candidate_error_models import CandidateErrorModels
from tf_csr.reconstruction import reconstruct
```

## Not included yet

The next stage should add the paper's exact 18 masking scenarios, fixed 10/5/7 station partition, experiment runner, result exports, and figure-generation scripts. Raw OpenAQ data are not included; check the dataset's redistribution terms before publishing data.
