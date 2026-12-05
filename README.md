# ml-from-scratch

[![CI](https://github.com/abe1144/ml-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/abe1144/ml-from-scratch/actions/workflows/ci.yml)

Classic machine learning models implemented from scratch in NumPy, to understand
what happens inside the libraries.

**How it's tested.** NumPy is the only runtime dependency. scikit-learn is used
only in the tests, as an oracle: every model is checked on a small
hand-checkable dataset, compared against the matching scikit-learn estimator
with a justified tolerance, and tested for edge cases and bad input.

## Models

| Model | Description | Source | Notes | Plot |
| --- | --- | --- | --- | --- |
| *(first row arrives with Lesson 1: linear regression)* | | | | |

## Utilities

| Module | What it has | Notes |
| --- | --- | --- |
| [`utils/metrics.py`](src/mlfs/utils/metrics.py) | `mean_squared_error`, `accuracy` with input validation | [Lesson 0](docs/lessons/00-setup-and-numpy.md) |

## Run it

```sh
uv sync
uv run pytest
```
