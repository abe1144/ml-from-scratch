"""
Regression and classification metrics, implemented in NumPy

Formulas:
    MSE = (1/n) * Σ_i (y_i − ŷ_i)²          -> scalar
    accuracy = (1/n) * Σ_i 1[y_i == ŷ_i]    -> scalar in [0, 1]

Input Rules: Both y_true and y_pred should be the same length either: (n,) or (n,1),
both containing numeric elements (no bool) as defined in np.number,
no NaN, and not empty.
"""

import numpy as np


def _check_inputs(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if not np.issubdtype(y_true.dtype, np.number) or not np.issubdtype(
        y_pred.dtype, np.number
    ):
        raise TypeError("One or more data elements contains non-numeric inputs")

    if y_pred.size == 0 or y_true.size == 0:
        raise ValueError("One or more input vectors are empty")

    for name, a in (("y_true", y_true), ("y_pred", y_pred)):
        if not (a.ndim == 1 or (a.ndim == 2 and a.shape[1] == 1)):
            raise ValueError(f"{name} has more than 1 column or is a scalar")

    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("One or more data elements contains non-valid inputs")

    if y_true.size != y_pred.size:
        raise ValueError(f"y_true has {y_true.size} values, y_pred has {y_pred.size}")

    y_true = y_true.reshape(-1, 1)
    y_pred = y_pred.reshape(-1, 1)

    return y_true, y_pred


def mean_squared_error(y_true, y_pred) -> float:
    y_true, y_pred = _check_inputs(y_true, y_pred)
    diff = y_true - y_pred
    mse = np.mean(diff**2)
    return float(mse)


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = _check_inputs(y_true, y_pred)
    accuracy_score = np.mean(y_true == y_pred)
    return float(accuracy_score)
