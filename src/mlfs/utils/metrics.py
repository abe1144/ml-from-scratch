import numpy as np


def _check_inputs(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if not np.issubdtype(y_true.dtype, np.number) or not np.issubdtype(
        y_pred.dtype, np.number
    ):
        raise TypeError("The data type of the input vectors do not belong to nums")

    # empty input
    if len(y_pred) == 0 or len(y_true) == 0:
        raise ValueError("One or more input vectors are empty")

    if np.isnan(y_true).any() or np.isnan(y_pred).any():
        raise ValueError("Input data is not a number")

    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"y_true shape: {y_true.shape} does not match y_pred shape: {y_pred.shape}"
        )

    y_true = y_true.reshape(-1, 1)
    y_pred = y_pred.reshape(-1, 1)

    return y_true, y_pred


def mean_squared_error(y_true, y_pred) -> float:

    # call the check helper
    y_true, y_pred = _check_inputs(y_true, y_pred)

    diff = y_true - y_pred
    mse = np.mean(diff**2)
    return float(mse)


def accuracy(y_true, y_pred) -> float:

    # call the check helper
    y_true, y_pred = _check_inputs(y_true, y_pred)

    accuracy = np.mean(y_true == y_pred)

    return float(accuracy)
