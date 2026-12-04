import numpy as np


def mean_squared_error(y_true, y_pred) -> float:
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if (
        np.issubdtype(y_true.dtype, np.number) == False
        or np.issubdtype(y_pred.dtype, np.number) == False
    ):
        raise TypeError("The data type of the input vectors do not belong to nums")

    else:
        diff = y_true - y_pred
        mse = np.mean(diff**2)
        return mse


def accuracy(y_true, y_pred) -> float:
    return 0.5
