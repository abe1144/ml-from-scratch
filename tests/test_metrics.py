import numpy as np
import pytest
from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error as mse

from mlfs.utils.metrics import accuracy, mean_squared_error


def test_mse_hand_checkable():
    mse_expected = 1.25 / 3
    mse_actual = mean_squared_error([3, 5, 7], [[2.5], [5], [8]])
    np.testing.assert_allclose(mse_actual, mse_expected)


def test_accuracy_checkable():
    accuracy_expected = 2 / 3
    accuracy_actual = accuracy([1, 0, 1], [1, 0, 0])
    np.testing.assert_allclose(accuracy_expected, accuracy_actual)


def test_mse_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.random(size=100)
    y_pred = rng.random(size=100)
    mse_expected = mse(y_true, y_pred)
    mse_actual = mean_squared_error(y_true, y_pred)
    np.testing.assert_allclose(mse_expected, mse_actual)


def test_accuracy_matches_sklearn():
    rng = np.random.default_rng(42)
    y_true = rng.integers(3, size=100)
    y_pred = rng.integers(3, size=100)
    accuracy_expected = accuracy_score(y_true, y_pred)
    accuracy_actual = accuracy(y_true, y_pred)
    np.testing.assert_allclose(accuracy_expected, accuracy_actual)


@pytest.mark.parametrize("func", [mean_squared_error, accuracy])
def test_length_mismatch(func):
    rng = np.random.default_rng(0)
    y_true = rng.random(size=3)
    y_pred = rng.random(size=4)
    with pytest.raises(ValueError):
        func(y_true, y_pred)
