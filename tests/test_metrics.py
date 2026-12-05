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
    np.testing.assert_allclose(accuracy_actual, accuracy_expected)


def test_mse_matches_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=100)
    y_pred = rng.normal(size=100)
    mse_expected = mse(y_true, y_pred)
    mse_actual = mean_squared_error(y_true, y_pred)
    np.testing.assert_allclose(mse_actual, mse_expected)


def test_accuracy_matches_sklearn():
    rng = np.random.default_rng(42)
    y_true = rng.integers(3, size=100)
    y_pred = rng.integers(3, size=100)
    accuracy_expected = accuracy_score(y_true, y_pred)
    accuracy_actual = accuracy(y_true, y_pred)
    np.testing.assert_allclose(accuracy_actual, accuracy_expected, rtol=1e-12)


@pytest.mark.parametrize("func", [mean_squared_error, accuracy])
def test_length_mismatch(func):
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=3)
    y_pred = rng.normal(size=4)
    with pytest.raises(ValueError, match="values"):
        func(y_true, y_pred)


@pytest.mark.parametrize("func", [mean_squared_error, accuracy])
def test_empty_input(func):
    y_true = []
    y_pred = []
    with pytest.raises(ValueError, match="empty"):
        func(y_true, y_pred)


@pytest.mark.parametrize("func", [mean_squared_error, accuracy])
def test_non_numeric_labels(func):
    y_true = ["a", "b", "c"]
    y_pred = ["a", "b", "c"]
    with pytest.raises(TypeError, match="non-numeric inputs"):
        func(y_true, y_pred)


@pytest.mark.parametrize("func", [mean_squared_error, accuracy])
def test_nan(func):
    y_true = [1.0, np.nan]
    y_pred = [1.0, 2.0]
    with pytest.raises(ValueError, match="non-valid inputs"):
        func(y_true, y_pred)


@pytest.mark.parametrize("func", [mean_squared_error, accuracy])
def test_bool(func):
    y_true = [False, True, True]
    y_pred = [False, False, False]
    with pytest.raises(TypeError, match="non-numeric inputs"):
        func(y_true, y_pred)


@pytest.mark.parametrize("func", [mean_squared_error, accuracy])
def test_ndim(func):
    y_true = np.array([[1, 1], [2, 2]])
    y_pred = np.array([1, 1, 1, 1])
    with pytest.raises(ValueError, match="1 column"):
        func(y_true, y_pred)
