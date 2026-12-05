# Lesson 0: Setup and NumPy refresher

## Why

Every later lesson needs three things to already work: a package you can
import (`import mlfs`), a test runner that compares your code to scikit-learn,
and CI that proves it on every push. The NumPy half is the real foundation:
every model in this repo is a few lines of broadcasting, `@` and `axis=`
arguments, and most from-scratch bugs are shape bugs. You have used
`sklearn.metrics.mean_squared_error` and `accuracy_score` hundreds of times;
this lesson you write them, because lesson 1 needs MSE as its loss.

## The repo skeleton

| Piece | What it is for |
| --- | --- |
| `pyproject.toml` | Project metadata, the one runtime dependency (NumPy), dev tools, ruff and pytest settings. |
| `src/mlfs/` | The package. The `src/` layout means tests can only import the *installed* package, the way a user would, not whatever file happens to sit next to them. |
| `uv.lock` | Exact versions of every dependency, so CI and your laptop run the same thing. Commit it. |
| `tests/` | One test file per module. |
| `.github/workflows/ci.yml` | ruff + pytest on every push. |

## The maths

Shapes: `y_true`, `y_pred` are both `(n,)`.

**Mean squared error**

    MSE = (1/n) * Σ_i (y_i − ŷ_i)²          -> scalar

**Accuracy**

    accuracy = (1/n) * Σ_i 1[y_i == ŷ_i]    -> scalar in [0, 1]

## NumPy refresher checklist

- [x] Shapes: `(n,)` vs `(n, 1)` vs `(1, n)`, and what `reshape(-1, 1)` does
- [x] Broadcasting rules (align shapes from the right; 1s stretch)
- [x] The `(n,) - (n, 1)` trap
- [ ] `axis=0` vs `axis=1` in `sum` / `mean` (moved to Lesson 1)
- [ ] `@` vs `*` (moved to Lesson 1)
- [x] Vectorize instead of a Python loop (`arr.any()`, not `any(arr)`)

## Worked example

`playground/shapes.py`: `y_true = [3, 5, 7]` with shape `(3,)`,
`y_pred = [[2.5], [5], [8]]` with shape `(3, 1)`.

- True MSE by hand: (0.25 + 0 + 1) / 3 = **0.417**.
- `y_true - y_pred` broadcasts `(3,)` -> `(1, 3)` against `(3, 1)` -> **`(3, 3)`**,
  where `diff[i, j] = y_true[j] - y_pred[i]`. Only the diagonal holds real errors.
- `np.mean(diff ** 2)` averages all 9 values: **7.75**, with no error raised.
- sklearn treats 1-D input as a column `(n, 1)`, so it gets 0.417.

## Plan (Abraham writes this)

- Public API (function names, arguments, return types):
  - mean_squared_error(y_true, y_pred) -> float
    - y_true: array of shape (n,), the real values from the data
    - y_pred: array of shape (n,), the predictions from the model
    - returns: the average of (y_true - y_pred)^2, as a python float
  - accuracy(y_true, y_pred) -> float (value between 0 and 1)
    - y_true: array of shape (n,), the real values from the data
    - y_pred: array of shape (n,), the predictions from the model
    - returns: the fraction of 1*(y_pred = y_true) (where the true labels match the predicted output) over the total sample. 
- Shapes at each step:
  - mean_squared_error:
    - y_true, y_pred: [3, 5, 7], [2.5, 5, 8] both (n,)
    - y_true - y_pred: [0.5, 0, -1] (n,)
    - squared: [0.25, 0, 1] (n,)
    - mean: 0.417 ()
  -accuracy:
    - y_true, y_pred: [1, 0, 1], [1, 0, 0] both (n,)
    - y_true == y_pred: [1, 1, 0], dtype: bool (n,)
    - mean: 0.67 ()

- Input validation (what should raise, and which error?):
  - should check if the data type is numeric otherwise raise an error includes NaN. This check is only after the data has been encoded with numerical representation. For categorical variables, categories need to be encoded somehow. TypeError -> input data should be numeric (float, int).
  - for vector inputs that are defined (n,) make it (n, 1) it should convert it before commencing operations. If doing operations between two vectors or matrices make sure the dimensionalities complies for operations
  - different lengths should inform the user that the shape of the vectors don't match -> value error shapes don't match
  - check types (if lists, convert to np array np.asarray()) and ensure that empty arrays such as np.array([]) does not occur as it throws a nan and you cannot do other operations such as np.mean() Raise ValueError -> Not a Number, ValueError -> Empty array. 

- Tests I will write (hand-checkable, oracle, edge cases):
  - Hand-checkable:
    - MSE: MSE function equals to worked examples (see above)
    - Accuracy: Same as MSE
    - the function for these metrics should output the same as worked examples above. Can add additional test cases to check
    - mse([3,5,7], [[2.5], [5], [8]]) = 0.417
    - accuracy([1, 0, 1], [1, 0, 0]) = 0.667
  - Oracle
    - check MSE function against MSE from sklearn.metrics 
    - Same as accuracy
    - results can deviate by a certain tolerance 1e-7 for mse accuracy tolerance for 1e-12 (accuracy should be near equal)
    - mse( ... ) == sklearn.metrics.mean_square_error( ... ) (where .... is the same input vectors see ex above)
    - test with larger values e.g 100 random values rather than a simple worked example
    - accuracy( ... ) == sklearn.metrics.accuracy_score( ... ) (again ... has the same input vectors)
  - Edge cases:
    - Check data struct type -> Assert to np.array dtype, ensure np.array length > 0
    - y_true length 3, y_pred length 4 -> raise ValueError "shape mismatch"
    - [] -> raises ValueError
    - ["a", "b", "c"] -> raises TypeError (NaN)
    - \[1.0, np.nan\] -> raises ValueError

## Gotchas

- **`(n,)` is not `(1, n)`.** A 1-D array has no rows or columns. Check `.ndim`.
- **Silent broadcasting.** `(n,) - (n, 1)` gives `(n, n)`, not an error. The loss
  looks plausible and is wrong. Guard against it with a shape check or a test.
- **Run with `uv run`.** Plain `python` is the system Python without NumPy.:w


## Build steps for `metrics.py` (from the plan)

Input checks, shared by both functions (a private `_` helper):
1. `np.asarray` both inputs (lists allowed).
2. Numeric dtype, else `TypeError`. Check what `np.issubdtype(..., np.number)`
   says about **bool** arrays before trusting it.
3. Empty, else `ValueError`.
4. NaN, else `ValueError`. (Order: dtype check before `np.isnan`. Why?)
5. `reshape(-1, 1)` so `(n,)` and `(n, 1)` agree.
6. `.shape[0]` must match, else `ValueError` with both shapes in the message.

Maths:
7. MSE: mean of squared differences. Accuracy: mean of `==`.
8. Return `float(...)`.

Tidy:
9. Shared helper for steps 1-6.
10. Module docstring with the formulas and shapes.
- **`.any()` asks about values, not dtype.** `np.array([3, 5, 7]).any()` is True
  (some element is non-zero). Use `np.issubdtype(arr.dtype, ...)` for types.
- **bool is not `np.number`.** NumPy's dtype tree has bool on its own branch.
- **`any(arr)` vs `arr.any()`.** The built-in is a Python loop and breaks on 2-D
  arrays; the method is vectorized.
- **`if arr:` on a multi-element array** raises "truth value is ambiguous". Use
  `.any()` or `.all()`.
- **`ndim` counts dimensions, not their size.** `(5, 1)` and `(5, 2)` are both 2-D.
  Single column = `ndim == 1 or (ndim == 2 and shape[1] == 1)`.
- **Short-circuit.** `and` stops at the first False, `or` at the first True, so
  `ndim == 2 and shape[1] == 1` never indexes a 1-D shape.
- **Write the valid condition, then `not` it.** Flipping each `==` to `!=` by hand
  is wrong (De Morgan: `not (A or B)` = `not A and not B`).
- **Tests can pass for the wrong reason.** NumPy's own `ValueError` satisfied
  `pytest.raises(ValueError)`. Add `match=` with a word from your own message.
- **Tolerance < smallest real error.** One miscount in 100 samples is 0.01, so
  `rtol=1e-2` hides it. Smaller tolerance = tighter test.
- **`assert_allclose(actual, desired)`.** Swapped arguments mislabel failures.

## Interview answer: implement and test MSE

1. Contract: two arrays of length n -> a float.
2. Core: `np.mean((y_true - y_pred) ** 2)`.
3. Pitfall: `(n,) - (n, 1)` broadcasts to `(n, n)`, a plausible wrong number with
   no error. Normalize shapes.
4. Validation: numeric, no NaN, not empty, each `(n,)` or `(n, 1)`, same length.
5. Tests: hand-checkable case, sklearn oracle with a justified `rtol`, one
   `pytest.raises(..., match=...)` test per rule.
