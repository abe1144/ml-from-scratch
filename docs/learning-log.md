# Learning log

## 2026-11-30, Lesson 0: Setup and NumPy refresher (in progress)
- Built: repo skeleton (pyproject with uv_build, dev group, ruff + pytest
  config, CI workflow, .gitignore, attribution off). Created `src/mlfs/` and
  `src/mlfs/utils/` packages, ran `uv sync`, first commit `ace0cb3`, pushed
  with `gh repo create --source=. --push`. CI red as expected (pytest exit 5:
  no tests collected). Plan for `utils/metrics.py` drafted in
  `docs/lessons/00-setup-and-numpy.md`.
- Concepts that clicked: `uv sync` vs `uv run` vs plain `python`; `uv init --lib`
  vs app; `(n,)` vs `(n, 1)`; broadcasting rule (align right, pad 1s left,
  stretch 1s); `(n,) - (n, 1)` silently gives `(n, n)` with
  `diff[i, j] = y_true[j] - y_pred[i]`, wrong MSE 7.75 vs true 0.417;
  public API = how a user calls the function; accuracy = fraction of exact
  label matches.
- Concepts still shaky (revisit): values vs shapes (first wrote values when
  asked for shapes); "numeric" vs "float" dtype; writing a test as
  "input -> expected outcome" rather than describing the implementation.
  Unanswered: why `np.mean([True, True, False])` is 0.67; src-layout question
  (why it catches bugs a flat layout hides). Skipped: refresher items `axis=`,
  `@` vs `*`, vectorizing (pick up in Lesson 1).
- Interview question I could now answer: "Why might your loss be wrong even
  though NumPy raised no error?" (silent broadcasting).
- Next step: fix plan review points 1-3 (numeric not float; edge cases as
  input -> outcome; oracle data + tolerance), then "check my plan", then
  write `tests/test_metrics.py` and watch it fail.

## 2026-12-01, Lesson 0: Setup and NumPy refresher (in progress)
- Built: finished the `metrics.py` plan. Plan approved: numeric dtype
  (float/int/bool), lists converted with `np.asarray`, `(n,)` -> `(n, 1)` like
  sklearn, `ValueError` for length mismatch and empty input, oracle on ~100
  seeded random values, tolerance 1e-7 (MSE) and 1e-12 (accuracy).
- Concepts that clicked: hand-checkable vs oracle tests (an oracle needs
  varied data: a binary-only accuracy formula passes `[1,0,1]` but fails
  multiclass); a tolerance must be smaller than the smallest real error (1e-2
  on 100 samples hides one miscount); what green/red CI means; TDD
  (red -> green -> refactor) and why it suits this repo.
- Concepts still shaky (revisit): writing edge cases as one input -> one
  exception each.
- Interview question I could now answer: "How would you test a metric you
  implemented from scratch?"
- Next step: (1) in the plan, delete the leftover "TypeError -> should be np
  array (no list)" and split the last edge-case line (empty -> ?, strings ->
  TypeError, NaN -> ?). (2) Create `tests/test_metrics.py` with the two
  hand-checkable tests, predict the failure, run `uv run pytest` (red).
  Then oracle tests, edge-case tests, then implement `metrics.py`.

## 2026-12-02, Lesson 0: Setup and NumPy refresher (in progress)
- Built: `tests/test_metrics.py` with 2 hand-checkable tests, 2 sklearn oracle
  tests (seeded rng, 100 values; 3-class labels for accuracy) and a
  parametrized length-mismatch test. `src/mlfs/utils/metrics.py` holds
  hard-coded stubs on purpose. Red as intended: 5 failed, 1 passed. Added
  `[tool.pyright] venvPath/venv` to `pyproject.toml` so nvim resolves numpy.
- Concepts that clicked: import the installed package (`mlfs...`, never
  `src...`); collection ERROR vs test FAILED; a function with only `pass`
  returns None; a `-> float` hint moves the type error to the function that
  breaks its contract; hand-checkable tests can be fooled by hard-coded
  returns (why oracles exist); `pytest.raises` asserts an exception instead
  of comparing values; `@pytest.mark.parametrize` runs one test per value,
  and functions can be passed as values.
- Concepts still shaky (revisit): `assert_allclose(actual, desired)` order;
  matching the plan's tolerances in code.
- Interview question I could now answer: "How do you test that your function
  rejects bad input?"
- Next step: fix review points in `tests/test_metrics.py`: (1) arg order on
  lines 18, 27, 36 -> (actual, desired); (2) `rtol=1e-12` on line 36;
  (3) `rng.normal` instead of `rng.random` on lines 23-24. Then add the three
  remaining parametrized edge cases ([] -> ValueError, strings -> TypeError,
  NaN -> ValueError), predict the pass/fail count, run. Then build
  `metrics.py` (build steps 1-10 in the conversation: asarray, dtype check
  incl. bool, empty, NaN, reshape(-1, 1), length check, maths, float(),
  shared `_` helper, module docstring).

## 2026-12-03, Lesson 0: Setup and NumPy refresher (in progress)
- Built: review fixes in `tests/test_metrics.py` (actual/desired order,
  `rtol=1e-12`, `rng.normal`); 3 more parametrized edge-case tests (empty,
  strings, NaN): 12 tests total. Started `metrics.py`: `np.array` + numeric
  dtype check + MSE maths. 3 passed, 9 failed.
- Concepts that clicked: `default_rng` returns a Generator, its methods are
  `rng.normal` etc. (legacy `np.random.normal` is different); one thing wrong
  per edge-case test (empty test had a hidden length mismatch); bool is not
  under `np.number` in NumPy's dtype tree. Decided: disallow bool labels.
- Concepts still shaky (revisit): a test can pass for the wrong reason
  (length test passes from NumPy's own broadcasting ValueError; fix with
  `pytest.raises(..., match=...)`).
- Interview question I could now answer: "Is bool a numeric dtype in NumPy?"
- Next step: in `metrics.py`: `== False` -> `not` (ruff E712, would fail CI),
  drop `else` after `raise`, `np.array` -> `np.asarray` (why?), then build
  steps 3-6 (empty, NaN, reshape(-1, 1), length check). The hand-checkable
  MSE test fails with 7.75 until the reshape. Add bool -> TypeError test and
  `match=` on edge-case tests.

## 2026-12-04, Lesson 0: Setup and NumPy refresher (in progress)
- Built: `metrics.py` with a private `_check_inputs` helper (asarray, numeric
  dtype -> TypeError, empty / NaN / length mismatch -> ValueError,
  reshape(-1, 1)) used by `mean_squared_error` and `accuracy`, both returning
  Python floats. All 12 tests pass, ruff clean. First full green.
- Concepts that clicked: `np.asarray` returns the same array (no copy),
  `np.array` copies; `if arr:` on a multi-element array is ambiguous, use
  `.any()` / `.all()`; built-in `any(arr)` is a Python loop, `arr.any()` is
  vectorized; returning a tuple and unpacking it; refactor with tests as a
  safety net; mean of a boolean array = fraction True (True=1, False=0).
- Concepts still shaky (revisit): tests passing for the wrong reason (NaN
  test passed via the "ambiguous truth value" ValueError) -> use `match=`.
- Interview question I could now answer: "Why does np.mean(y_true == y_pred)
  give accuracy?"
- Next step: (1) polish `metrics.py`: line 47 -> one `np.mean(...)` and rename
  the local `accuracy` variable; `len` -> `.size` on line 15 (try
  `mean_squared_error(5, 3)`); drop "# call the check helper" comments and
  blank lines after `def`. (2) Bool -> TypeError test (predict pass/fail
  first). (3) `match=` on edge-case tests. (4) Module docstring with formulas
  and shapes. (5) Commit, push, green CI. (6) "review" + 3 explain-back
  questions, then wrap up Lesson 0.

## 2026-12-05, Lesson 0: Setup and NumPy refresher (DONE)
- Built: final `metrics.py`: per-input shape rule (`(n,)` or `(n, 1)`,
  scalars and multi-column rejected), clear error messages, module docstring.
  16 tests (hand-checkable, sklearn oracle, 7 parametrized edge cases with
  `match=`), ruff clean, CI green on `main`. Review done; explain-back 3/3.
- Concepts that clicked: `.any()` asks about values, not dtype; `ndim` counts
  dimensions, not their size; `and`/`or` short-circuit (`ndim == 2 and
  shape[1] == 1` is safe); write the *valid* condition and use `not` instead of
  flipping each piece (De Morgan); tolerance must be smaller than the smallest
  real error; equal-length check vs per-input shape check are different rules.
- Concepts still shaky (revisit): naming the concrete pitfall in interview
  answers (lead with the one-line formula, then "(n,) - (n, 1) broadcasts to
  (n, n)"); "tighter" = smaller tolerance.
- Interview question I could now answer: "Implement and test MSE in NumPy."
  (contract -> one-liner -> broadcasting pitfall -> validation -> 3 test kinds)
- Next step: Lesson 1, linear regression. Start with "start lesson 1". Open
  items from Lesson 0 review (optional): `ArrayLike` type hints and one-line
  docstrings on public functions; "non-valid inputs" message -> say NaN.

## 2026-12-05, Lesson 1: Linear regression (in progress)
- Built: lesson notes `docs/lessons/01-linear-regression.md`: model, loss,
  gradient, normal equation and GD update derived with shapes; worked example
  by hand and in `playground/linreg_by_hand.py` (closed form gives [0, 2]; one
  GD step: grad_w = -56/3, grad_b = -8, w = 28/15, b = 0.8, loss 18.67 -> 0.296).
  Plan approved.
- Concepts that clicked: `@` needs matching inner dims; `w` is `(m,)` so
  `X @ w` is `(n,)` like `y`; `axis=0` collapses rows; Σ over features vanishes
  when differentiating w.r.t. one weight, Σ over samples stays;
  `∂L/∂w = (2/n) X.T @ r`, `∂L/∂b = 2 mean(r)`; bias trick `X_b = [1 | X]`;
  normal equation; singular `X_bᵀX_b` with collinear columns, prefer
  `lstsq`/`solve` over `inv`; gradient points uphill, minus sign steps downhill
  on both sides; MSE for linear models is convex; parameters can move away
  individually while the loss still drops; feature scale drives gradient size,
  so standardize before GD.
- Concepts still shaky (revisit): samples vs features indices (`w = [2, 2, 2]`,
  `x_i` vs `X_ij`); building `X_b` (column, not row).
- Interview question I could now answer: "Derive the gradient of MSE for linear
  regression and explain the update rule."
- Next step: Lesson step 5, tests first. Create `src/mlfs/supervised/__init__.py`,
  a stub `linear_regression.py`, and `tests/test_linear_regression.py` with the
  two hand-checkable tests (closed form coef_≈[2], intercept_≈0; GD lr=0.1,
  n_iters=1 -> coef_≈[28/15], intercept_≈0.8). Predict the failure, run.
  Heads-up: rtol vs atol for values near 0 (intercept).
