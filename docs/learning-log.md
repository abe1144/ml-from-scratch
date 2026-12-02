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
  `diff[i, j] = y_true[j] - y_pred[i]`, wrong MSE 0.75 vs true 0.417;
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
