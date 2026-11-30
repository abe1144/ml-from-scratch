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

- [ ] Shapes: `(n,)` vs `(n, 1)` vs `(1, n)`, and what `reshape(-1, 1)` does
- [ ] Broadcasting rules (align shapes from the right; 1s stretch)
- [ ] The `(n,) - (n, 1)` trap
- [ ] `axis=0` vs `axis=1` in `sum` / `mean`
- [ ] `@` vs `*`
- [ ] Vectorize instead of a Python loop

## Worked example

*(Filled in during the lesson, in `playground/`.)*

## Plan (Abraham writes this)

- Public API (function names, arguments, return types):
- Shapes at each step:
- Input validation (what should raise, and which error?):
- Tests I will write (hand-checkable, oracle, edge cases):

## Gotchas

*(Added as we hit them.)*
