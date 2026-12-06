# Lesson 1: Linear regression

## Why

`LinearRegression().fit(X, y)` finds the weights `w` and intercept `b` that
make `X @ w + b` as close as possible to `y`, where "close" means the smallest
mean squared error (your Lesson 0 metric is literally the loss here). You'd
pick it as the first baseline for any regression problem: it's fast, the
coefficients are interpretable, and every fancier model has to beat it.
It's also the foundation for most of this repo: Ridge (Lesson 2) adds a
penalty to the same loss, logistic regression (Lesson 3) reuses the same
gradient-descent loop, and a neural network layer (Lesson 10) is `X @ W + b`.

There are two ways to fit it, and you'll build both:

1. **Closed form (normal equation):** solve for `w` directly in one step.
2. **Batch gradient descent:** start from a guess and repeatedly step downhill
   on the loss. Slower here, but it's the method that scales to every later
   model.

## Utilities built in this lesson

- `metrics.py`: `r2_score` (oracle: `sklearn.metrics.r2_score`)
- `data.py`: `train_test_split` with a seeded shuffle (same split sizes, no
  overlap, reproducible)

## NumPy refresher carried over from Lesson 0

- [ ] `@` vs `*`
 -@ performs matrix multiplication while * performs element-wise multiplication
- [ ] `axis=0` vs `axis=1` in `sum` / `mean`
 - axis=0 tells numpy to perform the operation (e.g sum) row-wise (collapses the rows by the operation) while axis=1 is col-wise (collapses the columns by the operation)

## The maths

*(Derived together, step by step. Every line gets its shapes.)*

### The model

- In X @ w + b, the b adds a constant scalar to each of the predictions. This would simply be a addition operation for all elements in the X @ w vector by a factor of b.
- again, @ perfomrs matrix multiplication so given [[2,2], [1,1]] and [[2], [1]], using @, you get [[6], [3]] whereas, using *, we would get [[4,4], [1, 1]]
- X: (n, m) -> n observations with m number of features
- w: (m, ) -> a vector of size m weights that we are trying to find for each input feature that minimizes the mse
- b: a scalar intercept that is added to each prediction. This scalar also helps minimize the mse.
- X @ w: -> outputs a (n,) vector, this represents the prediction of each observation given our trained weights
- $\hat{y}$ -> a notation that represents the vector of predicted values after adding b to X @ w with shape (n,)

### The loss


- Formula, written with the model plugged in (no `ŷ`):
  `L = (1/n) * Σ_i ( y_i − (x_i @ w + b) )²` ,
- Same thing in NumPy, one line: `L = np.mean( (y_true - y_pred)**2 )`
- Shapes:
  - residuals `r = ŷ − y`: `(n,)`
  - `r ** 2`: `(n,)`
  - `L`: ()
- During training `X` and `y` are fixed. The loss is a function of: `L(w, b)`
- One sentence: what does "training" mean in terms of `L`?
    - we want to minimize the loss, L

### The gradient

The gradient tells you, for each parameter, which way and how fast the loss
changes. Derive it in three small steps (say "derive it" if you get stuck).

Step a. One weight, sum form (chain rule). For a single weight `w_j`:
- `∂ŷ_i / ∂w_j =  X_ij `          (hint: ŷ_i = Σ_k X_ik w_k + b)
- `∂L / ∂w_j = (2/n) * Σ_i r_i * x_ij`

Step b. All weights at once (vectorize step a):
- Which product computes `Σ_i X_ij r_i` for every `j` at once? `∂L/∂w = (2/n) * r @ X`
- Shape check: `(m, n) @ (n,)` gives `(m,)`, which must equal the shape of `w`. X is transposed to make mat mult work.

Step c. The intercept:
- `∂ŷ_i / ∂b = 1`
- `∂L/∂b = (2/n) * Σ_i($\hat{y}$_i - y_i)`, shape `()`

### Closed form (normal equation)

At the minimum the gradient is zero. Solve that directly, instead of stepping.

- **Bias trick:** add a column of ones to `X` so `b` becomes just another weight.
  - `X_b = [1 | X]`, shape `(n, m+1)`
  - `θ = [b, w]`, shape `(m+1,)`
  - then `ŷ = X_b @ θ`
- Using step b with `X_b` and `θ`, set the gradient to zero:
  `X_b^T @ (X_b @ θ − y) = 0`
- Rearrange to solve for `θ`: `θ = ( X_b^T @ X_b )⁻¹ @ X_b^T @ y`
- Shapes: `X_bᵀ @ X_b` is `(m+1, m+1)`, `X_bᵀ @ y` is `(m+1,)`, `θ` is `(m+1,)`
- Question: the docs warn against `np.linalg.inv` here and suggest
  `np.linalg.lstsq` or `np.linalg.solve`. Why? (Hint: what if two features are
  identical copies of each other?)
  - if two columns are identical copies or linearly dependent (perfcetly) the inversion becomes impossible because X_b^T @ X_b cannot be inverted (singular matrix)

### Gradient descent update

- Update rule, repeated for a number of steps:
  - `w ← w − alpha * ∂L / ∂w `
  - `b ← b − alpha * ∂L / ∂b `
- The step size is called the alpha, written `α` (sklearn's `SGDRegressor`
  calls it `eta0`).
- What happens to the loss curve if `α` is too large? Too small?
    -too large: steps will bounce around and it will have difficulty converging to a minimum
    -too small: steps will be small, it will take a lot of steps for the algorithm to converge to a minimum
- Why does the sign in front of the gradient have to be `−`?
    - We are subtracting a small step in the gradient's direction.

## Worked example

*(A 3-row dataset in `playground/`, numbers checkable by hand.)*

X = [[1], [2], [3]]
y = [2, 4, 6]

1. Here w = [2, 2, 2] and b = 0

2. Gradient Descent with w = 0, b = 0 and alpha= 0.1
    - y_pred = 0
    - r = [-2, -4, -6]
    - ∂L/∂w = (2/n) * X.T @ r = 2/3 * (-28) = -56 / 3
    - ∂L/∂b = 2 * mean(r) = -8
    - new w = w − α · ∂L/∂w = 0 - 0.1 * (-56 / 3) = 56 / 30
    - new b = b − α · ∂L/∂b = 0 - 0.1 * (-8) = 0.8
3. w went towards 2, but b moved towards 0.8, when the optimal value is at 0.
    Loss:
        - Before: L = mean(r^2) = (56) / 3
        - After: 
        y_pred = [2.67, 4.54 + 0.8 , 6.41] -> r = [0.67, -0.54, -0.41] -> updated Loss < Before.
    Therefore the loss went down overall

## Plan (Abraham writes this)

- Public API:
   - LinearRegression(solver="closed_form", lr=0.01, n_iters=1000) -> Creates a LR class instance
    - solver = ["closed_form", "gd"] -> allows the user to select the solver method.
   - LinearRegression().fit(X, y) -> fits/trains Lr model onto dataset X with response y
   - LinearRegression().predict(X) -> given a new set of data or inputs, we use the trained coefficient and intercept to predict the new data
   - LinearRegression().coef_ -> shows the weights values
   - LinearRegression().intercept_ -> shows the intercept
   - LinearRegression().loss_history_ -> shows the historical losses of GD 
- Shapes at each step:
   - Given that X is our data with dimension (n, m), where n is the number of obs, and m is the number of features
   - Through both closed form and gradient descent, we will return w, which is a (m,) with a intecept value thatis a scaler
   - $\hat{y}$ will then become a (n,) vector of predictions.
- Hyperparameters and defaults:
    - Learning rate: alpha -> default 0.01 -> in order to make this learning rate work we should scale and normalize input columns such that all columns have mean 0 and st dev 1
    - Number of Iterations: steps -> 1000 -> # of updates, this should be reasonable for the application here where the datasets won't be real
- Input validation:
    - all the same input validation concepts can be reused:
        - dimension matching
        - non-numeric element checking
        - empty element checking
        - NaN checking
    - X must be 2-D (n, m), y must b (n,)
    - X.shape[0] == len(y)
    - if we run predict with a different number of featuers than fit -> ValueError
- Tests I will write (hand-checkable, oracle, behaviour/edge cases):
    - hand-checkable:
        - example in the playground
        - coef_ ≈ [2] and intercept_ ≈ 0. And a strong bonus test: solver="gd", lr=0.1, n_iters=1 should give exactly w = 1.867, b = 0.8.
           
    - oracle
        - both models willbbe fitted on the same standardized X, witha tight tolerance for closed form and a looser one for GD
        - Check function against scikit-learn's Linear Regression on the same dataset
        - Verify if the resulting weights and intercepts are equal to a tolerance:
            - closed form vs sklearn: two exact solvers on the same data that differ only by floating-point rounding 1e-12
            - GD vs Sklearn: picl a starting value e.g 1e-4 and depending on the steps we can adjust if it hasn't converged.
    - behaviour/edge cases:
        - Test for multicollinearity -> when two columns in X are the same or linearly dependent -> closed form would not be solvable -> use lstsq to compare against oracle solution
        - All the test cases in lesson 0 for input checks could be test cases
        - GD loss decreases -> the before and after should decrease
        - predict returns (n,)
        - closed form and GD agree on same data -> weights and intercepts should be the same
        - predict before fit raises error (need to fit before making a prediction) -> ValueError
         
## Gotchas

*(Added as we hit them.)*
