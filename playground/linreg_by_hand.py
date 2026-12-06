import numpy as np

X = np.array([[1], [2], [3]])
y = np.array([2, 4, 6])


X_b = np.c_[np.ones((X.shape[0], 1)), X]
# closed form

beta = np.linalg.solve(X_b.T @ X_b, X_b.T @ y)

print(beta)

# GD
w = np.zeros(1)
b = 0.0
alpha = 0.1

y_hat = X @ w + b
r = y_hat - y
loss_before = np.mean(r**2)
grad_w = (2 / 3) * X.T @ r
grad_b = 2 * np.mean(r)
new_w = w - alpha * grad_w
new_b = b - alpha * grad_b

y_hat_new = X @ new_w + new_b
r_new = y_hat_new - y
loss_after = np.mean(r_new**2)

print(
    f"r: {r}, grad_w: {grad_w}, grad_b: {grad_b}, new_w: {new_w}, new_b: {new_b}, r_new: {r_new} ,loss_before:{loss_before}, loss_after: {loss_after}"
)
