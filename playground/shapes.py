import numpy as np

y_true = np.array([3.0, 5.0, 7.0])
y_pred = np.array([[2.5], [5.0], [8.0]])

diff = y_true - y_pred
print(diff.shape)
print(diff)
print(np.mean(diff**2))
