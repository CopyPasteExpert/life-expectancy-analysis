"""Linear regression implemented from scratch with NumPy."""

import numpy as np


def add_intercept(features: np.ndarray) -> np.ndarray:
    """Add a column of ones, so that the model has an intercept."""
    return np.column_stack([np.ones(len(features)), features])


def fit_ols(features: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the OLS coefficients (intercept first) from the normal equations."""
    X = add_intercept(features)
    return np.linalg.solve(X.T @ X, X.T @ y)


def predict(features: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Return the model predictions."""
    return add_intercept(features) @ beta


def r_squared(y: np.ndarray, y_pred: np.ndarray) -> float:
    """Return the share of the variation in y explained by the predictions."""
    residual_ss = np.sum((y - y_pred) ** 2)
    total_ss = np.sum((y - y.mean()) ** 2)
    return 1 - residual_ss / total_ss


def fit_gradient_descent(
    features: np.ndarray, y: np.ndarray, alpha: float = 0.1, n_steps: int = 5000
) -> tuple[np.ndarray, list[float]]:
    """Return the coefficients found by gradient descent and the loss at each step."""
    X = add_intercept(features)
    beta = np.zeros(X.shape[1])
    losses = []
    for _ in range(n_steps):
        y_pred = X @ beta
        loss = np.mean((y - y_pred) ** 2)
        losses.append(loss)
        gradient = -2 * X.T @ (y - y_pred) / len(y)
        beta -= alpha * gradient
    return beta, losses
