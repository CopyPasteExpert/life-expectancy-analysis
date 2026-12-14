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