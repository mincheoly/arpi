from __future__ import annotations

import numpy as np
from scipy import sparse


def to_dense_array(x) -> np.ndarray:
    """Return a dense NumPy array from sparse or array-like input."""
    if sparse.issparse(x):
        return np.asarray(x.toarray())
    return np.asarray(x)


def to_dense_vector(x) -> np.ndarray:
    """Return a one-dimensional dense vector from sparse or array-like input."""
    return to_dense_array(x).ravel()


def ensure_2d_matrix(x, name: str) -> np.ndarray:
    matrix = to_dense_array(x)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix; got shape {matrix.shape}.")
    return matrix
