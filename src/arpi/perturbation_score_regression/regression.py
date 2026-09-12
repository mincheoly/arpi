from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


DESIGN_COLUMNS = ["intercept", "T1", "T2", "s1", "s2", "T1:s2", "T2:s1"]


def build_design_matrix(T1: np.ndarray, T2: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> pd.DataFrame:
    if not (T1.shape == T2.shape == s1.shape == s2.shape):
        raise ValueError("T1, T2, s1, and s2 must have matching shapes.")
    return pd.DataFrame(
        {
            "intercept": np.ones_like(T1, dtype=float),
            "T1": T1.astype(float),
            "T2": T2.astype(float),
            "s1": s1.astype(float),
            "s2": s2.astype(float),
            "T1:s2": T1.astype(float) * s2.astype(float),
            "T2:s1": T2.astype(float) * s1.astype(float),
        },
        columns=DESIGN_COLUMNS,
    )


def fit_interaction_regression(y: np.ndarray, design: pd.DataFrame, cov_type: str = "HC3"):
    if y.shape[0] != design.shape[0]:
        raise ValueError("Outcome and design matrix must have the same number of rows.")
    model = sm.OLS(y.astype(float), design.astype(float))
    return model.fit(cov_type=cov_type)


def wald_test_interaction(fit) -> tuple[float, int, float]:
    names = list(fit.params.index)
    R = np.zeros((2, len(names)))
    R[0, names.index("T1:s2")] = 1.0
    R[1, names.index("T2:s1")] = 1.0
    wald = fit.wald_test(R, scalar=True)
    return float(wald.statistic), 2, float(wald.pvalue)
