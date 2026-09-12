import numpy as np

from arpi.regression import (
    build_design_matrix,
    fit_interaction_regression,
    wald_test_interaction,
)


def test_regression_recovers_interaction_signal():
    rng = np.random.default_rng(7)
    n = 900
    groups = np.repeat([0, 1, 2], n // 3)
    T1 = (groups == 1).astype(float)
    T2 = (groups == 2).astype(float)
    s1 = rng.normal(size=n)
    s2 = rng.normal(size=n)
    y = (
        1.0
        + 0.5 * T1
        - 0.25 * T2
        + 0.2 * s1
        - 0.1 * s2
        + 1.3 * T1 * s2
        - 1.1 * T2 * s1
        + rng.normal(scale=0.2, size=n)
    )

    design = build_design_matrix(T1, T2, s1, s2)
    fit = fit_interaction_regression(y, design)
    wald_stat, wald_df, wald_pvalue = wald_test_interaction(fit)

    assert fit.params["T1:s2"] > 1.1
    assert fit.params["T2:s1"] < -0.9
    assert wald_stat > 100
    assert wald_df == 2
    assert wald_pvalue < 1e-20
