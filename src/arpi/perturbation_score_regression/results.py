from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class InteractionTestResult:
    treatment_1: str
    treatment_2: str
    outcome_key: str | None
    n_cells: int
    n_control: int
    n_treatment_1: int
    n_treatment_2: int
    coefficients: pd.Series
    standard_errors: pd.Series
    pvalues: pd.Series
    wald_statistic: float
    wald_df: int
    wald_pvalue: float
    delta_1: float
    delta_2: float
    delta_1_pvalue: float
    delta_2_pvalue: float
    combined_delta: float
    score_summary: dict
    diagnostics: dict
    representation_mode: str
    filtered_out: bool
    filter_reason: str | None
    representation_quality: dict
    representation_cache: dict

    def to_dict(self) -> dict:
        return {
            "treatment_1": self.treatment_1,
            "treatment_2": self.treatment_2,
            "outcome_key": self.outcome_key,
            "n_cells": self.n_cells,
            "n_control": self.n_control,
            "n_treatment_1": self.n_treatment_1,
            "n_treatment_2": self.n_treatment_2,
            "wald_statistic": self.wald_statistic,
            "wald_df": self.wald_df,
            "wald_pvalue": self.wald_pvalue,
            "delta_1": self.delta_1,
            "delta_2": self.delta_2,
            "delta_1_pvalue": self.delta_1_pvalue,
            "delta_2_pvalue": self.delta_2_pvalue,
            "combined_delta": self.combined_delta,
            "representation_mode": self.representation_mode,
            "filtered_out": self.filtered_out,
            "filter_reason": self.filter_reason,
            "representation_quality": self.representation_quality,
            "representation_cache": self.representation_cache,
        }
