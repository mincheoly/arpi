from __future__ import annotations

from pathlib import Path

import pandas as pd

from arpi.data import (
    extract_embedding,
    extract_outcome,
    subset_single_perturbation_design,
)
from arpi.diagnostics import regression_diagnostics, summarize_scores
from arpi.learned import (
    check_representation_quality,
    learn_perturbation_representation,
    learned_quality_summary,
)
from arpi.projections import compute_projection_scores
from arpi.regression import (
    build_design_matrix,
    fit_interaction_regression,
    wald_test_interaction,
)
from arpi.results import InteractionTestResult


def _empty_result(
    *,
    treatment_1: str,
    treatment_2: str,
    outcome_key: str | None,
    n_cells: int,
    n_control: int,
    n_treatment_1: int,
    n_treatment_2: int,
    representation_mode: str,
    filter_reason: str,
    representation_quality: dict,
    representation_cache: dict,
    cov_type: str,
    learned_feature_source: str,
    learned_feature_key: str | None,
    score_summary: dict,
) -> InteractionTestResult:
    return InteractionTestResult(
        treatment_1=treatment_1,
        treatment_2=treatment_2,
        outcome_key=outcome_key,
        n_cells=n_cells,
        n_control=n_control,
        n_treatment_1=n_treatment_1,
        n_treatment_2=n_treatment_2,
        coefficients=pd.Series(dtype=float),
        standard_errors=pd.Series(dtype=float),
        pvalues=pd.Series(dtype=float),
        wald_statistic=float("nan"),
        wald_df=2,
        wald_pvalue=float("nan"),
        delta_1=float("nan"),
        delta_2=float("nan"),
        delta_1_pvalue=float("nan"),
        delta_2_pvalue=float("nan"),
        combined_delta=float("nan"),
        score_summary=score_summary,
        diagnostics={
            "cov_type": cov_type,
            "representation_mode": representation_mode,
            "filtered_out": True,
            "filter_reason": filter_reason,
            "learned_feature_source": learned_feature_source,
            "learned_feature_key": learned_feature_key,
        },
        representation_mode=representation_mode,
        filtered_out=True,
        filter_reason=filter_reason,
        representation_quality=representation_quality,
        representation_cache=representation_cache,
    )


def test_interaction(
    adata,
    treatment_1: str,
    treatment_2: str,
    perturbation_key: str,
    control_label: str,
    embedding_key_t1: str | None = None,
    embedding_key_t2: str | None = None,
    outcome_key: str | None = None,
    outcome_source: str = "X",
    outcome=None,
    representation_mode: str = "projection",
    learned_feature_source: str = "X",
    learned_feature_key: str | None = None,
    learned_hidden_layer_sizes: tuple[int, ...] = (32,),
    learned_activation: str = "relu",
    learned_alpha: float = 1e-4,
    learned_max_iter: int = 200,
    learned_cv_folds: int = 5,
    learned_random_state: int | None = 0,
    learned_auc_cutoff: float = 0.60,
    learned_cache_dir: str | Path | None = None,
    learned_use_cache: bool = True,
    direction_reference: str = "not_treatment",
    standardize_scores: bool = True,
    cov_type: str = "HC3",
    min_cells_per_group: int = 20,
) -> InteractionTestResult:
    keep, _labels, T1, T2, control, counts = subset_single_perturbation_design(
        adata=adata,
        perturbation_key=perturbation_key,
        treatment_1=treatment_1,
        treatment_2=treatment_2,
        control_label=control_label,
        min_cells_per_group=min_cells_per_group,
    )

    y = extract_outcome(
        adata,
        keep=keep,
        outcome_key=outcome_key,
        outcome_source=outcome_source,
        outcome=outcome,
    )

    representation_quality = {}
    representation_cache = {}
    filtered_out = False
    filter_reason = None

    if representation_mode == "projection":
        if embedding_key_t1 is None or embedding_key_t2 is None:
            raise ValueError(
                "embedding_key_t1 and embedding_key_t2 are required for "
                "representation_mode='projection'."
            )
        Z1 = extract_embedding(adata, embedding_key_t1, keep)
        Z2 = extract_embedding(adata, embedding_key_t2, keep)
        scores = compute_projection_scores(
            Z1=Z1,
            Z2=Z2,
            T1=T1,
            T2=T2,
            control=control,
            direction_reference=direction_reference,
            standardize_scores=standardize_scores,
        )
    elif representation_mode == "learned_mlp":
        learned_t1 = learn_perturbation_representation(
            adata=adata,
            perturbation_key=perturbation_key,
            target_label=treatment_1,
            feature_source=learned_feature_source,
            feature_key=learned_feature_key,
            hidden_layer_sizes=learned_hidden_layer_sizes,
            activation=learned_activation,
            alpha=learned_alpha,
            max_iter=learned_max_iter,
            cv_folds=learned_cv_folds,
            random_state=learned_random_state,
            cache_dir=Path(learned_cache_dir) if learned_cache_dir is not None else None,
            use_cache=learned_use_cache,
        )
        learned_t2 = learn_perturbation_representation(
            adata=adata,
            perturbation_key=perturbation_key,
            target_label=treatment_2,
            feature_source=learned_feature_source,
            feature_key=learned_feature_key,
            hidden_layer_sizes=learned_hidden_layer_sizes,
            activation=learned_activation,
            alpha=learned_alpha,
            max_iter=learned_max_iter,
            cv_folds=learned_cv_folds,
            random_state=learned_random_state,
            cache_dir=Path(learned_cache_dir) if learned_cache_dir is not None else None,
            use_cache=learned_use_cache,
        )
        representation_quality = {
            treatment_1: learned_quality_summary(learned_t1),
            treatment_2: learned_quality_summary(learned_t2),
        }
        representation_cache = {
            treatment_1: learned_t1["cache_paths"],
            treatment_2: learned_t2["cache_paths"],
        }
        filtered_out, filter_reason = check_representation_quality(
            learned_t1, learned_t2, auc_cutoff=learned_auc_cutoff
        )
        if filtered_out:
            return _empty_result(
                treatment_1=treatment_1,
                treatment_2=treatment_2,
                outcome_key=outcome_key,
                n_cells=int(keep.sum()),
                n_control=counts["control"],
                n_treatment_1=counts["treatment_1"],
                n_treatment_2=counts["treatment_2"],
                representation_mode=representation_mode,
                filter_reason=filter_reason,
                representation_quality=representation_quality,
                representation_cache=representation_cache,
                cov_type=cov_type,
                learned_feature_source=learned_feature_source,
                learned_feature_key=learned_feature_key,
                score_summary={
                    "representation_mode": representation_mode,
                    "filtered_out": True,
                    "treatment_1_auc": learned_t1["oof_auc"],
                    "treatment_2_auc": learned_t2["oof_auc"],
                },
            )
        Z1 = learned_t1["representation"][keep]
        Z2 = learned_t2["representation"][keep]
        scores = compute_projection_scores(
            Z1=Z1,
            Z2=Z2,
            T1=T1,
            T2=T2,
            control=control,
            direction_reference=direction_reference,
            standardize_scores=standardize_scores,
        )
    else:
        raise ValueError(
            "representation_mode must be 'projection' or 'learned_mlp'; "
            f"got {representation_mode!r}."
        )

    design = build_design_matrix(T1=T1, T2=T2, s1=scores["s1"], s2=scores["s2"])
    fit = fit_interaction_regression(y, design, cov_type=cov_type)
    wald_statistic, wald_df, wald_pvalue = wald_test_interaction(fit)

    score_summary = summarize_scores(
        s1=scores["s1"],
        s2=scores["s2"],
        u1=scores["u1"],
        u2=scores["u2"],
        T1=T1,
        T2=T2,
        control=control,
        s1_flipped=scores["s1_flipped"],
        s2_flipped=scores["s2_flipped"],
    )
    if representation_mode == "learned_mlp":
        score_summary.update(
            {
                "treatment_1_auc": representation_quality[treatment_1]["oof_auc"],
                "treatment_2_auc": representation_quality[treatment_2]["oof_auc"],
            }
        )
    diagnostics = regression_diagnostics(fit, design, cov_type=cov_type)
    diagnostics.update(
        {
            "representation_mode": representation_mode,
            "filtered_out": False,
            "filter_reason": None,
            "learned_feature_source": learned_feature_source,
            "learned_feature_key": learned_feature_key,
        }
    )

    delta_1 = float(fit.params["T1:s2"])
    delta_2 = float(fit.params["T2:s1"])
    return InteractionTestResult(
        treatment_1=treatment_1,
        treatment_2=treatment_2,
        outcome_key=outcome_key,
        n_cells=int(keep.sum()),
        n_control=counts["control"],
        n_treatment_1=counts["treatment_1"],
        n_treatment_2=counts["treatment_2"],
        coefficients=fit.params,
        standard_errors=fit.bse,
        pvalues=fit.pvalues,
        wald_statistic=wald_statistic,
        wald_df=wald_df,
        wald_pvalue=wald_pvalue,
        delta_1=delta_1,
        delta_2=delta_2,
        delta_1_pvalue=float(fit.pvalues["T1:s2"]),
        delta_2_pvalue=float(fit.pvalues["T2:s1"]),
        combined_delta=delta_1 + delta_2,
        score_summary=score_summary,
        diagnostics=diagnostics,
        representation_mode=representation_mode,
        filtered_out=filtered_out,
        filter_reason=filter_reason,
        representation_quality=representation_quality,
        representation_cache=representation_cache,
    )
