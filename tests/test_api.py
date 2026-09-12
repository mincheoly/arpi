import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

import arpi


def make_adata(n_per_group=25):
    rng = np.random.default_rng(11)
    labels = np.repeat(["control", "KO_A", "KO_B"], n_per_group)
    n = labels.size
    obs = pd.DataFrame(
        {
            "perturbation": labels,
            "score": rng.normal(size=n),
        },
        index=[f"cell{i}" for i in range(n)],
    )
    X = rng.normal(size=(n, 3))
    adata = AnnData(X=X, obs=obs)
    adata.var_names = ["Gene0", "Gene1", "Gene2"]
    adata.obsm["embedding"] = rng.normal(size=(n, 4))
    adata.layers["counts"] = sparse.csr_matrix(X)
    return adata


def make_learned_adata(n_per_group=30, seed=19, noisy=False):
    rng = np.random.default_rng(seed)
    labels = np.repeat(["control", "KO_A", "KO_B"], n_per_group)
    n = labels.size
    t1 = (labels == "KO_A").astype(float)
    t2 = (labels == "KO_B").astype(float)
    obs = pd.DataFrame(
        {"perturbation": labels},
        index=[f"cell{i}" for i in range(n)],
    )
    if noisy:
        X = rng.normal(size=(n, 4))
    else:
        X = np.column_stack(
            [
                3.5 * t1 + 0.15 * rng.normal(size=n),
                3.5 * t2 + 0.15 * rng.normal(size=n),
                rng.normal(size=n),
                rng.normal(size=n),
            ]
        )
    adata = AnnData(X=X, obs=obs)
    adata.var_names = ["Gene0", "Gene1", "Gene2", "Gene3"]
    return adata


def test_interaction_happy_path_with_x_outcome():
    adata = make_adata()

    result = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        embedding_key_t1="embedding",
        embedding_key_t2="embedding",
        outcome_key="Gene0",
        outcome_source="X",
    )

    assert result.n_cells == 75
    assert result.n_control == 25
    assert set(["T1:s2", "T2:s1"]).issubset(result.coefficients.index)
    assert 0 <= result.wald_pvalue <= 1
    assert result.diagnostics["cov_type"] == "HC3"


def test_interaction_supports_obs_layer_and_direct_outcomes():
    adata = make_adata()

    obs_result = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        embedding_key_t1="embedding",
        embedding_key_t2="embedding",
        outcome_key="score",
        outcome_source="obs",
    )
    layer_result = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        embedding_key_t1="embedding",
        embedding_key_t2="embedding",
        outcome_key="Gene1",
        outcome_source="counts",
    )
    direct_result = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        embedding_key_t1="embedding",
        embedding_key_t2="embedding",
        outcome=np.asarray(adata.X[:, 2]).ravel(),
    )

    assert obs_result.outcome_key == "score"
    assert layer_result.outcome_key == "Gene1"
    assert direct_result.outcome_key is None


def test_interaction_validates_missing_group_and_min_cells():
    adata = make_adata(n_per_group=10)

    with pytest.raises(ValueError, match="at least 20 cells"):
        arpi.test_interaction(
            adata,
            treatment_1="KO_A",
            treatment_2="KO_B",
            perturbation_key="perturbation",
            control_label="control",
            embedding_key_t1="embedding",
            embedding_key_t2="embedding",
            outcome_key="Gene0",
        )

    with pytest.raises(ValueError, match="Missing required"):
        arpi.test_interaction(
            adata,
            treatment_1="KO_A",
            treatment_2="KO_C",
            perturbation_key="perturbation",
            control_label="control",
            embedding_key_t1="embedding",
            embedding_key_t2="embedding",
            outcome_key="Gene0",
            min_cells_per_group=1,
        )


def test_interaction_validates_missing_inputs():
    adata = make_adata()

    with pytest.raises(KeyError, match="embedding_key"):
        arpi.test_interaction(
            adata,
            treatment_1="KO_A",
            treatment_2="KO_B",
            perturbation_key="perturbation",
            control_label="control",
            embedding_key_t1="missing",
            embedding_key_t2="embedding",
            outcome_key="Gene0",
        )

    with pytest.raises(KeyError, match="var_names"):
        arpi.test_interaction(
            adata,
            treatment_1="KO_A",
            treatment_2="KO_B",
            perturbation_key="perturbation",
            control_label="control",
            embedding_key_t1="embedding",
            embedding_key_t2="embedding",
            outcome_key="MissingGene",
        )


def test_interaction_validates_direct_outcome_length():
    adata = make_adata()

    with pytest.raises(ValueError, match="Provided outcome"):
        arpi.test_interaction(
            adata,
            treatment_1="KO_A",
            treatment_2="KO_B",
            perturbation_key="perturbation",
            control_label="control",
            embedding_key_t1="embedding",
            embedding_key_t2="embedding",
            outcome=np.ones(5),
        )


def test_interaction_learned_mlp_uses_cross_fit_representation(tmp_path):
    adata = make_learned_adata()
    t1 = (adata.obs["perturbation"].astype(str) == "KO_A").to_numpy().astype(float)
    t2 = (adata.obs["perturbation"].astype(str) == "KO_B").to_numpy().astype(float)
    y = (
        0.5
        + 2.5 * t1 * np.asarray(adata.X[:, 1]).ravel()
        - 2.2 * t2 * np.asarray(adata.X[:, 0]).ravel()
        + 0.05 * np.random.default_rng(3).normal(size=adata.n_obs)
    )

    result = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        outcome=y,
        representation_mode="learned_mlp",
        learned_feature_source="X",
        learned_hidden_layer_sizes=(4,),
        learned_cv_folds=3,
        learned_max_iter=300,
        learned_random_state=0,
        learned_cache_dir=tmp_path,
        learned_auc_cutoff=0.6,
    )

    assert result.representation_mode == "learned_mlp"
    assert result.filtered_out is False
    assert result.representation_quality["KO_A"]["oof_auc"] >= 0.85
    assert result.representation_quality["KO_B"]["oof_auc"] >= 0.85
    assert result.representation_cache["KO_A"]["scores_path"]
    assert result.wald_df == 2
    assert np.isfinite(result.wald_pvalue)


def test_interaction_learned_mlp_filters_poor_predictors(tmp_path):
    adata = make_learned_adata(noisy=True)

    result = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        outcome=np.asarray(adata.X[:, 0]).ravel(),
        representation_mode="learned_mlp",
        learned_feature_source="X",
        learned_hidden_layer_sizes=(4,),
        learned_cv_folds=3,
        learned_max_iter=100,
        learned_random_state=0,
        learned_cache_dir=tmp_path,
        learned_auc_cutoff=0.9,
    )

    assert result.filtered_out is True
    assert "AUC" in result.filter_reason or "cutoff" in result.filter_reason


def test_interaction_learned_mlp_reuses_cache(tmp_path):
    adata = make_learned_adata()

    first = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        outcome=np.asarray(adata.X[:, 0]).ravel(),
        representation_mode="learned_mlp",
        learned_feature_source="X",
        learned_hidden_layer_sizes=(4,),
        learned_cv_folds=3,
        learned_max_iter=150,
        learned_random_state=0,
        learned_cache_dir=tmp_path,
        learned_auc_cutoff=0.6,
    )
    second = arpi.test_interaction(
        adata,
        treatment_1="KO_A",
        treatment_2="KO_B",
        perturbation_key="perturbation",
        control_label="control",
        outcome=np.asarray(adata.X[:, 0]).ravel(),
        representation_mode="learned_mlp",
        learned_feature_source="X",
        learned_hidden_layer_sizes=(4,),
        learned_cv_folds=3,
        learned_max_iter=150,
        learned_random_state=0,
        learned_cache_dir=tmp_path,
        learned_use_cache=True,
        learned_auc_cutoff=0.6,
    )

    assert first.representation_cache == second.representation_cache
    assert first.representation_quality == second.representation_quality


def test_learn_perturbation_representations_batch_api(tmp_path):
    adata = make_learned_adata()
    summary = arpi.learn_perturbation_representations(
        adata,
        perturbation_key="perturbation",
        feature_source="X",
        hidden_layer_sizes=(4,),
        cv_folds=3,
        max_iter=100,
        random_state=0,
        cache_dir=tmp_path,
        exclude_labels=("control",),
    )

    assert set(summary["target_label"]) == {"KO_A", "KO_B"}
    assert summary["representation_mode"].eq("learned_mlp").all()
    assert summary["oof_auc"].ge(0).all()
