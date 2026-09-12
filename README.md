# arpi

Automatic Representation Projection for Interaction Testing.

`arpi` implements a representation-based statistical test for detecting
non-additive perturbation effects in single-cell genomics data using only
single-perturbation observations.

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Tutorial

### 1. Prepare an AnnData object

`arpi` expects single-cell observations in an `AnnData` object with:

* perturbation labels in `adata.obs`
* embeddings or representations in `adata.obsm`
* an outcome in `adata.X`, `adata.layers`, `adata.obs`, or a direct array

This toy example creates control cells and two single-perturbation groups:

```python
import anndata as ad
import numpy as np
import pandas as pd

import arpi

n = 300
d = 5

obs = pd.DataFrame(
    {"perturbation": np.repeat(["control", "KO_A", "KO_B"], 100)},
    index=[f"cell{i}" for i in range(n)],
)
X = np.random.normal(size=(n, 5))
adata = ad.AnnData(X=X, obs=obs)
adata.var_names = [f"Gene{i}" for i in range(5)]

# Embeddings can have any number of columns because they live in obsm.
adata.obsm["embedding"] = np.random.normal(size=(n, d))
```

### 2. Run a single interaction test

Use `test_interaction` to test whether the effect of one perturbation varies
along the representation direction associated with the other perturbation:

```python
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
```

By default, `arpi`:

* uses only control, `treatment_1`, and `treatment_2` cells
* computes perturbation mean-shift directions in `adata.obsm`
* projects each cell onto those directions
* fits an OLS interaction regression with robust `HC3` standard errors
* tests the joint null hypothesis that both directional interaction terms are 0

### 3. Inspect the result

```python
print(result.wald_pvalue)
print(result.delta_1, result.delta_2, result.combined_delta)
print(result.coefficients)
print(result.standard_errors)
print(result.pvalues)
```

Key fields:

* `wald_pvalue`: joint test for nonzero interaction evidence
* `delta_1`: coefficient for `T1:s2`
* `delta_2`: coefficient for `T2:s1`
* `combined_delta`: `delta_1 + delta_2`, a heuristic directional summary
* `coefficients`, `standard_errors`, `pvalues`: full regression output
* `score_summary`: projection score means, standard deviations, direction norms, and flip flags
* `diagnostics`: regression rank, condition number, R-squared, and covariance type

The directional terms have the following interpretation:

* `delta_1`: whether treatment 1 has a different outcome effect in cells further along the treatment-2-associated representation direction
* `delta_2`: whether treatment 2 has a different outcome effect in cells further along the treatment-1-associated representation direction

### 4. Use other outcome sources

Test a gene from `adata.X`:

```python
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
```

Test a scalar score from `adata.obs`:

```python
adata.obs["pathway_score"] = np.random.normal(size=adata.n_obs)

result = arpi.test_interaction(
    adata,
    treatment_1="KO_A",
    treatment_2="KO_B",
    perturbation_key="perturbation",
    control_label="control",
    embedding_key_t1="embedding",
    embedding_key_t2="embedding",
    outcome_key="pathway_score",
    outcome_source="obs",
)
```

Test a direct array:

```python
y = np.asarray(adata.X[:, 0]).ravel()

result = arpi.test_interaction(
    adata,
    treatment_1="KO_A",
    treatment_2="KO_B",
    perturbation_key="perturbation",
    control_label="control",
    embedding_key_t1="embedding",
    embedding_key_t2="embedding",
    outcome=y,
)
```

### 5. Common options

```python
result = arpi.test_interaction(
    adata,
    treatment_1="KO_A",
    treatment_2="KO_B",
    perturbation_key="perturbation",
    control_label="control",
    embedding_key_t1="embedding",
    embedding_key_t2="embedding",
    outcome_key="Gene0",
    direction_reference="control",
    standardize_scores=True,
    cov_type="HC3",
    min_cells_per_group=20,
)
```

Useful options:

* `direction_reference="not_treatment"`: compare each treatment against all non-matching cells in the three-group subset
* `direction_reference="control"`: compare each treatment direction directly against control cells
* `standardize_scores=True`: z-score projection scores before regression
* `cov_type="HC3"`: use robust standard errors
* `min_cells_per_group=20`: require enough cells in control and both treatments

## Caveats

This is a projection-based test of treatment-effect modification along
perturbation-associated representation directions. It does not reconstruct an
unobserved double perturbation. The sign of `combined_delta` is a heuristic
summary and should be interpreted with the returned directional coefficients.

Embeddings are read from `adata.obsm`, so their dimensionality does not need to
match `adata.X`.
