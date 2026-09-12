# `program.md`

# Project Specification: Representation-Based Interaction Testing for AnnData

## Goal

Build a Python package that implements a representation-based statistical test for detecting interactions between two perturbations using single-perturbation data. The package should operate on `anndata.AnnData` objects and use arbitrary learned embeddings or representations stored in `adata.obsm`.

The method tests whether the effect of one perturbation varies along the representation direction induced by another perturbation. It is intended for perturbation biology settings where double perturbations may be absent or sparse.

---

## Core Use Case

Given an `AnnData` object with:

* cell-by-feature data in `adata.X` or other layers,
* perturbation labels in `adata.obs`,
* one or more embeddings stored in `adata.obsm`,
* an outcome feature, gene, score, or vector to test,

run a symmetric interaction test between two perturbations `treatment_1` and `treatment_2`.

The package should expose a clean API such as:

```python
import arpi

result = arpi.test_interaction(
    adata,
    treatment_1="KO_A",
    treatment_2="KO_B",
    perturbation_key="perturbation",
    control_label="control",
    embedding_key_t1="embedding_for_t1",
    embedding_key_t2="embedding_for_t2",
    outcome_key="GeneX",
    outcome_source="X",
)
```

The output should include coefficient estimates, standard errors, p-values, Wald test results, and optional diagnostic quantities.

---

## Expected Repository Structure

Create the project as an installable Python package.

Suggested structure:

```text
arpi/
├── pyproject.toml
├── README.md
├── program.md
├── src/
│   └── arpi/
│       ├── __init__.py
│       ├── api.py
│       ├── data.py
│       ├── projections.py
│       ├── regression.py
│       ├── results.py
│       ├── diagnostics.py
│       └── utils.py
├── tests/
│   ├── test_projection_scores.py
│   ├── test_regression.py
│   ├── test_api.py
│   └── test_simulation.py
└── examples/
    └── basic_usage.ipynb
```

---

## Dependencies

Use common scientific Python packages:

```toml
[project]
dependencies = [
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "anndata",
    "scikit-learn"
]
```

Optional later dependencies:

```toml
[project.optional-dependencies]
dev = ["pytest", "ruff", "black", "mypy"]
```

---

## Data Assumptions

The input object is an `AnnData` object.

### Perturbation labels

Perturbation labels are stored in:

```python
adata.obs[perturbation_key]
```

Example values:

```text
control
KO_A
KO_B
KO_C
```

For a pairwise test, define:

* control cells: `adata.obs[perturbation_key] == control_label`
* treatment 1 cells: `adata.obs[perturbation_key] == treatment_1`
* treatment 2 cells: `adata.obs[perturbation_key] == treatment_2`

Initially assume no double perturbations. Later, optionally allow double perturbation labels.

### Embeddings

Embeddings are stored in `adata.obsm`.

The user provides two embedding keys:

```python
embedding_key_t1
embedding_key_t2
```

These are arbitrary matrix-valued representations with shape:

```python
n_cells x n_embedding_dims
```

For example:

```python
adata.obsm["state_model_embedding"]
adata.obsm["scvi_latent"]
adata.obsm["custom_representation"]
```

The method should not assume how the embeddings were generated. It should only use the matrices present in `adata.obsm`.

### Outcome

Support flexible outcome extraction.

The outcome may come from:

1. `adata.X`, using a gene name from `adata.var_names`
2. `adata.layers[layer_name]`, using a gene name from `adata.var_names`
3. `adata.obs[outcome_key]`, for scalar cell-level scores
4. a user-provided array of shape `(n_cells,)`

Suggested API fields:

```python
outcome_key: str | None
outcome_source: str = "X"  # "X", "obs", or a layer key
outcome: np.ndarray | None = None
```

If `outcome` is provided directly, ignore `outcome_key` and `outcome_source`.

---

## Mathematical Method

For each pair of perturbations, define binary indicators:

```text
T1 = 1 for treatment_1, else 0
T2 = 1 for treatment_2, else 0
```

In the default single-perturbation design:

* control: `T1 = 0`, `T2 = 0`
* treatment 1: `T1 = 1`, `T2 = 0`
* treatment 2: `T1 = 0`, `T2 = 1`

Samples with other perturbations should be excluded unless explicitly requested.

---

## Step 1: Subset Relevant Cells

Create a working subset containing only:

```text
control_label, treatment_1, treatment_2
```

Return clear errors if:

* any group is missing,
* any group has fewer than `min_cells_per_group`,
* requested embeddings are missing,
* requested outcome is missing,
* embedding shape does not match `n_obs`.

Default:

```python
min_cells_per_group = 20
```

---

## Step 2: Extract Representations

Extract:

```python
Z1 = adata.obsm[embedding_key_t1]
Z2 = adata.obsm[embedding_key_t2]
```

After subsetting:

```python
Z1_sub: shape n_sub_cells x d1
Z2_sub: shape n_sub_cells x d2
```

These represent the latent spaces used to construct perturbation projection scores.

---

## Step 3: Compute Mean-Shift Directions

For treatment 2 direction:

```math
u_2 = E[Z^{(2)} | T_2 = 1] - E[Z^{(2)} | T_2 = 0]
```

For treatment 1 direction:

```math
u_1 = E[Z^{(1)} | T_1 = 1] - E[Z^{(1)} | T_1 = 0]
```

Implementation:

```python
u2 = Z2_sub[T2 == 1].mean(axis=0) - Z2_sub[T2 == 0].mean(axis=0)
u1 = Z1_sub[T1 == 1].mean(axis=0) - Z1_sub[T1 == 0].mean(axis=0)
```

Important: in the single-perturbation design, `T2 == 0` includes control and treatment 1 cells. Similarly, `T1 == 0` includes control and treatment 2 cells.

Consider providing an option:

```python
direction_reference = "not_treatment"  # default
```

Alternative future option:

```python
direction_reference = "control"
```

where:

```python
u2 = mean(Z2 | treatment_2) - mean(Z2 | control)
u1 = mean(Z1 | treatment_1) - mean(Z1 | control)
```

This may be more interpretable biologically. Implement both options if easy.

---

## Step 4: Compute Scalar Projection Scores

Compute:

```math
s_{2i} = u_2^T Z_i^{(2)}
```

```math
s_{1i} = u_1^T Z_i^{(1)}
```

Implementation:

```python
s2 = Z2_sub @ u2
s1 = Z1_sub @ u1
```

---

## Step 5: Orient Projection Scores

Ensure treatment cells have larger projection scores than comparison cells.

For `s2`:

```python
if mean(s2[T2 == 1]) < mean(s2[T2 == 0]):
    s2 = -s2
    u2 = -u2
```

For `s1`:

```python
if mean(s1[T1 == 1]) < mean(s1[T1 == 0]):
    s1 = -s1
    u1 = -u1
```

Store whether each direction was flipped.

---

## Step 6: Optional Score Normalization

Provide an option:

```python
standardize_scores = True
```

If enabled:

```python
s1 = (s1 - s1.mean()) / s1.std(ddof=1)
s2 = (s2 - s2.mean()) / s2.std(ddof=1)
```

This makes coefficients easier to compare.

If a score has near-zero variance, raise an informative error.

---

## Step 7: Fit Interaction Regression

For scalar outcome `Y`, fit:

```math
Y_i =
\beta_0
+ \beta_1 T_{1i}
+ \beta_2 T_{2i}
+ \alpha_1 s_{1i}
+ \alpha_2 s_{2i}
+ \delta_1 T_{1i}s_{2i}
+ \delta_2 T_{2i}s_{1i}
+ \varepsilon_i
```

Design matrix columns:

```text
intercept
T1
T2
s1
s2
T1:s2
T2:s1
```

Use `statsmodels.api.OLS` by default.

Support robust standard errors:

```python
cov_type = "HC3"
```

Default should be robust covariance:

```python
cov_type="HC3"
```

because single-cell data are often heteroskedastic.

---

## Step 8: Joint Wald Test

Test:

```math
H_0: \delta_1 = 0, \delta_2 = 0
```

In the fitted model, these are the coefficients for:

```text
T1:s2
T2:s1
```

Use a Wald test with 2 degrees of freedom.

Implementation with statsmodels:

```python
R = np.zeros((2, n_params))
R[0, param_index["T1:s2"]] = 1
R[1, param_index["T2:s1"]] = 1
wald = model.wald_test(R)
```

Return:

```python
wald_statistic
wald_df
wald_pvalue
```

---

## Step 9: Output Object

Create a result class, possibly a dataclass:

```python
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
```

Set:

```python
combined_delta = delta_1 + delta_2
```

Interpretation:

```text
combined_delta > 0: evidence that the two perturbation directions reinforce the outcome effect
combined_delta < 0: evidence that the directions oppose or buffer the outcome effect
```

This sign is heuristic and should be described as such.

---

## Public API

Implement one primary function:

```python
def test_interaction(
    adata,
    treatment_1: str,
    treatment_2: str,
    perturbation_key: str,
    control_label: str,
    embedding_key_t1: str,
    embedding_key_t2: str,
    outcome_key: str | None = None,
    outcome_source: str = "X",
    outcome: np.ndarray | None = None,
    direction_reference: str = "not_treatment",
    standardize_scores: bool = True,
    cov_type: str = "HC3",
    min_cells_per_group: int = 20,
) -> InteractionTestResult:
    ...
```

Also expose helper functions:

```python
compute_projection_scores(...)
build_design_matrix(...)
fit_interaction_regression(...)
wald_test_interaction(...)
```

---

## Batch Testing API

Add a function for testing many pairs and/or many outcomes:

```python
def test_many_interactions(
    adata,
    perturbation_pairs: list[tuple[str, str]],
    outcomes: list[str],
    perturbation_key: str,
    control_label: str,
    embedding_key: str | None = None,
    embedding_key_map: dict[str, str] | None = None,
    outcome_source: str = "X",
    fdr_method: str = "fdr_bh",
    **kwargs,
) -> pd.DataFrame:
    ...
```

This should return one row per perturbation pair and outcome.

Include columns:

```text
treatment_1
treatment_2
outcome
n_cells
n_control
n_treatment_1
n_treatment_2
delta_1
delta_2
combined_delta
wald_statistic
wald_pvalue
wald_qvalue
```

Use `statsmodels.stats.multitest.multipletests` for FDR correction.

---

## Handling Sparse Matrices

AnnData may contain sparse matrices.

Implement a utility:

```python
def to_dense_vector(x):
    ...
```

For a single outcome vector, convert sparse matrix slices safely:

```python
np.asarray(x).ravel()
```

or if sparse:

```python
x.toarray().ravel()
```

Embeddings in `adata.obsm` may also be sparse, but usually should be dense. Support sparse embeddings if easy.

---

## Diagnostics

Return diagnostics including:

```python
score_summary = {
    "s1_mean_control": ...,
    "s1_mean_treatment_1": ...,
    "s1_std": ...,
    "s2_mean_control": ...,
    "s2_mean_treatment_2": ...,
    "s2_std": ...,
    "u1_norm": ...,
    "u2_norm": ...,
    "s1_flipped": ...,
    "s2_flipped": ...,
}
```

Regression diagnostics:

```python
diagnostics = {
    "condition_number": ...,
    "r_squared": ...,
    "rank": ...,
    "cov_type": cov_type,
}
```

Raise warnings if:

* design matrix is rank deficient,
* condition number is very high,
* projection score has near-zero variance,
* any group has very small sample size.

---

## Optional Covariates

Add support for covariates later, but design the API with this in mind:

```python
covariate_keys: list[str] | None = None
```

If implemented now, include covariates from `adata.obs` in the regression design matrix.

Handle categorical covariates with one-hot encoding.

Future regression:

```math
Y_i =
\beta_0
+ \beta_1 T_{1i}
+ \beta_2 T_{2i}
+ \alpha_1 s_{1i}
+ \alpha_2 s_{2i}
+ \delta_1 T_{1i}s_{2i}
+ \delta_2 T_{2i}s_{1i}
+ \gamma^T X_i
+ \varepsilon_i
```

---

## Interpretation

The key scientific interpretation:

```text
The method tests whether the effect of treatment 1 varies along the representation direction associated with treatment 2, and vice versa.
```

`delta_1` answers:

```text
Does treatment 1 have a different effect in cells lying further along the treatment-2-associated state direction?
```

`delta_2` answers:

```text
Does treatment 2 have a different effect in cells lying further along the treatment-1-associated state direction?
```

The joint Wald test answers:

```text
Is there evidence that either directional treatment-effect modification exists?
```

---

## Important Caveats to Document

1. This is a projection-based test, not full reconstruction of the unobserved double perturbation.
2. Power depends on the quality of the embedding.
3. The test detects interactions aligned with perturbation-induced representation shifts.
4. If one variable is observational, such as cell type, the result should be interpreted as treatment-effect heterogeneity unless causal ignorability assumptions are justified.
5. The sign of `combined_delta` is heuristic.
6. Cross-fitting of embeddings is ideal, but this initial implementation assumes embeddings have already been generated and stored in `adata.obsm`.

---

## Simulation Test

Include a simulation test where the true interaction is known.

Simulate:

```python
n = 1000
d = 10
Z = np.random.normal(size=(n, d))
T1, T2 assigned among control, treatment_1, treatment_2
u1, u2 random directions
s1 = Z @ u1
s2 = Z @ u2
Y = beta0 + beta1*T1 + beta2*T2 + delta1*T1*s2 + delta2*T2*s1 + noise
```

Expected:

* when `delta1 = delta2 = 0`, Wald p-values should be approximately uniform,
* when either coefficient is nonzero, Wald p-values should be small with sufficient sample size.

---

## Minimal Implementation Milestones

### Milestone 1: Basic single outcome test

Implement:

* subsetting
* outcome extraction
* score construction
* regression
* Wald test
* result object

### Milestone 2: Batch outcomes

Implement many outcome genes or scores.

### Milestone 3: Covariates and diagnostics

Add covariate adjustment and warnings.

### Milestone 4: Pairwise interaction matrix

Run all pairwise perturbation combinations and return a long-format results table.

---

## First Codex Task

Ask Codex to implement Milestone 1 first.

Suggested command/prompt:

```text
Implement the package described in program.md through Milestone 1. Create an installable src-layout Python package named arpi. Implement the public function test_interaction, helper modules, dataclass result object, and pytest tests for projection score construction, regression recovery on simulated data, and basic AnnData input validation.
```

---

## Expected First Working Example

```python
import numpy as np
import pandas as pd
import anndata as ad
import arpi

n = 300
d = 5

obs = pd.DataFrame({
    "perturbation": np.repeat(["control", "KO_A", "KO_B"], 100)
})

X = np.random.normal(size=(n, 5))
adata = ad.AnnData(X=X, obs=obs)
adata.var_names = [f"Gene{i}" for i in range(5)]

embedding = np.random.normal(size=(n, d))
adata.obsm["embedding"] = embedding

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

print(result.wald_pvalue)
print(result.coefficients)
```

---

## Package Philosophy

Keep the package lightweight and explicit.

Prioritize:

* transparent statistical implementation,
* simple AnnData compatibility,
* clean result objects,
* easy extension to many perturbations,
* minimal hidden assumptions.

Avoid building neural network training into the first version. The first version should assume embeddings already exist in `adata.obsm`.
