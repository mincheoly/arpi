# Single Perturbation Prediction: GNN Loading Predictor Experiment

## Quick Reference

| Item | Path |
|------|------|
| **Input Data** | `/data/single_perturbation_benchmark/replogle/full.h5ad` |
| **Code Output** | `/home/ubuntu/Github/arpi/src/arpi/gnn_module_projection/` |
| **Results Output** | `/data/single_perturbation_benchmark/replogle/outputs/arpi/` |

## Objective

Test the core hypothesis that a GNN loading predictor operating over the ESM/AlphaFold structural prior graph outperforms the paper's linear model baseline for unseen single perturbation prediction.

## High-Level Approach

1. **Basis Factorization**: Fit sparse NMF on training perturbation responses to get basis patterns **U** and gene loadings **α_g**
2. **GNN Loading Predictor**: Train a GNN over the ESM structural prior graph to predict loadings **α_g** for unseen genes
3. **Evaluation**: Compare GNN predictions against linear baseline already in test bench using the same metrics and splits

## Dataset

**Primary dataset:**
- Location: `/data/single_perturbation_benchmark/replogle/full.h5ad`
- Format: AnnData (.h5ad) — Replogle K562 Perturb-seq data
- Contains: LFC matrix, test/train splits, gene metadata, perturbation information

**Gene features:**
- ESM-2 embeddings (1280-dim, precomputed from UniProt)
- Load from test bench or precomputed feature store

**Structural prior:**
- ESM embedding cosine similarity (threshold at ~0.7-0.8)
- Build sparse adjacency matrix A from ESM similarity

**Secondary datasets (if time permits):**
- Replogle RPE1 and Adamson for cross-dataset validation

## Stage 1: Data Preparation & ESM Structural Prior

### Dataset

The linear model baseline is already implemented in the test bench. Use its train/test split and metrics as reference.

**Data available**:
- LFC matrix V (perturbations × genes) already computed
- Test/train split from GEARS simulation already defined
- Evaluation metrics (Pearson Δ, L2 error) already computed for linear baseline

### ESM Structural Prior

```
1. Load ESM-2 embeddings for all genes (1280-dim, precomputed)
2. Build adjacency matrix A from ESM similarity:
   A_ij = cosine_similarity(ESM_i, ESM_j)
3. Threshold at T=0.7 (keep top ~20-30 neighbors per gene)
4. Optionally: combine with AlphaFold pairwise predictions if available
   - Weight: A = 0.5 * ESM_sim + 0.5 * (AlphaFold_confidence > threshold)
5. Store A as sparse matrix for efficient GNN operations
```

## Stage 2: Sparse NMF Factorization

### Basis Pattern Discovery

```
Input: V (perturbations × genes), structural prior A
Output: U (K_modules × genes), α (perturbations × K_modules)

Objective:
  L_single = ||V - α U||²_F
  + λ_sparse * ||α||_1                    [sparsity on loadings]
  + λ_diverse * Σ_{k≠k'} (u_k^T u_k')²   [basis diversity]
  + λ_smooth * U^T L_A U                  [graph Laplacian smoothness]

where L_A is the graph Laplacian of A.

Implementation:
  - Initialize U with standard NMF (e.g., sklearn.decomposition.NMF)
  - Add graph smoothness regularizer via penalty term
  - Fit with alternating least squares or gradient descent
  - λ_sparse: tune to get ~2-3 modules per perturbation on average
  - λ_smooth: weight to balance reconstruction vs. graph consistency
  - K_modules: start with 10 (matching PCA rank), test 5, 10, 15, 20

Output:
  - Save U (K_modules × genes)
  - Save α_train (n_train_perturbations × K_modules)
```

### Validation of Factorization

```
Check that the factorization captures meaningful structure:
1. Reconstruction error: ||V_train - α_train U||² / ||V_train||²
   - Should be ~10-20% relative error (NMF trades some accuracy for interpretability)
2. Sparsity: fraction of α entries < 0.01 per perturbation
   - Target: 70-80% sparsity
3. Module correlation: check if modules with correlated U vectors correspond to 
   genes in the same pathway (GO enrichment, STRING edge density)
```

## Stage 3: GNN Loading Predictor

### Architecture

```
Input: Gene features φ_g (ESM-2, 1280-dim) + structural graph A
Output: Predicted loadings α̂_g (K_modules-dim)

Network:
  1. Graph neural network over A
     - Node features: φ_g (ESM embeddings)
     - Graph adjacency: A (binary or weighted, sparse)
     - Architecture: GCN or GAT with 2-3 layers
     - Hidden dim: 128-256
  
  2. Per-gene output: MLP(GNN output) → R^K_modules
     - Use ReLU + output layer
     - Add softplus or ReLU to ensure non-negative loadings (biological constraint)
  
  3. Loss function:
     L_transfer = ||α̂_g - α_train[g]||² for all training genes g
     
     Optional regularization:
     + λ_L1 * ||α̂_g||_1 [encourage sparsity in predictions too]

Hyperparameters to tune:
  - GCN vs GAT (try both)
  - Number of layers: 2-4
  - Hidden dimension: 128, 256
  - Learning rate: 1e-3 to 1e-4
  - Batch size: full graph (not minibatches, since graph is sparse)
  - Dropout: 0.1-0.3 on graph layers
```

### Training

```
Split training genes into:
  - Fit set: ~60% of training genes (used to fit GNN)
  - Validation set: ~20% of training genes (hyperparameter tuning)
  - Held-out training genes: ~20% (evaluate interpolation quality on seen genes)

Train for 100-300 epochs, early stopping on validation loss

At inference for unseen genes:
  - Forward pass through GNN to get α̂_g
  - Predict LFC: ŷ = U^T α̂_g
```

### Key Assumption Being Tested

The GNN should learn that genes with similar ESM embeddings and graph neighborhoods tend to have similar loadings **α_g**. This is the core structural hypothesis: perturbation axes can be generalized from sequence/structure similarity.

## Stage 4: Evaluation

### Metrics (matching the paper)

For each test perturbation g:

```
1. Pearson Δ = Pearson(ŷ, y_true) on top 1000 expressed genes
   - Robust to scale differences, measures direction agreement
   
2. L2 error on top 1000 genes
   - sqrt(mean((ŷ - y_true)²))
   
3. Spearman ρ on top 1000 genes
   - Rank correlation (robust to outliers)
   
4. Top-k genes: accuracy of identifying top 20 upregulated/downregulated
   - Recall@20
```

### Evaluation of GNN Loading Predictor

```
Model: GNN Loading Predictor
  - Basis patterns U from NMF (fixed, not retrained)
  - Loadings predicted by GNN: ŷ = U^T GNN(φ_g, A)
  
Report for held-out test set:
  - Median Pearson Δ
  - 95th percentile
  - Compare against linear baseline from test bench
  
Breakdown by perturbation difficulty:
  - "Easy": genes similar to training genes (high ESM similarity to training set)
  - "Hard": genes dissimilar to training genes (low ESM similarity)
  - Expected: GNN should show bigger advantage on hard cases
  - Plot: performance vs. distance from training distribution
```

### Visualization

```
1. Scatter plot: Linear baseline Δ vs. GNN Loading model Δ
   - Diagonal line: no difference
   - Points above diagonal: GNN wins
   - Annotate with gene names to identify where GNN helps most

2. Performance vs. "distance from training distribution"
   - X-axis: min ESM cosine similarity to any training gene
   - Y-axis: Pearson Δ
   - Two curves: Linear baseline and GNN Loading
   - Expect: GNN advantage increases with distance

3. Module interpretability (if time permits)
   - Top genes loading onto each module (top 10-20 per module)
   - GO enrichment of top-loading genes per module
   - Check if modules correspond to known pathways/functions
```

## Reproducibility Checklist

```
[ ] Use test bench's train/test split (GEARS simulation)
[ ] Use same gene set as evaluation (top 1000 expressed genes)
[ ] Report results on both random seeds
[ ] Match evaluation metrics exactly (Pearson Δ is primary metric)
[ ] Save and version:
    - Trained U matrix (basis patterns)
    - Trained α_train (training perturbation loadings)
    - GNN model weights
    - Predictions on all test sets
    - Hyperparameter log
```

## Expected Outcomes & Success Criteria

### Realistic targets

The goal is to beat the linear baseline already implemented in the test bench on held-out perturbations.

```
Success criteria (our method vs. linear baseline):
  - Median Pearson Δ on held-out test set ≥ linear baseline + 0.02-0.05
    (small but meaningful improvement, accounting for variance)
  - Larger advantage on "hard" perturbations (genes dissimilar to training set)
    - GNN should show positive delta relative to linear baseline on these
  - Consistent across both random seeds (low variance in improvement)
  - No catastrophic failure on "easy" cases
    - Should match or exceed linear on genes similar to training set
```

### Diagnostic value if we don't beat linear

Even if we don't improve on median performance, valuable diagnostics:
- Does the GNN learn meaningful gene neighborhoods? (inspect attention weights and gradients)
- Do perturbations with similar ESM embeddings have similar predicted loadings? (check if α̂ is smooth over graph)
- Is the NMF factorization too lossy? (high reconstruction error → try higher K)
- Is the graph prior insufficient? (check if ESM similarity correlates with functional effects)
- Are we overfitting the loading predictor? (compare train vs. validation error)

## Implementation Notes for Claude Code

### File Structure & Paths

**Code repository:**
- Location: `/home/ubuntu/Github/arpi/src/arpi/perturbation_score_regression/`
- Main module: `module_projection.py`
- This is where all code should be saved

**Output directory:**
- Location: `/data/single_perturbation_benchmark/replogle/outputs/arpi/`
- Save all results here:
  - `nmf_basis_patterns_U.npy` — basis patterns U (K_modules × genes)
  - `nmf_loadings_train_alpha.npy` — training loadings α_train (n_perturbations × K_modules)
  - `nmf_params.json` — NMF hyperparameters and settings
  - `gnn_model_weights.pt` — trained GNN model
  - `gnn_predictions_test.npy` — GNN predictions on test set
  - `evaluation_results.json` — metrics (Pearson Δ, L2, etc.)
  - `evaluation_plots.png` — scatter plots, performance vs. distance, etc.
  - `module_gene_assignments.csv` — top genes per module for interpretability

**Input data:**
- Test bench location: `/data/single_perturbation_benchmark/replogle/full.h5ad`
- Load via: `adata = anndata.read_h5ad('/data/single_perturbation_benchmark/replogle/full.h5ad')`

### Key Functions to Implement

**In `module_projection.py`:**

```python
# Data loading & preprocessing
def load_replogle_h5ad(path: str) -> Tuple[np.ndarray, np.ndarray, List[str], Dict]:
    """
    Load Replogle K562 data from h5ad.
    Returns: LFC matrix V, test/train split masks, gene names, metadata
    """
    
def build_esm_graph(gene_names: List[str], embeddings: np.ndarray, 
                    threshold: float = 0.7) -> scipy.sparse.csr_matrix:
    """
    Build sparse adjacency matrix A from ESM embeddings via cosine similarity.
    Args:
        gene_names: list of gene names (for indexing)
        embeddings: (n_genes, 1280) ESM-2 embeddings
        threshold: keep top-k neighbors (or threshold on similarity)
    Returns: sparse adjacency matrix A (n_genes × n_genes)
    """

# NMF factorization with graph smoothness
class SparseNMFWithGraphPrior:
    """
    Sparse NMF with graph Laplacian smoothness regularization.
    
    Objective:
        L = ||V - α U||²_F 
        + λ_sparse * ||α||_1
        + λ_diverse * Σ_k ||u_k||_2²  [optional: encourage small basis patterns]
        + λ_smooth * tr(U^T L_A U)      [graph smoothness on basis patterns]
    """
    
    def __init__(self, n_components: int = 10, 
                 lambda_sparse: float = 0.01,
                 lambda_smooth: float = 0.1,
                 lambda_diverse: float = 0.01):
        pass
    
    def fit(self, V: np.ndarray, A: scipy.sparse.csr_matrix) -> None:
        """
        Fit NMF to V with graph Laplacian regularization from A.
        """
        pass
    
    def get_basis_patterns(self) -> np.ndarray:
        """Returns U (n_components × n_genes)"""
        pass
    
    def get_loadings(self) -> np.ndarray:
        """Returns α (n_perturbations × n_components)"""
        pass
    
    def reconstruct(self) -> np.ndarray:
        """Returns reconstructed V_approx = α @ U"""
        pass

# GNN loading predictor
class GNNLoadingPredictor(torch.nn.Module):
    """
    GNN that predicts module loadings α_g from gene features and graph structure.
    
    Architecture:
        - Input: gene embeddings φ_g (1280-dim ESM) + graph A
        - GCN/GAT layers with message passing
        - Output: loadings α̂_g (K_modules-dim)
    """
    
    def __init__(self, input_dim: int = 1280, 
                 output_dim: int = 10,
                 hidden_dim: int = 256,
                 n_layers: int = 2,
                 architecture: str = 'gcn'):
        pass
    
    def forward(self, gene_embeddings: torch.Tensor, 
                adjacency: torch.sparse.FloatTensor) -> torch.Tensor:
        """
        Returns predicted loadings shape (n_genes, output_dim)
        """
        pass

def train_gnn_loading_predictor(
    gnn: GNNLoadingPredictor,
    gene_embeddings: np.ndarray,
    adjacency: scipy.sparse.csr_matrix,
    alpha_train: np.ndarray,
    train_gene_indices: np.ndarray,
    val_gene_indices: np.ndarray,
    n_epochs: int = 200,
    learning_rate: float = 1e-3
) -> Dict:
    """
    Train GNN to predict α_train[g] from gene features and graph.
    
    Returns: training history, final model weights
    """
    pass

# Evaluation
def compute_perturbation_metrics(y_pred: np.ndarray, 
                                y_true: np.ndarray,
                                top_k: int = 1000) -> Dict[str, float]:
    """
    Compute Pearson Δ, L2, Spearman ρ, Recall@20.
    Returns: dict of metrics
    """
    pass

def compare_vs_linear_baseline(
    gnn_predictions: np.ndarray,
    linear_predictions: np.ndarray,
    y_true: np.ndarray,
    test_gene_indices: np.ndarray
) -> Tuple[Dict, matplotlib.figure.Figure]:
    """
    Compare GNN vs linear baseline.
    Returns: metrics dict, figure with scatter plot and curves
    """
    pass
```

### Data Format & Assumptions

```
Input: /data/single_perturbation_benchmark/replogle/full.h5ad (AnnData object)

Expected structure:
  adata.X — expression matrix (cells × genes, likely log-normalized)
  adata.obs — cell-level metadata including:
    - 'perturbation': which gene was perturbed (or 'control')
    - 'split': 'train' or 'test' (GEARS simulation split)
  adata.var — gene-level metadata including:
    - 'gene_name': gene symbol
    - (possibly) 'esm_embedding': precomputed ESM-2 embedding (1280-dim)
  
Derived quantities:
  V — LFC matrix (n_perturbations × n_genes)
    - Compute as: mean(adata[adata.obs.perturbation == g].X) - mean(adata[adata.obs.perturbation == 'control'].X)
  test_gene_indices — which perturbations are in test split
  train_gene_indices — which perturbations are in train split

Memory requirements:
  - LFC matrix V: ~20,000 genes × 400 perturbations = 32 MB (float32)
  - ESM embeddings: ~20,000 genes × 1,280 dim = 102 MB
  - ESM similarity matrix: sparse (top-30 neighbors) ~1.5 GB worst case
  - Total: ~2-3 GB (fits in memory)
```

## Timeline

```
Stage 1 (ESM graph construction): ~30 min - 1 hour
  - Load ESM embeddings, compute similarity, build sparse adjacency matrix
  
Stage 2 (NMF factorization): ~2-3 hours
  - Implement or adapt sparse NMF with graph Laplacian regularization
  - Hyperparameter tuning (λ_sparse, λ_smooth, K_modules)
  
Stage 3 (GNN training): ~2-4 hours
  - Build GNN architecture (GCN/GAT)
  - Train loading predictor on training genes
  - Hyperparameter tuning
  
Stage 4 (evaluation): ~1-2 hours
  - Inference on test set
  - Metric computation, comparison with linear baseline
  - Visualization
  
Total: ~6-10 hours of Claude Code time
```

## Next Steps After This Experiment

If GNN outperforms linear:
- Test double perturbation interaction prediction with bilinear model
- Evaluate cross-context transfer (K562 → RPE1)
- Investigate which ESM-derived neighborhoods are most predictive

If GNN underperforms:
- Debug: inspect what the GNN is learning about the graph
- Try alternative graph priors (AlphaFold, combined ESM+AF)
- Test if NMF factorization is the bottleneck (compare to PCA)
- Consider whether GNN over individual genes is the right abstraction