#!/usr/bin/env python3
"""GNN module projection experiment for Replogle single perturbations.

This module implements the first ARPI GNN-loading experiment described in this
directory's AGENTS.md.  It is intentionally self-contained so the method can be
run as a script before the surrounding package API settles.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import tomllib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import NMF, PCA
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity


CONTROL = "non-targeting"
DEFAULT_ADATA = Path("/data/single_perturbation_benchmark/replogle/replogle.h5ad")
DEFAULT_SMALL_ADATA = Path("/data/single_perturbation_benchmark/replogle/replogle_small.h5ad")
DEFAULT_CONFIG_ROOT = Path(
    "/home/ubuntu/Github/greater-than-parts/src/components/"
    "single_perturbation_benchmark/replogle/configs"
)
DEFAULT_EMBEDDINGS = Path("/data/paper_replication/pretrained/SE-600M/protein_embeddings.pt")
DEFAULT_OUTPUT_ROOT = Path(
    "/data/single_perturbation_benchmark/replogle/outputs/arpi/gnn_module_projection"
)
DEFAULT_HF_ROOT = Path(
    "/data/single_perturbation_benchmark/replogle/outputs/pretrained_state/fewshot/fewshot"
)
CELL_LINES = ("hepg2", "jurkat", "k562", "rpe1")
_PSEUDOBULK_CACHE: dict[
    tuple[str, int | None, tuple[str, ...] | None],
    tuple[pd.DataFrame, np.ndarray, list[str]],
] = {}


@dataclass(frozen=True)
class ExperimentConfig:
    fold: str
    mode: str
    adata_path: str
    toml_path: str
    embeddings_path: str
    output_dir: str
    n_components: int
    top_k_neighbors: int
    similarity_threshold: float
    hidden_dim: int
    n_layers: int
    dropout: float
    epochs: int
    learning_rate: float
    weight_decay: float
    ridge_alpha: float
    l1_alpha: float
    l1_ratio: float
    chunk_size: int
    seed: int
    max_train_conditions: int | None
    max_test_conditions: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", default="k562", choices=(*CELL_LINES, "all"))
    parser.add_argument("--mode", default="smoke", choices=("smoke", "full", "synthetic"))
    parser.add_argument("--adata", type=Path, default=None)
    parser.add_argument("--toml", type=Path, default=None)
    parser.add_argument("--config-root", type=Path, default=DEFAULT_CONFIG_ROOT)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--hf-root", type=Path, default=DEFAULT_HF_ROOT)
    parser.add_argument(
        "--all-expression-genes",
        action="store_true",
        help="Use all expression genes instead of the canonical Cell-Eval var_dims genes.",
    )
    parser.add_argument("--n-components", type=int, default=10)
    parser.add_argument("--top-k-neighbors", type=int, default=30)
    parser.add_argument("--similarity-threshold", type=float, default=0.0)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ridge-alpha", type=float, default=10.0)
    parser.add_argument("--l1-alpha", type=float, default=0.005)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-train-conditions", type=int, default=None)
    parser.add_argument("--max-test-conditions", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def canonical_genes(var_dims_path: Path) -> list[str]:
    with var_dims_path.open("rb") as handle:
        var_dims = pickle.load(handle)
    genes = [str(g) for g in var_dims["gene_names"]]
    if not genes:
        raise ValueError(f"No gene_names found in {var_dims_path}")
    return genes


def split_for(
    cell_line: str,
    perturbation: str,
    config: dict[str, Any],
    dataset_name: str = "replogle",
) -> str:
    if perturbation == CONTROL:
        return "train"
    fewshot = config.get("fewshot", {})
    section = fewshot.get(f"{dataset_name}.{cell_line}", {})
    if perturbation in set(section.get("test", [])):
        return "test"
    if perturbation in set(section.get("val", [])):
        return "val"
    return "train"


def dense_block(block: Any) -> np.ndarray:
    if sparse.issparse(block):
        return block.toarray()
    return np.asarray(block)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def pseudobulk_replogle(
    adata_path: Path,
    chunk_size: int,
    gene_limit: int | None = None,
    target_genes: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Return mean expression for every observed (cell_line, perturbation)."""
    cache_key = (str(adata_path), gene_limit, tuple(target_genes) if target_genes else None)
    if cache_key in _PSEUDOBULK_CACHE:
        groups, means, gene_names = _PSEUDOBULK_CACHE[cache_key]
        return groups.copy(), means, list(gene_names)

    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        all_gene_names = [str(g) for g in adata.var_names]
        if target_genes is not None:
            index = pd.Index(all_gene_names)
            gene_idx = index.get_indexer(target_genes)
            if np.any(gene_idx < 0):
                missing = [target_genes[i] for i in np.flatnonzero(gene_idx < 0)[:20]]
                raise KeyError(f"Input AnnData is missing target genes: {missing}")
            gene_idx = gene_idx.astype(np.int64)
            gene_names = list(target_genes)
        else:
            gene_names = all_gene_names
            gene_idx = np.arange(adata.n_vars, dtype=np.int64)
        if gene_limit is not None and target_genes is None:
            gene_idx = gene_idx[: min(gene_limit, len(gene_idx))]
            gene_names = gene_names[: len(gene_idx)]

        obs = adata.obs[["cell_line", "gene"]].copy()
        obs["cell_line"] = obs["cell_line"].astype(str)
        obs["gene"] = obs["gene"].astype(str)
        groups = obs[["cell_line", "gene"]].drop_duplicates().reset_index(drop=True)
        group_index = {
            (row.cell_line, row.gene): idx for idx, row in groups.iterrows()
        }
        group_ids = np.array(
            [group_index[key] for key in zip(obs["cell_line"], obs["gene"])],
            dtype=np.int64,
        )

        sums = np.zeros((len(groups), len(gene_idx)), dtype=np.float64)
        counts = np.zeros(len(groups), dtype=np.int64)
        for start in range(0, adata.n_obs, chunk_size):
            end = min(start + chunk_size, adata.n_obs)
            block = dense_block(adata.X[start:end])[:, gene_idx].astype(np.float64, copy=False)
            ids = group_ids[start:end]
            for gid in np.unique(ids):
                mask = ids == gid
                sums[gid] += block[mask].sum(axis=0)
                counts[gid] += int(mask.sum())
            print(f"pseudobulked {end}/{adata.n_obs} cells", flush=True)

        if np.any(counts == 0):
            raise ValueError("Encountered empty pseudobulk groups")
        groups["n_cells"] = counts
        result = (groups, (sums / counts[:, None]).astype(np.float32), gene_names)
        _PSEUDOBULK_CACHE[cache_key] = result
        return groups.copy(), result[1], list(gene_names)
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()


def assign_splits(groups: pd.DataFrame, toml_config: dict[str, Any]) -> pd.DataFrame:
    groups = groups.copy()
    groups["split"] = [
        split_for(cell_line, pert, toml_config)
        for cell_line, pert in zip(groups["cell_line"].to_numpy(), groups["gene"].to_numpy())
    ]
    return groups


def compute_deltas(groups: pd.DataFrame, means: np.ndarray) -> np.ndarray:
    baselines: dict[str, np.ndarray] = {}
    for cell_line in sorted(groups["cell_line"].unique()):
        mask = (groups["cell_line"].to_numpy() == cell_line) & (
            groups["gene"].to_numpy() == CONTROL
        )
        rows = np.flatnonzero(mask)
        if len(rows) == 0:
            raise ValueError(f"No {CONTROL!r} control for cell_line={cell_line}")
        baselines[str(cell_line)] = means[rows[0]]
    baseline_matrix = np.vstack([baselines[str(c)] for c in groups["cell_line"].to_numpy()])
    return (means - baseline_matrix).astype(np.float32)


def subset_expression_genes(
    means: np.ndarray,
    expression_genes: list[str],
    target_genes: list[str],
) -> tuple[np.ndarray, list[str]]:
    index = pd.Index(expression_genes)
    positions = index.get_indexer(target_genes)
    if np.any(positions < 0):
        missing = [target_genes[i] for i in np.flatnonzero(positions < 0)[:20]]
        raise KeyError(f"Pseudobulk expression is missing target genes: {missing}")
    return means[:, positions].astype(np.float32, copy=False), list(target_genes)


def condition_masks(
    groups: pd.DataFrame,
    max_train_conditions: int | None,
    max_test_conditions: int | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    split = groups["split"].to_numpy()
    gene = groups["gene"].to_numpy()
    train_rows = np.flatnonzero((split == "train") & (gene != CONTROL))
    test_rows = np.flatnonzero(split == "test")
    rng = np.random.default_rng(seed)
    if max_train_conditions is not None and len(train_rows) > max_train_conditions:
        train_rows = np.sort(rng.choice(train_rows, max_train_conditions, replace=False))
    if max_test_conditions is not None and len(test_rows) > max_test_conditions:
        test_rows = np.sort(rng.choice(test_rows, max_test_conditions, replace=False))
    if len(train_rows) < 4 or len(test_rows) < 1:
        raise ValueError(
            f"Need at least 4 train and 1 test conditions, got "
            f"{len(train_rows)} train and {len(test_rows)} test"
        )
    return train_rows, test_rows


def load_embedding_dict(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".pt":
        import torch

        try:
            obj = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            obj = torch.load(path, map_location="cpu")
        if not isinstance(obj, dict):
            raise TypeError(f"Expected dict in {path}, got {type(obj)}")
        return {
            str(key): value.detach().cpu().numpy().astype(np.float32)
            if hasattr(value, "detach")
            else np.asarray(value, dtype=np.float32)
            for key, value in obj.items()
        }
    if suffix in {".pkl", ".pickle"}:
        with path.open("rb") as handle:
            obj = pickle.load(handle)
        if not isinstance(obj, dict):
            raise TypeError(f"Expected dict in {path}, got {type(obj)}")
        return {str(k): np.asarray(v, dtype=np.float32) for k, v in obj.items()}
    raise ValueError(f"Unsupported embeddings file suffix: {path.suffix}")


def aligned_embeddings(
    gene_names: list[str],
    embedding_dict: dict[str, np.ndarray],
) -> tuple[list[str], np.ndarray]:
    available = [gene for gene in gene_names if gene in embedding_dict]
    if not available:
        raise ValueError("No perturbation genes have embeddings")
    matrix = np.vstack([embedding_dict[gene] for gene in available]).astype(np.float32)
    return available, matrix


def build_esm_graph(
    embeddings: np.ndarray,
    top_k: int = 30,
    threshold: float = 0.0,
) -> sparse.csr_matrix:
    """Build a symmetric sparse cosine graph with self-loops."""
    n = embeddings.shape[0]
    if n == 1:
        return sparse.eye(1, format="csr", dtype=np.float32)
    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norm, 1e-12)
    top_k = max(1, min(top_k, n - 1))
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    block_size = 512
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        sim = normalized[start:end] @ normalized.T
        local = np.arange(start, end)
        sim[np.arange(end - start), local] = -np.inf
        idx = np.argpartition(-sim, kth=top_k - 1, axis=1)[:, :top_k]
        row_sim = np.take_along_axis(sim, idx, axis=1)
        for i, (neighbors, weights) in enumerate(zip(idx, row_sim)):
            src = start + i
            keep = np.isfinite(weights) & (weights >= threshold)
            for dst, weight in zip(neighbors[keep], weights[keep]):
                rows.append(src)
                cols.append(int(dst))
                vals.append(float(max(weight, 0.0)))
    graph = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
    graph = graph.maximum(graph.T)
    graph = graph + sparse.eye(n, format="csr", dtype=np.float32)
    return graph.tocsr()


def normalize_adjacency(adjacency: sparse.csr_matrix) -> sparse.coo_matrix:
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    d_inv = sparse.diags(inv_sqrt.astype(np.float32))
    return (d_inv @ adjacency @ d_inv).tocoo().astype(np.float32)


class SparseSignedNMF:
    """NMF over positive/negative effect channels for signed perturbation deltas."""

    def __init__(
        self,
        n_components: int = 10,
        alpha: float = 0.005,
        l1_ratio: float = 0.5,
        seed: int = 1,
        max_iter: int = 800,
    ) -> None:
        self.n_components = n_components
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.seed = seed
        self.max_iter = max_iter
        self.model: NMF | None = None
        self.loadings_: np.ndarray | None = None
        self.basis_: np.ndarray | None = None
        self.extended_basis_: np.ndarray | None = None

    def fit(self, deltas: np.ndarray) -> "SparseSignedNMF":
        signed = np.concatenate([np.maximum(deltas, 0.0), np.maximum(-deltas, 0.0)], axis=1)
        n_components = max(1, min(self.n_components, min(signed.shape) - 1))
        self.model = NMF(
            n_components=n_components,
            init="nndsvda",
            random_state=self.seed,
            max_iter=self.max_iter,
            alpha_W=self.alpha,
            alpha_H=self.alpha,
            l1_ratio=self.l1_ratio,
        )
        self.loadings_ = self.model.fit_transform(signed).astype(np.float32)
        self.extended_basis_ = self.model.components_.astype(np.float32)
        n_genes = deltas.shape[1]
        self.basis_ = (
            self.extended_basis_[:, :n_genes] - self.extended_basis_[:, n_genes:]
        ).astype(np.float32)
        return self

    def reconstruct(self, loadings: np.ndarray | None = None) -> np.ndarray:
        if self.basis_ is None or self.loadings_ is None:
            raise RuntimeError("NMF has not been fit")
        alpha = self.loadings_ if loadings is None else loadings
        return (alpha @ self.basis_).astype(np.float32)


class PCABasis:
    """Centered PCA/SVD basis over signed perturbation deltas."""

    def __init__(self, n_components: int = 10, seed: int = 1) -> None:
        self.n_components = n_components
        self.seed = seed
        self.model: PCA | None = None
        self.loadings_: np.ndarray | None = None
        self.basis_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None

    def fit(self, deltas: np.ndarray) -> "PCABasis":
        n_components = max(1, min(self.n_components, min(deltas.shape) - 1))
        self.model = PCA(n_components=n_components, random_state=self.seed)
        self.loadings_ = self.model.fit_transform(deltas).astype(np.float32)
        self.basis_ = self.model.components_.astype(np.float32)
        self.mean_ = self.model.mean_.astype(np.float32)
        return self

    def reconstruct(self, loadings: np.ndarray | None = None) -> np.ndarray:
        if self.basis_ is None or self.loadings_ is None or self.mean_ is None:
            raise RuntimeError("PCA basis has not been fit")
        alpha = self.loadings_ if loadings is None else loadings
        return (alpha @ self.basis_ + self.mean_).astype(np.float32)


def cell_line_matrix(cell_lines: list[str]) -> tuple[list[str], np.ndarray]:
    unique = sorted(set(cell_lines))
    index = {name: i for i, name in enumerate(unique)}
    one_hot = np.zeros((len(cell_lines), len(unique)), dtype=np.float32)
    for row, name in enumerate(cell_lines):
        one_hot[row, index[name]] = 1.0
    return unique, one_hot


def nearest_train_similarity(
    embeddings: np.ndarray,
    gene_index: dict[str, int],
    train_genes: list[str],
    test_genes: list[str],
) -> np.ndarray:
    train_idx = [gene_index[g] for g in train_genes if g in gene_index]
    test_idx = [gene_index[g] for g in test_genes if g in gene_index]
    if not train_idx or not test_idx:
        return np.full(len(test_genes), np.nan, dtype=np.float32)
    sim = cosine_similarity(embeddings[test_idx], embeddings[train_idx])
    best_by_gene = dict(zip([test_genes[i] for i, g in enumerate(test_genes) if g in gene_index], sim.max(axis=1)))
    return np.asarray([best_by_gene.get(g, np.nan) for g in test_genes], dtype=np.float32)


def torch_sparse_from_scipy(matrix: sparse.coo_matrix) -> Any:
    import torch

    indices = np.vstack([matrix.row, matrix.col]).astype(np.int64)
    values = matrix.data.astype(np.float32)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=matrix.shape,
        dtype=torch.float32,
    ).coalesce()


def _torch_module() -> Any:
    import torch

    return torch


try:
    _torch_for_class = _torch_module()
except Exception:
    _torch_for_class = None


if _torch_for_class is not None:

    class GNNLoadingPredictor(_torch_for_class.nn.Module):
        def __init__(
            self,
            input_dim: int,
            condition_dim: int,
            output_dim: int,
            hidden_dim: int,
            n_layers: int,
            dropout: float,
        ) -> None:
            super().__init__()
            self.dropout = dropout
            dims = [input_dim, *([hidden_dim] * max(1, n_layers))]
            self.gcn_layers = _torch_for_class.nn.ModuleList(
                _torch_for_class.nn.Linear(dims[i], dims[i + 1])
                for i in range(len(dims) - 1)
            )
            self.head = _torch_for_class.nn.Sequential(
                _torch_for_class.nn.Linear(hidden_dim + condition_dim, hidden_dim),
                _torch_for_class.nn.ReLU(),
                _torch_for_class.nn.Dropout(dropout),
                _torch_for_class.nn.Linear(hidden_dim, output_dim),
                _torch_for_class.nn.Softplus(),
            )

        def forward(
            self,
            features: Any,
            adjacency: Any,
            gene_indices: Any,
            condition_features: Any,
        ) -> Any:
            hidden = features
            for layer_idx, layer in enumerate(self.gcn_layers):
                hidden = _torch_for_class.sparse.mm(adjacency, hidden)
                hidden = layer(hidden)
                if layer_idx < len(self.gcn_layers) - 1:
                    hidden = _torch_for_class.relu(hidden)
                    hidden = _torch_for_class.nn.functional.dropout(
                        hidden, p=self.dropout, training=self.training
                    )
            selected = hidden[gene_indices]
            return self.head(_torch_for_class.cat([selected, condition_features], dim=1))

else:

    class GNNLoadingPredictor:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            raise ImportError("GNNLoadingPredictor requires PyTorch")


def train_gnn_loading_predictor(
    embeddings: np.ndarray,
    adjacency: sparse.csr_matrix,
    train_gene_indices: np.ndarray,
    train_condition_features: np.ndarray,
    alpha_train: np.ndarray,
    cfg: ExperimentConfig,
    output_dim: int,
) -> tuple[Any, dict[str, list[float]]]:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GNNLoadingPredictor(
        input_dim=embeddings.shape[1],
        condition_dim=train_condition_features.shape[1],
        output_dim=output_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        dropout=cfg.dropout,
    ).to(device)
    features = torch.from_numpy(embeddings.astype(np.float32)).to(device)
    adj = torch_sparse_from_scipy(normalize_adjacency(adjacency)).to(device)
    genes = torch.from_numpy(train_gene_indices.astype(np.int64)).to(device)
    cond = torch.from_numpy(train_condition_features.astype(np.float32)).to(device)
    target = torch.from_numpy(alpha_train.astype(np.float32)).to(device)

    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(train_gene_indices))
    val_size = max(1, int(round(len(order) * 0.15)))
    val_pos = np.sort(order[:val_size])
    fit_pos = np.sort(order[val_size:])
    if len(fit_pos) == 0:
        fit_pos = val_pos
    fit_pos_t = torch.from_numpy(fit_pos.astype(np.int64)).to(device)
    val_pos_t = torch.from_numpy(val_pos.astype(np.int64)).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_state: dict[str, Any] | None = None
    best_val = math.inf
    stale = 0
    patience = max(20, cfg.epochs // 5)
    for _epoch in range(cfg.epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(features, adj, genes, cond)
        loss = torch.nn.functional.mse_loss(pred[fit_pos_t], target[fit_pos_t])
        loss = loss + 1e-4 * pred[fit_pos_t].abs().mean()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_eval = model(features, adj, genes, cond)
            train_loss = torch.nn.functional.mse_loss(
                pred_eval[fit_pos_t], target[fit_pos_t]
            ).item()
            val_loss = torch.nn.functional.mse_loss(
                pred_eval[val_pos_t], target[val_pos_t]
            ).item()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def predict_gnn_loadings(
    model: Any,
    embeddings: np.ndarray,
    adjacency: sparse.csr_matrix,
    gene_indices: np.ndarray,
    condition_features: np.ndarray,
) -> np.ndarray:
    import torch

    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        pred = model(
            torch.from_numpy(embeddings.astype(np.float32)).to(device),
            torch_sparse_from_scipy(normalize_adjacency(adjacency)).to(device),
            torch.from_numpy(gene_indices.astype(np.int64)).to(device),
            torch.from_numpy(condition_features.astype(np.float32)).to(device),
        )
    return pred.detach().cpu().numpy().astype(np.float32)


def compute_perturbation_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    gene_mask: np.ndarray,
    recall_k: int = 20,
) -> dict[str, float]:
    pred = np.asarray(y_pred[gene_mask], dtype=np.float64)
    true = np.asarray(y_true[gene_mask], dtype=np.float64)
    if pred.size < 2 or np.std(pred) == 0 or np.std(true) == 0:
        pearson = np.nan
        spearman = np.nan
    else:
        pearson = float(pearsonr(pred, true).statistic)
        spearman = float(spearmanr(pred, true).statistic)
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    k = min(recall_k, pred.size)
    if k == 0:
        recall = np.nan
    else:
        true_top = set(np.argpartition(-np.abs(true), kth=k - 1)[:k])
        pred_top = set(np.argpartition(-np.abs(pred), kth=k - 1)[:k])
        recall = float(len(true_top & pred_top) / k)
    return {
        "pearson": pearson,
        "spearman": spearman,
        "rmse": rmse,
        "recall_at_20": recall,
    }


def top_expressed_mask(means: np.ndarray, groups: pd.DataFrame, fold: str, n_top: int) -> np.ndarray:
    control_rows = np.flatnonzero(
        (groups["cell_line"].to_numpy() == fold) & (groups["gene"].to_numpy() == CONTROL)
    )
    if len(control_rows) == 0:
        control_rows = np.flatnonzero(groups["gene"].to_numpy() == CONTROL)
    expression = means[control_rows].mean(axis=0)
    n_top = min(n_top, expression.size)
    keep = np.argpartition(-expression, kth=n_top - 1)[:n_top]
    mask = np.zeros(expression.size, dtype=bool)
    mask[keep] = True
    return mask


def fit_linear_baseline(
    embeddings: np.ndarray,
    gene_indices: np.ndarray,
    condition_features: np.ndarray,
    alpha_train: np.ndarray,
    cfg: ExperimentConfig,
) -> Ridge:
    features = np.hstack([embeddings[gene_indices], condition_features]).astype(np.float32)
    model = Ridge(alpha=cfg.ridge_alpha, fit_intercept=True)
    model.fit(features, alpha_train)
    return model


def fit_feature_ridge(
    feature_matrix: np.ndarray,
    target: np.ndarray,
    cfg: ExperimentConfig,
) -> Ridge:
    model = Ridge(alpha=cfg.ridge_alpha, fit_intercept=True)
    model.fit(feature_matrix.astype(np.float32), target.astype(np.float32))
    return model


def predict_linear_baseline(
    model: Ridge,
    embeddings: np.ndarray,
    gene_indices: np.ndarray,
    condition_features: np.ndarray,
) -> np.ndarray:
    features = np.hstack([embeddings[gene_indices], condition_features]).astype(np.float32)
    return np.maximum(model.predict(features), 0.0).astype(np.float32)


def predict_feature_ridge(
    model: Ridge,
    feature_matrix: np.ndarray,
    nonnegative: bool = False,
) -> np.ndarray:
    pred = model.predict(feature_matrix.astype(np.float32)).astype(np.float32)
    if nonnegative:
        np.maximum(pred, 0.0, out=pred)
    return pred


def random_embedding_matrix(
    gene_names: list[str],
    dim: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(len(gene_names), dim)).astype(np.float32)


def alpha_by_condition_mean(
    alpha_train: np.ndarray,
    train_condition_features: np.ndarray,
    test_condition_features: np.ndarray,
) -> np.ndarray:
    assignments = np.argmax(train_condition_features, axis=1)
    test_assignments = np.argmax(test_condition_features, axis=1)
    global_mean = alpha_train.mean(axis=0)
    by_condition = {}
    for condition in np.unique(assignments):
        by_condition[int(condition)] = alpha_train[assignments == condition].mean(axis=0)
    return np.vstack(
        [by_condition.get(int(condition), global_mean) for condition in test_assignments]
    ).astype(np.float32)


def save_plots(metrics: pd.DataFrame, output_path: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plots because matplotlib could not be imported: {exc}", flush=True)
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(metrics["linear_pearson"], metrics["gnn_pearson"], s=18, alpha=0.75)
    lo = float(np.nanmin(metrics[["linear_pearson", "gnn_pearson"]].to_numpy()))
    hi = float(np.nanmax(metrics[["linear_pearson", "gnn_pearson"]].to_numpy()))
    axes[0].plot([lo, hi], [lo, hi], color="black", linewidth=1)
    axes[0].set_xlabel("Linear Pearson")
    axes[0].set_ylabel("GNN Pearson")
    axes[0].set_title("Held-out perturbations")

    means = metrics[["linear_pearson", "gnn_pearson"]].mean()
    axes[1].bar(["Linear", "GNN"], means.to_numpy(), color=["#737373", "#2f7f8f"])
    axes[1].set_ylabel("Mean Pearson")
    axes[1].set_title("Average performance")

    axes[2].scatter(metrics["nearest_train_similarity"], metrics["pearson_delta"], s=18, alpha=0.75)
    axes[2].axhline(0.0, color="black", linewidth=1)
    axes[2].set_xlabel("Nearest training ESM similarity")
    axes[2].set_ylabel("GNN - Linear Pearson")
    axes[2].set_title("Distance diagnostic")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_synthetic(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    output_dir = args.output_root / "synthetic"
    output_dir.mkdir(parents=True, exist_ok=True)
    n_genes = 80
    n_output = 120
    n_conditions = 140
    n_components = min(args.n_components, 8)
    rng = np.random.default_rng(args.seed)
    embeddings = rng.normal(size=(n_genes, 64)).astype(np.float32)
    true_alpha = rng.gamma(1.5, 1.0, size=(n_conditions, n_components)).astype(np.float32)
    basis = rng.normal(size=(n_components, n_output)).astype(np.float32)
    deltas = true_alpha @ basis + 0.05 * rng.normal(size=(n_conditions, n_output))
    deltas = deltas.astype(np.float32)
    groups = pd.DataFrame(
        {
            "cell_line": ["k562"] * n_conditions,
            "gene": [f"G{i % n_genes}" for i in range(n_conditions)],
            "split": ["train"] * 100 + ["test"] * 40,
            "n_cells": [50] * n_conditions,
        }
    )
    train_rows, test_rows = condition_masks(groups, None, None, args.seed)
    nmf = SparseSignedNMF(n_components, args.l1_alpha, args.l1_ratio, args.seed).fit(deltas[train_rows])
    _, cond_features = cell_line_matrix(groups["cell_line"].tolist())
    gene_index = {f"G{i}": i for i in range(n_genes)}
    train_gene_indices = np.array([gene_index[g] for g in groups.loc[train_rows, "gene"]])
    test_gene_indices = np.array([gene_index[g] for g in groups.loc[test_rows, "gene"]])
    graph = build_esm_graph(embeddings, args.top_k_neighbors, args.similarity_threshold)
    cfg = ExperimentConfig(
        fold="synthetic",
        mode="synthetic",
        adata_path="",
        toml_path="",
        embeddings_path="",
        output_dir=str(output_dir),
        n_components=n_components,
        top_k_neighbors=args.top_k_neighbors,
        similarity_threshold=args.similarity_threshold,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        epochs=min(args.epochs, 50),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        ridge_alpha=args.ridge_alpha,
        l1_alpha=args.l1_alpha,
        l1_ratio=args.l1_ratio,
        chunk_size=args.chunk_size,
        seed=args.seed,
        max_train_conditions=None,
        max_test_conditions=None,
    )
    gnn, history = train_gnn_loading_predictor(
        embeddings,
        graph,
        train_gene_indices,
        cond_features[train_rows],
        nmf.loadings_,
        cfg,
        nmf.loadings_.shape[1],
    )
    gnn_alpha = predict_gnn_loadings(gnn, embeddings, graph, test_gene_indices, cond_features[test_rows])
    linear = fit_linear_baseline(embeddings, train_gene_indices, cond_features[train_rows], nmf.loadings_, cfg)
    linear_alpha = predict_linear_baseline(linear, embeddings, test_gene_indices, cond_features[test_rows])
    np.savez_compressed(
        output_dir / "synthetic_predictions.npz",
        gnn=nmf.reconstruct(gnn_alpha),
        linear=nmf.reconstruct(linear_alpha),
        true=deltas[test_rows],
    )
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"Wrote synthetic outputs to {output_dir}", flush=True)


def run_fold(fold: str, args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    mode = args.mode
    adata_path = args.adata
    if adata_path is None:
        adata_path = DEFAULT_SMALL_ADATA if mode == "smoke" and DEFAULT_SMALL_ADATA.exists() else DEFAULT_ADATA
    toml_path = args.toml or (args.config_root / mode / f"{fold}.toml")
    if mode == "smoke" and not toml_path.exists():
        toml_path = args.config_root / "full" / f"{fold}.toml"
    output_dir = args.output_root / mode / fold
    if output_dir.exists() and not args.overwrite:
        marker = output_dir / "evaluation_results.json"
        if marker.exists():
            print(f"Skipping existing {output_dir}; pass --overwrite to rerun", flush=True)
            return output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    max_train = args.max_train_conditions
    max_test = args.max_test_conditions
    gene_limit = None
    epochs = args.epochs
    if mode == "smoke":
        max_train = 80 if max_train is None else max_train
        max_test = 25 if max_test is None else max_test
        gene_limit = 1000
        epochs = min(epochs, 50)

    cfg = ExperimentConfig(
        fold=fold,
        mode=mode,
        adata_path=str(adata_path),
        toml_path=str(toml_path),
        embeddings_path=str(args.embeddings),
        output_dir=str(output_dir),
        n_components=args.n_components,
        top_k_neighbors=args.top_k_neighbors,
        similarity_threshold=args.similarity_threshold,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        dropout=args.dropout,
        epochs=epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        ridge_alpha=args.ridge_alpha,
        l1_alpha=args.l1_alpha,
        l1_ratio=args.l1_ratio,
        chunk_size=args.chunk_size,
        seed=args.seed,
        max_train_conditions=max_train,
        max_test_conditions=max_test,
    )
    (output_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    print(f"Loading split config {toml_path}", flush=True)
    toml_config = load_toml(toml_path)
    target_genes = None
    if not args.all_expression_genes:
        target_genes = canonical_genes(args.hf_root / fold / "var_dims.pkl")
        gene_limit = None
    print(f"Pseudobulking {adata_path}", flush=True)
    groups, means, expression_genes = pseudobulk_replogle(
        adata_path, args.chunk_size, gene_limit=gene_limit, target_genes=target_genes
    )
    groups = assign_splits(groups, toml_config)
    deltas = compute_deltas(groups, means)
    train_rows, test_rows = condition_masks(groups, max_train, max_test, args.seed)

    embed_dict = load_embedding_dict(args.embeddings)
    all_pert_genes = sorted(
        set(groups.loc[np.concatenate([train_rows, test_rows]), "gene"].astype(str)) - {CONTROL}
    )
    graph_genes, embeddings = aligned_embeddings(all_pert_genes, embed_dict)
    gene_index = {gene: idx for idx, gene in enumerate(graph_genes)}

    def rows_with_embeddings(rows: np.ndarray) -> np.ndarray:
        keep = [row for row in rows if str(groups.loc[row, "gene"]) in gene_index]
        return np.asarray(keep, dtype=np.int64)

    train_rows = rows_with_embeddings(train_rows)
    test_rows_with_embeddings = rows_with_embeddings(test_rows)
    test_embedding_positions = np.asarray(
        [idx for idx, row in enumerate(test_rows) if str(groups.loc[row, "gene"]) in gene_index],
        dtype=np.int64,
    )
    if len(train_rows) < 4 or len(test_rows_with_embeddings) < 1:
        raise ValueError("Too few train/test rows remain after embedding alignment")

    graph = build_esm_graph(embeddings, cfg.top_k_neighbors, cfg.similarity_threshold)
    print(
        f"Training on {len(train_rows)} conditions, testing {len(test_rows)}, "
        f"protein-embedding test subset {len(test_rows_with_embeddings)}, "
        f"graph nodes {len(graph_genes)}, edges {graph.nnz}",
        flush=True,
    )

    nmf = SparseSignedNMF(
        cfg.n_components, cfg.l1_alpha, cfg.l1_ratio, cfg.seed
    ).fit(deltas[train_rows])
    alpha_train = nmf.loadings_
    assert alpha_train is not None
    assert nmf.basis_ is not None
    pca_basis = PCABasis(cfg.n_components, cfg.seed).fit(deltas[train_rows])
    pca_alpha_train = pca_basis.loadings_
    assert pca_alpha_train is not None
    np.save(output_dir / "nmf_basis_patterns_U.npy", nmf.basis_)
    np.save(output_dir / "nmf_loadings_train_alpha.npy", alpha_train)
    np.save(output_dir / "pca_basis_patterns_U.npy", pca_basis.basis_)
    np.save(output_dir / "pca_loadings_train_alpha.npy", pca_alpha_train)
    nmf_summary = {
        "n_components_requested": cfg.n_components,
        "n_components_used": int(alpha_train.shape[1]),
        "reconstruction_rmse_train": float(
            np.sqrt(np.mean((nmf.reconstruct() - deltas[train_rows]) ** 2))
        ),
        "mean_loading_sparsity_lt_0_01": float(np.mean(alpha_train < 0.01)),
        "pca_reconstruction_rmse_train": float(
            np.sqrt(np.mean((pca_basis.reconstruct() - deltas[train_rows]) ** 2))
        ),
    }
    (output_dir / "nmf_params.json").write_text(json.dumps(nmf_summary, indent=2))

    cell_names, cond_features = cell_line_matrix(groups["cell_line"].astype(str).tolist())
    train_gene_indices = np.asarray(
        [gene_index[str(g)] for g in groups.loc[train_rows, "gene"]], dtype=np.int64
    )
    test_gene_indices = np.asarray(
        [gene_index[str(g)] for g in groups.loc[test_rows_with_embeddings, "gene"]], dtype=np.int64
    )

    gnn, history = train_gnn_loading_predictor(
        embeddings,
        graph,
        train_gene_indices,
        cond_features[train_rows],
        alpha_train,
        cfg,
        alpha_train.shape[1],
    )
    try:
        import torch

        torch.save(gnn.state_dict(), output_dir / "gnn_model_weights.pt")
    except Exception as exc:
        print(f"Could not save GNN weights: {exc}", flush=True)
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2))

    gnn_alpha = predict_gnn_loadings(
        gnn, embeddings, graph, test_gene_indices, cond_features[test_rows_with_embeddings]
    )
    protein_train_features = np.hstack(
        [embeddings[train_gene_indices], cond_features[train_rows]]
    ).astype(np.float32)
    protein_test_features = np.hstack(
        [embeddings[test_gene_indices], cond_features[test_rows_with_embeddings]]
    ).astype(np.float32)
    random_genes = sorted(set(groups.loc[np.concatenate([train_rows, test_rows]), "gene"].astype(str)) - {CONTROL})
    random_gene_index = {gene: idx for idx, gene in enumerate(random_genes)}
    random_embeddings = random_embedding_matrix(random_genes, embeddings.shape[1], cfg.seed)
    random_train_gene_indices = np.asarray(
        [random_gene_index[str(g)] for g in groups.loc[train_rows, "gene"]], dtype=np.int64
    )
    random_test_gene_indices = np.asarray(
        [random_gene_index[str(g)] for g in groups.loc[test_rows, "gene"]], dtype=np.int64
    )
    random_train_features = np.hstack(
        [random_embeddings[random_train_gene_indices], cond_features[train_rows]]
    ).astype(np.float32)
    random_test_features = np.hstack(
        [random_embeddings[random_test_gene_indices], cond_features[test_rows]]
    ).astype(np.float32)

    linear_model = fit_linear_baseline(
        embeddings, train_gene_indices, cond_features[train_rows], alpha_train, cfg
    )
    linear_alpha = predict_linear_baseline(
        linear_model, embeddings, test_gene_indices, cond_features[test_rows_with_embeddings]
    )
    direct_model = fit_feature_ridge(protein_train_features, deltas[train_rows], cfg)
    direct_embedding_pred = predict_feature_ridge(
        direct_model, protein_test_features, nonnegative=False
    )
    nmf_mean_alpha = alpha_by_condition_mean(
        alpha_train, cond_features[train_rows], cond_features[test_rows]
    )
    nmf_random_model = fit_feature_ridge(random_train_features, alpha_train, cfg)
    nmf_random_alpha = predict_feature_ridge(
        nmf_random_model, random_test_features, nonnegative=True
    )
    pca_model = fit_feature_ridge(protein_train_features, pca_alpha_train, cfg)
    pca_alpha = predict_feature_ridge(pca_model, protein_test_features, nonnegative=False)

    true = deltas[test_rows]
    gnn_pred = np.zeros_like(true)
    linear_pred = np.zeros_like(true)
    direct_protein_pred = np.zeros_like(true)
    pca_protein_pred = np.zeros_like(true)
    gnn_pred[test_embedding_positions] = nmf.reconstruct(gnn_alpha)
    linear_pred[test_embedding_positions] = nmf.reconstruct(linear_alpha)
    direct_protein_pred[test_embedding_positions] = direct_embedding_pred
    pca_protein_pred[test_embedding_positions] = pca_basis.reconstruct(pca_alpha)
    prediction_matrices: dict[str, np.ndarray] = {
        "zero_delta": np.zeros_like(true),
        "direct_embedding_ridge": direct_protein_pred,
        "nmf_mean_alpha": nmf.reconstruct(nmf_mean_alpha),
        "nmf_random_embedding_ridge": nmf.reconstruct(nmf_random_alpha),
        "nmf_protein_embedding_ridge": linear_pred,
        "pca_protein_embedding_ridge": pca_protein_pred,
        "gnn": gnn_pred,
        "linear": linear_pred,
        "GNN_linear": gnn_pred,
        "linear_no_GNN": linear_pred,
    }

    gene_mask = top_expressed_mask(means, groups, fold, n_top=1000)
    nearest = nearest_train_similarity(
        embeddings,
        gene_index,
        groups.loc[train_rows, "gene"].astype(str).tolist(),
        groups.loc[test_rows, "gene"].astype(str).tolist(),
    )

    records: list[dict[str, Any]] = []
    for i, row in enumerate(test_rows):
        method_metrics = {
            name: compute_perturbation_metrics(pred[i], true[i], gene_mask)
            for name, pred in prediction_matrices.items()
        }
        record: dict[str, Any] = {
            "fold": fold,
            "cell_line": str(groups.loc[row, "cell_line"]),
            "perturbation": str(groups.loc[row, "gene"]),
            "n_cells": int(groups.loc[row, "n_cells"]),
            "nearest_train_similarity": float(nearest[i]),
        }
        for method_name, metrics_by_name in method_metrics.items():
            for key, value in metrics_by_name.items():
                record[f"{method_name}_{key}"] = value
        for key in ("pearson", "spearman", "rmse", "recall_at_20"):
            record[f"{key}_delta"] = (
                method_metrics["gnn"][key] - method_metrics["linear"][key]
            )
            record[f"nmf_vs_direct_{key}_delta"] = (
                method_metrics["nmf_protein_embedding_ridge"][key]
                - method_metrics["direct_embedding_ridge"][key]
            )
            record[f"protein_vs_random_nmf_{key}_delta"] = (
                method_metrics["nmf_protein_embedding_ridge"][key]
                - method_metrics["nmf_random_embedding_ridge"][key]
            )
        records.append(record)
    metrics = pd.DataFrame.from_records(records)
    metrics.to_csv(output_dir / "metrics_by_perturbation.csv", index=False)

    metric_value_columns = [
        col
        for col in metrics.columns
        if any(
            col.endswith(suffix)
            for suffix in ("_pearson", "_spearman", "_rmse", "_recall_at_20", "_delta")
        )
    ]

    summary: dict[str, Any] = {
        "config": asdict(cfg),
        "data": {
            "n_groups": int(len(groups)),
            "n_train_conditions": int(len(train_rows)),
            "n_test_conditions": int(len(test_rows)),
            "n_test_conditions_with_protein_embeddings": int(len(test_rows_with_embeddings)),
            "n_expression_genes": int(len(expression_genes)),
            "n_graph_genes": int(len(graph_genes)),
            "cell_lines": cell_names,
        },
        "nmf": nmf_summary,
        "metrics_mean": {
            col: float(metrics[col].mean())
            for col in metric_value_columns
        },
        "metrics_median": {
            col: float(metrics[col].median())
            for col in metric_value_columns
        },
    }
    (output_dir / "evaluation_results.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame([summary["metrics_mean"], summary["metrics_median"]], index=["mean", "median"]).to_csv(
        output_dir / "metrics_summary.csv"
    )
    np.savez_compressed(
        output_dir / "predicted_deltas.npz",
        **prediction_matrices,
        true=true,
        test_rows=test_rows,
        expression_genes=np.asarray(expression_genes, dtype=object),
        perturbations=groups.loc[test_rows, "gene"].astype(str).to_numpy(),
        cell_lines=groups.loc[test_rows, "cell_line"].astype(str).to_numpy(),
    )
    module_rows = []
    for module_idx, weights in enumerate(nmf.basis_):
        top = np.argsort(-np.abs(weights))[:25]
        for rank, gene_idx in enumerate(top, start=1):
            module_rows.append(
                {
                    "module": module_idx,
                    "rank": rank,
                    "gene": expression_genes[gene_idx],
                    "weight": float(weights[gene_idx]),
                }
            )
    pd.DataFrame(module_rows).to_csv(output_dir / "module_gene_assignments.csv", index=False)
    save_plots(metrics, output_dir / "evaluation_plots.png")
    print(f"Wrote outputs to {output_dir}", flush=True)
    return output_dir


def aggregate_outputs(paths: list[Path], output_root: Path, mode: str) -> None:
    frames = []
    for path in paths:
        metrics_path = path / "metrics_by_perturbation.csv"
        if metrics_path.exists():
            frames.append(pd.read_csv(metrics_path))
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    aggregate_dir = output_root / mode / "all_folds"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(aggregate_dir / "metrics_by_perturbation.csv", index=False)
    summary = combined.groupby("fold").mean(numeric_only=True)
    summary.loc["all"] = combined.mean(numeric_only=True)
    summary.to_csv(aggregate_dir / "metrics_summary.csv")
    save_plots(combined, aggregate_dir / "evaluation_plots.png")


def main() -> None:
    args = parse_args()
    if args.mode == "synthetic":
        run_synthetic(args)
        return
    folds = list(CELL_LINES) if args.fold == "all" else [args.fold]
    paths = [run_fold(fold, args) for fold in folds]
    if len(paths) > 1:
        aggregate_outputs(paths, args.output_root, args.mode)


if __name__ == "__main__":
    main()
