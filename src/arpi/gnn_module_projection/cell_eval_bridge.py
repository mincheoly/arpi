#!/usr/bin/env python3
"""Build Cell-Eval AnnData artifacts from ARPI GNN module predictions."""

from __future__ import annotations

import argparse
import json
import pickle
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


CONTROL = "non-targeting"
FOLDS = ("hepg2", "jurkat", "k562", "rpe1")
DEFAULT_ADATA = Path("/data/single_perturbation_benchmark/replogle/replogle.h5ad")
DEFAULT_OUTPUT_ROOT = Path("/data/single_perturbation_benchmark/replogle/outputs")
DEFAULT_CONFIG_ROOT = Path(
    "/home/ubuntu/Github/greater-than-parts/src/components/"
    "single_perturbation_benchmark/replogle/configs"
)
DEFAULT_ARPI_ROOT = (
    DEFAULT_OUTPUT_ROOT / "arpi/gnn_module_projection/full"
)
DEFAULT_HF_ROOT = DEFAULT_OUTPUT_ROOT / "pretrained_state/fewshot/fewshot"
METHOD_ALIASES = {
    "gnn": ("gnn", "arpi_gnn_loading"),
    "linear": ("linear", "arpi_linear_loading"),
}
ABLATION_METHODS = (
    "zero_delta",
    "direct_embedding_ridge",
    "nmf_mean_alpha",
    "nmf_random_embedding_ridge",
    "nmf_protein_embedding_ridge",
    "pca_protein_embedding_ridge",
    "gnn",
    "linear",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", default="all", choices=(*FOLDS, "all"))
    parser.add_argument("--mode", default="full", choices=("smoke", "full"))
    parser.add_argument("--adata", type=Path, default=DEFAULT_ADATA)
    parser.add_argument("--config-root", type=Path, default=DEFAULT_CONFIG_ROOT)
    parser.add_argument("--arpi-root", type=Path, default=DEFAULT_ARPI_ROOT)
    parser.add_argument("--hf-root", type=Path, default=DEFAULT_HF_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--method",
        default="both",
        help=(
            "Prediction key to export from predicted_deltas.npz. Use 'both' for "
            "legacy gnn+linear or 'all' for the ablation set."
        ),
    )
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        return tomllib.load(handle)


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


def dense_rows(adata: ad.AnnData, rows: np.ndarray, gene_idx: np.ndarray) -> np.ndarray:
    unique_rows, inverse = np.unique(rows, return_inverse=True)
    block = dense_block(adata.X[unique_rows])[:, gene_idx]
    return block[inverse]


def canonical_genes(var_dims_path: Path) -> list[str]:
    with var_dims_path.open("rb") as handle:
        var_dims = pickle.load(handle)
    genes = [str(g) for g in var_dims["gene_names"]]
    if not genes:
        raise ValueError(f"No gene_names found in {var_dims_path}")
    return genes


def gene_indices(adata: ad.AnnData, genes: list[str]) -> np.ndarray:
    index = pd.Index([str(v) for v in adata.var_names])
    idx = index.get_indexer(genes)
    if np.any(idx < 0):
        missing = [genes[i] for i in np.flatnonzero(idx < 0)[:20]]
        raise KeyError(f"Input AnnData is missing canonical genes, first missing: {missing}")
    return idx.astype(np.int64)


def selected_obs(adata: ad.AnnData, fold: str, toml_config: dict[str, Any]) -> pd.DataFrame:
    obs = adata.obs[["cell_line", "gene", "gem_group"]].copy()
    obs["cell_line"] = obs["cell_line"].astype(str)
    obs["gene"] = obs["gene"].astype(str)
    obs["gem_group"] = obs["gem_group"].astype(str)
    obs["split"] = [
        split_for(cell_line, pert, toml_config)
        for cell_line, pert in zip(obs["cell_line"].to_numpy(), obs["gene"].to_numpy())
    ]
    mask = (obs["cell_line"].to_numpy() == fold) & (
        (obs["gene"].to_numpy() == CONTROL) | (obs["split"].to_numpy() == "test")
    )
    selected = obs.loc[mask].copy()
    selected["source_index"] = np.flatnonzero(mask)
    return selected


def matched_control_indices(selected: pd.DataFrame) -> np.ndarray:
    control = selected[selected["gene"] == CONTROL]
    if control.empty:
        raise ValueError("Selected fold has no control cells")
    global_pool = control["source_index"].to_numpy(dtype=np.int64)
    by_gem = {
        str(gem): frame["source_index"].to_numpy(dtype=np.int64)
        for gem, frame in control.groupby("gem_group", sort=False)
    }
    counters: dict[str, int] = defaultdict(int)
    global_counter = 0
    matched = np.empty(len(selected), dtype=np.int64)
    for pos, row in enumerate(selected.itertuples(index=False)):
        if row.gene == CONTROL:
            matched[pos] = int(row.source_index)
            continue
        pool = by_gem.get(str(row.gem_group))
        if pool is not None and len(pool) > 0:
            idx = counters[str(row.gem_group)] % len(pool)
            counters[str(row.gem_group)] += 1
            matched[pos] = int(pool[idx])
        else:
            matched[pos] = int(global_pool[global_counter % len(global_pool)])
            global_counter += 1
    return matched


def prediction_map(npz_path: Path, method: str, genes: list[str]) -> dict[tuple[str, str], np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    expression_genes = [str(g) for g in data["expression_genes"]]
    gene_pos = pd.Index(expression_genes).get_indexer(genes)
    if np.any(gene_pos < 0):
        missing = [genes[i] for i in np.flatnonzero(gene_pos < 0)[:20]]
        raise KeyError(f"ARPI predictions are missing canonical genes: {missing}")
    values = data[method][:, gene_pos].astype(np.float32)
    cell_lines = [str(v) for v in data["cell_lines"]]
    perturbations = [str(v) for v in data["perturbations"]]
    return {
        (cell_line, pert): values[i]
        for i, (cell_line, pert) in enumerate(zip(cell_lines, perturbations))
    }


def build_adatas(
    adata_path: Path,
    gene_idx: np.ndarray,
    gene_names: list[str],
    selected: pd.DataFrame,
    control_indices: np.ndarray,
    deltas: dict[tuple[str, str], np.ndarray],
    out_dir: Path,
    chunk_size: int,
) -> tuple[Path, Path, list[tuple[str, str]]]:
    adata = ad.read_h5ad(adata_path, backed="r")
    try:
        n_obs = len(selected)
        n_vars = len(gene_idx)
        real_x = np.empty((n_obs, n_vars), dtype=np.float32)
        pred_x = np.empty((n_obs, n_vars), dtype=np.float32)
        source_indices = selected["source_index"].to_numpy(dtype=np.int64)
        genes = selected["gene"].to_numpy(dtype=str)
        cell_lines = selected["cell_line"].to_numpy(dtype=str)
        missing_predictions: set[tuple[str, str]] = set()

        for start in range(0, n_obs, chunk_size):
            end = min(start + chunk_size, n_obs)
            real_block = dense_rows(adata, source_indices[start:end], gene_idx).astype(
                np.float32, copy=False
            )
            ctrl_block = dense_rows(adata, control_indices[start:end], gene_idx).astype(
                np.float32, copy=False
            )
            pred_block = ctrl_block.copy()
            for local_pos, (cell_line, pert) in enumerate(zip(cell_lines[start:end], genes[start:end])):
                if pert == CONTROL:
                    pred_block[local_pos] = real_block[local_pos]
                    continue
                delta = deltas.get((str(cell_line), str(pert)))
                if delta is None:
                    missing_predictions.add((str(cell_line), str(pert)))
                    delta = np.zeros(n_vars, dtype=np.float32)
                pred_block[local_pos] = ctrl_block[local_pos] + delta
            np.clip(pred_block, 0.0, 14.0, out=pred_block)
            np.clip(real_block, 0.0, 14.0, out=real_block)
            real_x[start:end] = real_block
            pred_x[start:end] = pred_block
            print(f"built {out_dir.name} Cell-Eval cells {end}/{n_obs}", flush=True)

        obs = selected.drop(columns=["source_index"]).copy()
        obs.index = selected.index.astype(str)
        var = pd.DataFrame(index=pd.Index(gene_names, name=None))
        pred = ad.AnnData(X=pred_x, obs=obs.copy(), var=var.copy())
        real = ad.AnnData(X=real_x, obs=obs, var=var)
        pred_path = out_dir / "adata_pred.h5ad"
        real_path = out_dir / "adata_real.h5ad"
        pred.write_h5ad(pred_path)
        real.write_h5ad(real_path)
        return pred_path, real_path, sorted(missing_predictions)
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()


def method_key_and_name(method: str) -> tuple[str, str]:
    if method in METHOD_ALIASES:
        return METHOD_ALIASES[method]
    return method, method


def run_fold(fold: str, args: argparse.Namespace, method: str) -> Path:
    npz_key, method_name = method_key_and_name(method)
    out_dir = args.output_root / args.mode / f"{method_name}_cell_eval" / fold
    pred_path = out_dir / "adata_pred.h5ad"
    real_path = out_dir / "adata_real.h5ad"
    if (pred_path.exists() or real_path.exists()) and not args.overwrite:
        print(f"Skipping existing {out_dir}; pass --overwrite to rebuild", flush=True)
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    config = load_toml(args.config_root / args.mode / f"{fold}.toml")
    var_dims = args.hf_root / fold / "var_dims.pkl"
    genes = canonical_genes(var_dims)
    npz_path = args.arpi_root / fold / "predicted_deltas.npz"
    deltas = prediction_map(npz_path, npz_key, genes)

    adata = ad.read_h5ad(args.adata, backed="r")
    try:
        idx = gene_indices(adata, genes)
        selected = selected_obs(adata, fold, config)
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()
    controls = matched_control_indices(selected)
    pred_path, real_path, missing_predictions = build_adatas(
        args.adata, idx, genes, selected, controls, deltas, out_dir, args.chunk_size
    )
    metadata = {
        "method": method_name,
        "prediction_key": npz_key,
        "fold": fold,
        "mode": args.mode,
        "adata": str(args.adata),
        "arpi_predictions": str(npz_path),
        "var_dims": str(var_dims),
        "n_cells": int(len(selected)),
        "n_genes": int(len(genes)),
        "n_missing_prediction_perturbations": int(len(missing_predictions)),
        "missing_prediction_perturbations": [
            {"cell_line": cell_line, "perturbation": pert}
            for cell_line, pert in missing_predictions
        ],
        "adata_pred": str(pred_path),
        "adata_real": str(real_path),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Wrote {method_name} Cell-Eval AnnData outputs to {out_dir}", flush=True)
    return out_dir


def main() -> int:
    args = parse_args()
    folds = FOLDS if args.fold == "all" else (args.fold,)
    if args.method == "both":
        methods = ("gnn", "linear")
    elif args.method == "all":
        methods = ABLATION_METHODS
    else:
        methods = (args.method,)
    for method in methods:
        for fold in folds:
            run_fold(fold, args, method)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
