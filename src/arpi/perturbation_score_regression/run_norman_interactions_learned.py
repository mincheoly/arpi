#!/usr/bin/env python
"""Run arpi interaction tests using perturbation-specific learned representations."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse, stats

ARPI_SRC = Path("/home/ubuntu/Github/arpi/src")
if ARPI_SRC.exists() and str(ARPI_SRC) not in sys.path:
    sys.path.insert(0, str(ARPI_SRC))

from arpi.data import subset_single_perturbation_design  # noqa: E402
from arpi.projections import compute_projection_scores  # noqa: E402
from arpi.regression import build_design_matrix  # noqa: E402

DEFAULT_INPUT = Path("/data/result/state/norman/SE-600/singles.h5ad")
DEFAULT_TOP_GENES = Path(
    "/data/result/ahlmanneltze/fdp_tpr_recreation_author_matched/top_1000_expressed_genes_seed1.csv"
)
DEFAULT_PAIR_FILE = Path(
    "/data/result/ahlmanneltze/fdp_tpr_recreation_author_matched/double_perturbations_by_seed.csv"
)
DEFAULT_LEARNED_SUMMARY_DIR = Path("/data/result/arpi/norman/")
DEFAULT_OUTPUT_DIR = Path("/data/result/arpi/norman/")
DEFAULT_OUTPUT_PREFIX = "norman_arpi_learned"
DEFAULT_PERTURBATION_KEY = "gene"
DEFAULT_CONTROL_LABEL = "ctrl"
DEFAULT_FEATURE_SOURCES = ["SE-600M", "X_hvg_log1p"]
DEFAULT_CACHE_DIR = Path("/data/result/arpi/norman/cache")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run arpi on Norman singles using perturbation-specific learned representations."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--top-genes", type=Path, default=DEFAULT_TOP_GENES)
    parser.add_argument("--pair-file", type=Path, default=DEFAULT_PAIR_FILE)
    parser.add_argument("--learned-summary-dir", type=Path, default=DEFAULT_LEARNED_SUMMARY_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--perturbation-key", default=DEFAULT_PERTURBATION_KEY)
    parser.add_argument("--control-label", default=DEFAULT_CONTROL_LABEL)
    parser.add_argument(
        "--feature-sources",
        nargs="+",
        default=DEFAULT_FEATURE_SOURCES,
        help="Learned representation sources to run interactions against.",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--direction-reference",
        default="not_treatment",
        choices=("not_treatment", "control"),
    )
    parser.add_argument("--standardize-scores", action="store_true", default=True)
    parser.add_argument(
        "--no-standardize-scores",
        action="store_false",
        dest="standardize_scores",
    )
    parser.add_argument("--max-unique-pairs", type=int, default=None)
    parser.add_argument("--max-genes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_gene_list(path: Path) -> list[str]:
    frame = pd.read_csv(path)
    if "gene_name" not in frame.columns:
        raise KeyError(f"{path} is missing required column gene_name")
    genes = frame["gene_name"].astype(str).tolist()
    if len(genes) != len(set(genes)):
        raise ValueError(f"{path} contains duplicate gene names")
    return genes


def load_pairs(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "perturbation" not in frame.columns:
        raise KeyError(f"{path} is missing required column perturbation")
    return frame


def split_pair(perturbation: str) -> tuple[str, str]:
    parts = [part.strip() for part in str(perturbation).split("+")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Expected a two-way pair like A+B, got {perturbation!r}")
    return parts[0], parts[1]


def to_dense_matrix(x) -> np.ndarray:
    if sparse.issparse(x):
        return x.toarray()
    return np.asarray(x)


def unique_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop_duplicates(subset=["perturbation"], keep="first").reset_index(
        drop=True
    )


def prepare_expression_matrix(adata, genes: list[str]) -> np.ndarray:
    expr = to_dense_matrix(adata[:, genes].X)
    if expr.ndim != 2:
        raise ValueError(f"Expected a 2D expression matrix, got shape {expr.shape}")
    return np.asarray(expr, dtype=np.float32)


def batch_hc3_regression(design: np.ndarray, outcome: np.ndarray) -> dict[str, np.ndarray | float]:
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(outcome, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError(f"Outcome matrix must be 2D; got shape {y.shape}")
    n, p = x.shape
    if y.shape[0] != n:
        raise ValueError("Design matrix and outcome matrix must have matching rows")

    xtx = x.T @ x
    xtx_inv = np.linalg.pinv(xtx)
    hat = x @ xtx_inv
    leverage = np.sum(hat * x, axis=1)
    adj = np.clip(1.0 - leverage, 1e-12, None)

    coef = xtx_inv @ x.T @ y
    resid = y - x @ coef
    scaled = (resid / adj[:, None]) ** 2
    hx = xtx_inv @ x.T
    cov = np.einsum("pi,ig,qi->pqg", hx, scaled, hx, optimize=True)

    ss_res = np.sum(resid**2, axis=0)
    y_mean = y.mean(axis=0)
    ss_tot = np.sum((y - y_mean) ** 2, axis=0)
    r_squared = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)

    return {
        "coef": coef,
        "cov": cov,
        "r_squared": r_squared,
        "condition_number": float(np.linalg.cond(x)),
        "rank": int(np.linalg.matrix_rank(x)),
        "df_resid": float(n - p),
    }


def summarize_scores(scores: dict, T1: np.ndarray, T2: np.ndarray, control: np.ndarray) -> dict[str, float | bool]:
    return {
        "s1_mean_control": float(scores["s1"][control].mean()),
        "s1_mean_treatment_1": float(scores["s1"][T1.astype(bool)].mean()),
        "s1_std": float(scores["s1"].std(ddof=1)),
        "s2_mean_control": float(scores["s2"][control].mean()),
        "s2_mean_treatment_2": float(scores["s2"][T2.astype(bool)].mean()),
        "s2_std": float(scores["s2"].std(ddof=1)),
        "u1_norm": float(np.linalg.norm(scores["u1"])),
        "u2_norm": float(np.linalg.norm(scores["u2"])),
        "s1_flipped": bool(scores["s1_flipped"]),
        "s2_flipped": bool(scores["s2_flipped"]),
    }


def load_learned_summary(summary_dir: Path, feature_source: str) -> pd.DataFrame:
    path = summary_dir / f"norman_learned_representations_{feature_source}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing learned summary file: {path}")
    frame = pd.read_csv(path)
    if "target_label" not in frame.columns or "cache_paths" not in frame.columns:
        raise KeyError(f"{path} is missing required columns")
    return frame


def load_learned_payloads(summary_dir: Path, feature_source: str) -> dict[str, dict]:
    frame = load_learned_summary(summary_dir, feature_source)
    payloads: dict[str, dict] = {}
    for _, row in frame.iterrows():
        cache_paths = ast.literal_eval(str(row["cache_paths"]))
        payloads[str(row["target_label"])] = joblib.load(cache_paths["scores_path"])
    return payloads


def align_representation(payload: dict, keep: np.ndarray) -> np.ndarray:
    representation = payload["representation"]
    if representation is None:
        raise ValueError(f"Missing representation for {payload['target_label']!r}")
    if representation.shape[0] == keep.shape[0]:
        return representation[keep]
    if representation.shape[0] == int(keep.sum()):
        return representation
    raise ValueError(
        f"Representation length {representation.shape[0]} is incompatible with keep length {keep.shape[0]}"
    )


def run_pair(
    adata,
    expression: np.ndarray,
    genes: list[str],
    row: pd.Series,
    learned_payloads: dict[str, dict],
    perturbation_key: str,
    control_label: str,
    direction_reference: str,
    standardize_scores: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    treatment_1, treatment_2 = split_pair(row["perturbation"])
    keep, _, T1, T2, control, counts = subset_single_perturbation_design(
        adata=adata,
        perturbation_key=perturbation_key,
        treatment_1=treatment_1,
        treatment_2=treatment_2,
        control_label=control_label,
        min_cells_per_group=20,
    )

    rep1 = align_representation(learned_payloads[treatment_1], keep)
    rep2 = align_representation(learned_payloads[treatment_2], keep)
    scores = compute_projection_scores(
        Z1=rep1,
        Z2=rep2,
        T1=T1,
        T2=T2,
        control=control,
        direction_reference=direction_reference,
        standardize_scores=standardize_scores,
    )
    design_df = build_design_matrix(T1=T1, T2=T2, s1=scores["s1"], s2=scores["s2"])
    design = design_df.to_numpy(dtype=np.float64)
    outcome = np.asarray(expression[keep], dtype=np.float64)
    batch = batch_hc3_regression(design=design, outcome=outcome)

    coef = batch["coef"]
    cov = batch["cov"]
    idx = {name: i for i, name in enumerate(design_df.columns)}
    i1 = idx["T1:s2"]
    i2 = idx["T2:s1"]

    beta1 = coef[i1]
    beta2 = coef[i2]
    var1 = cov[i1, i1]
    var2 = cov[i2, i2]
    cov12 = cov[i1, i2]
    det = var1 * var2 - cov12 * cov12
    good = np.isfinite(det) & (np.abs(det) > 1e-18)
    wald = np.full(beta1.shape, np.nan, dtype=np.float64)
    wald[good] = (
        var2[good] * beta1[good] ** 2
        - 2.0 * cov12[good] * beta1[good] * beta2[good]
        + var1[good] * beta2[good] ** 2
    ) / det[good]
    wald_pvalue = stats.chi2.sf(wald, df=2)

    se1 = np.sqrt(np.clip(var1, 0, None))
    se2 = np.sqrt(np.clip(var2, 0, None))
    t1 = np.divide(beta1, se1, out=np.full_like(beta1, np.nan), where=se1 > 0)
    t2 = np.divide(beta2, se2, out=np.full_like(beta2, np.nan), where=se2 > 0)
    df_resid = batch["df_resid"]
    p1 = 2.0 * stats.t.sf(np.abs(t1), df=df_resid)
    p2 = 2.0 * stats.t.sf(np.abs(t2), df=df_resid)

    pair_level = {
        "treatment_1": treatment_1,
        "treatment_2": treatment_2,
        "n_cells": int(keep.sum()),
        "n_control": int(counts["control"]),
        "n_treatment_1": int(counts["treatment_1"]),
        "n_treatment_2": int(counts["treatment_2"]),
        "condition_number": float(batch["condition_number"]),
        "r_squared_mean": float(np.nanmean(batch["r_squared"])),
        "r_squared_median": float(np.nanmedian(batch["r_squared"])),
        "r_squared_min": float(np.nanmin(batch["r_squared"])),
        "r_squared_max": float(np.nanmax(batch["r_squared"])),
        "rank": int(batch["rank"]),
        "cov_type": "HC3",
        **summarize_scores(scores, T1=T1, T2=T2, control=control),
    }

    pair_df = pd.DataFrame(
        {
            "perturbation": row["perturbation"],
            "gene_name": genes,
            "coef_intercept": coef[idx["intercept"]],
            "coef_T1": coef[idx["T1"]],
            "coef_T2": coef[idx["T2"]],
            "coef_s1": coef[idx["s1"]],
            "coef_s2": coef[idx["s2"]],
            "delta_1": beta1,
            "delta_2": beta2,
            "combined_delta": beta1 + beta2,
            "se_delta_1": se1,
            "se_delta_2": se2,
            "p_delta_1": p1,
            "p_delta_2": p2,
            "wald_statistic": wald,
            "wald_pvalue": wald_pvalue,
            "r_squared": batch["r_squared"],
            "condition_number": batch["condition_number"],
            "rank": batch["rank"],
            "cov_type": "HC3",
            "n_cells": int(keep.sum()),
            "n_control": int(counts["control"]),
            "n_treatment_1": int(counts["treatment_1"]),
            "n_treatment_2": int(counts["treatment_2"]),
            "s1_mean_control": float(scores["s1"][control].mean()),
            "s1_mean_treatment_1": float(scores["s1"][T1.astype(bool)].mean()),
            "s1_std": float(scores["s1"].std(ddof=1)),
            "s2_mean_control": float(scores["s2"][control].mean()),
            "s2_mean_treatment_2": float(scores["s2"][T2.astype(bool)].mean()),
            "s2_std": float(scores["s2"].std(ddof=1)),
            "u1_norm": float(np.linalg.norm(scores["u1"])),
            "u2_norm": float(np.linalg.norm(scores["u2"])),
            "s1_flipped": bool(scores["s1_flipped"]),
            "s2_flipped": bool(scores["s2_flipped"]),
        }
    )

    pair_summary = pd.DataFrame([pair_level | {"perturbation": row["perturbation"]}])
    for col in ["dataset_name", "seed", "test_train_config_id", "train", "perturbation"]:
        if col in row.index:
            pair_summary[col] = row[col]
    return pair_df, pair_summary


def main() -> None:
    args = parse_args()

    input_path = args.input.expanduser().resolve()
    top_genes_path = args.top_genes.expanduser().resolve()
    pair_path = args.pair_file.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    summary_dir = args.learned_summary_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_pairs(pair_path)
    unique = unique_pairs(pairs)
    if args.max_unique_pairs is not None:
        unique = unique.iloc[: args.max_unique_pairs].copy()

    genes = load_gene_list(top_genes_path)
    if args.max_genes is not None:
        genes = genes[: args.max_genes]

    import anndata as ad

    adata = ad.read_h5ad(input_path, backed="r")
    try:
        missing = [gene for gene in genes if gene not in set(map(str, adata.var_names))]
        if missing:
            raise KeyError(f"{len(missing)} selected genes are missing from adata.var_names")

        expression = prepare_expression_matrix(adata, genes)
        for feature_source in args.feature_sources:
            results_path = output_dir / f"{args.output_prefix}_{feature_source}_results.csv.gz"
            pair_summary_path = output_dir / f"{args.output_prefix}_{feature_source}_pair_summary.csv.gz"
            metadata_path = output_dir / f"{args.output_prefix}_{feature_source}_run_metadata.json"
            if results_path.exists() and not args.overwrite:
                raise FileExistsError(f"Results file already exists: {results_path}")

            learned_payloads = load_learned_payloads(summary_dir, feature_source)
            unique_results = []
            unique_summaries = []
            for i, (_, row) in enumerate(unique.iterrows(), start=1):
                print(f"[{feature_source} {i}/{len(unique)}] {row['perturbation']}", flush=True)
                pair_df, summary_df = run_pair(
                    adata=adata,
                    expression=expression,
                    genes=genes,
                    row=row,
                    learned_payloads=learned_payloads,
                    perturbation_key=args.perturbation_key,
                    control_label=args.control_label,
                    direction_reference=args.direction_reference,
                    standardize_scores=args.standardize_scores,
                )
                unique_results.append(pair_df)
                unique_summaries.append(summary_df)

            unique_results_df = pd.concat(unique_results, ignore_index=True)
            unique_summaries_df = pd.concat(unique_summaries, ignore_index=True)
            final_results = pairs.merge(unique_results_df, on="perturbation", how="left")

            final_results.to_csv(results_path, index=False, compression="gzip")
            unique_summaries_df.to_csv(pair_summary_path, index=False, compression="gzip")
            metadata = {
                "input": str(input_path),
                "top_genes": str(top_genes_path),
                "pair_file": str(pair_path),
                "learned_summary_dir": str(summary_dir),
                "feature_source": feature_source,
                "perturbation_key": args.perturbation_key,
                "control_label": args.control_label,
                "direction_reference": args.direction_reference,
                "standardize_scores": args.standardize_scores,
                "n_genes": len(genes),
                "n_pairs_input_rows": int(len(pairs)),
                "n_unique_pairs": int(len(unique)),
                "results_path": str(results_path),
                "pair_summary_path": str(pair_summary_path),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
            print(f"Wrote {results_path}")
            print(f"Wrote {pair_summary_path}")
            print(f"Wrote {metadata_path}")
    finally:
        if getattr(adata, "isbacked", False):
            adata.file.close()


if __name__ == "__main__":
    raise SystemExit(main())
