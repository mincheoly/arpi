#!/usr/bin/env python
"""Learn perturbation-specific MLP representations on Norman singles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import pandas as pd

ARPI_SRC = Path("/home/ubuntu/Github/arpi/src")
if ARPI_SRC.exists() and str(ARPI_SRC) not in sys.path:
    sys.path.insert(0, str(ARPI_SRC))

import arpi  # noqa: E402

DEFAULT_INPUT = Path("/data/result/state/norman/SE-600/singles.h5ad")
DEFAULT_PAIR_FILE = Path(
    "/data/result/ahlmanneltze/fdp_tpr_recreation_author_matched/double_perturbations_by_seed.csv"
)
DEFAULT_OUTPUT_DIR = Path("/data/result/arpi/norman/")
DEFAULT_OUTPUT_PREFIX = "norman_learned_representations"
DEFAULT_PERTURBATION_KEY = "gene"
DEFAULT_CONTROL_LABEL = "ctrl"
DEFAULT_FEATURE_SOURCES = ["SE-600M", "X_hvg_log1p"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Learn perturbation-specific MLP representations on Norman singles."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--pair-file", type=Path, default=DEFAULT_PAIR_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--perturbation-key", default=DEFAULT_PERTURBATION_KEY)
    parser.add_argument("--control-label", default=DEFAULT_CONTROL_LABEL)
    parser.add_argument(
        "--feature-sources",
        nargs="+",
        default=DEFAULT_FEATURE_SOURCES,
        help="Feature sources to learn perturbation-specific representations from.",
    )
    parser.add_argument("--hidden-layer-size", type=int, default=32)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.input)
    if args.perturbation_key not in adata.obs:
        raise KeyError(f"{args.input} is missing obs[{args.perturbation_key!r}]")
    if not args.pair_file.exists():
        raise FileNotFoundError(f"{args.pair_file} does not exist")

    pair_frame = pd.read_csv(args.pair_file)
    if "perturbation" not in pair_frame.columns:
        raise KeyError(f"{args.pair_file} is missing the perturbation column")
    labels = sorted(
        {
            label.strip()
            for perturbation in pair_frame["perturbation"].astype(str)
            for label in perturbation.split("+")
            if label.strip() and label.strip() != args.control_label
        }
    )

    manifest: dict[str, object] = {
        "input": str(args.input),
        "pair_file": str(args.pair_file),
        "output_dir": str(args.output_dir),
        "perturbation_key": args.perturbation_key,
        "control_label": args.control_label,
        "feature_sources": args.feature_sources,
        "labels": labels,
        "n_obs": int(adata.n_obs),
        "n_vars": int(adata.n_vars),
    }

    for feature_source in args.feature_sources:
        summary_path = args.output_dir / f"{args.output_prefix}_{feature_source}.csv.gz"
        if summary_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"{summary_path} already exists; pass --overwrite to replace it."
            )

        print(
            f"Running perturbation learning for {feature_source} on {len(labels)} labels...",
            flush=True,
        )
        summary = arpi.learn_perturbation_representations(
            adata,
            perturbation_key=args.perturbation_key,
            feature_source=feature_source,
            labels=labels,
            exclude_labels=(args.control_label,),
            hidden_layer_sizes=(args.hidden_layer_size,),
            cv_folds=args.cv_folds,
            max_iter=args.max_iter,
            random_state=args.random_state,
            cache_dir=args.output_dir / "cache",
            use_cache=True,
        )
        summary.to_csv(summary_path, index=False, compression="gzip")
        print(f"Wrote {summary_path}", flush=True)
        manifest[feature_source] = {
            "summary_path": str(summary_path),
            "n_labels": int(summary.shape[0]),
            "mean_oof_auc": float(summary["oof_auc"].mean()),
            "median_oof_auc": float(summary["oof_auc"].median()),
            "n_filtered": int(summary["filtered_out"].sum()),
        }

    manifest_path = args.output_dir / f"{args.output_prefix}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
