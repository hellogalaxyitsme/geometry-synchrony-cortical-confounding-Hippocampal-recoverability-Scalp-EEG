#!/usr/bin/env python3
"""Run scale-free resolution checks on New York Head cortical operators."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from anatomical.cortical_benchmark import (  # noqa: E402
    CorticalBenchmark,
    load_cortical_benchmark,
    validate_cortical_benchmark,
)
from anatomical.nyhead_adapter import build_nyhead_cortical_benchmark  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("artifact_10k", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def normalized_area_covariance(
    benchmark: CorticalBenchmark,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int, float]:
    leadfield = np.asarray(benchmark.cortical_leadfield_native, dtype=np.float64)
    weights = np.asarray(benchmark.cortical_area_weights_m2, dtype=np.float64)
    weighted = leadfield * np.sqrt(weights)[None, :]
    covariance = weighted @ weighted.T
    covariance = 0.5 * (covariance + covariance.T)
    trace = float(np.trace(covariance))
    if not np.isfinite(trace) or trace <= 0.0:
        raise ValueError("area-integrated native covariance has nonpositive trace")
    covariance /= trace
    singular_values = np.linalg.svd(weighted, compute_uv=False)
    tolerance = (
        max(weighted.shape) * np.finfo(float).eps * float(singular_values[0])
    )
    rank = int(np.count_nonzero(singular_values > tolerance))
    probabilities = singular_values**2 / np.sum(singular_values**2)
    nonzero_probabilities = probabilities[probabilities > 0.0]
    effective_rank = float(
        np.exp(-np.sum(nonzero_probabilities * np.log(nonzero_probabilities)))
    )
    normalized_eigenvalues = np.sort(probabilities)
    return (
        covariance,
        normalized_eigenvalues,
        singular_values,
        tolerance,
        rank,
        effective_rank,
    )


def resolution_record(
    benchmark: CorticalBenchmark,
    covariance: np.ndarray,
    eigenvalues: np.ndarray,
    singular_values: np.ndarray,
    rank_tolerance: float,
    rank: int,
    effective_rank: float,
) -> dict[str, object]:
    validation = validate_cortical_benchmark(benchmark, verify_checksum=False)
    return {
        "resolution": benchmark.manifest["source_resolution"],
        "sources": benchmark.number_of_sources,
        "triangles": int(benchmark.cortical_triangles.shape[0]),
        "surface_area_m2": float(np.sum(benchmark.cortical_area_weights_m2)),
        "common_average_relative_residual": validation[
            "common_average_relative_residual"
        ],
        "normal_projection_relative_error": benchmark.manifest[
            "normal_projection_relative_error"
        ],
        "area_covariance_trace_after_normalization": float(np.trace(covariance)),
        "area_covariance_numerical_rank": rank,
        "leadfield_rank_tolerance": rank_tolerance,
        "leadfield_smallest_retained_singular_value": float(
            singular_values[rank - 1]
        ),
        "leadfield_smallest_retained_to_largest_singular_ratio": float(
            singular_values[rank - 1] / singular_values[0]
        ),
        "area_covariance_effective_rank": effective_rank,
        "area_covariance_smallest_eigenvalue": float(eigenvalues[0]),
        "area_covariance_largest_eigenvalue": float(eigenvalues[-1]),
    }


def main() -> int:
    args = parse_args()
    artifact_10k = load_cortical_benchmark(args.artifact_10k)
    if artifact_10k.manifest["source_resolution"] != "10K":
        raise SystemExit("artifact_10k does not declare 10K resolution")
    benchmarks = {
        "2K": build_nyhead_cortical_benchmark(args.model, resolution="2K"),
        "5K": build_nyhead_cortical_benchmark(args.model, resolution="5K"),
        "10K": artifact_10k,
    }
    names = {key: value.sensor_names for key, value in benchmarks.items()}
    if names["2K"] != names["5K"] or names["5K"] != names["10K"]:
        raise ValueError("resolution variants have different ordered electrodes")
    if not (
        np.array_equal(
            benchmarks["2K"].electrode_positions_m,
            benchmarks["5K"].electrode_positions_m,
        )
        and np.array_equal(
            benchmarks["5K"].electrode_positions_m,
            benchmarks["10K"].electrode_positions_m,
        )
    ):
        raise ValueError("resolution variants have different electrode coordinates")

    covariances: dict[str, np.ndarray] = {}
    records: list[dict[str, object]] = []
    for resolution in ("2K", "5K", "10K"):
        (
            covariance,
            eigenvalues,
            singular_values,
            rank_tolerance,
            rank,
            effective_rank,
        ) = normalized_area_covariance(benchmarks[resolution])
        covariances[resolution] = covariance
        records.append(
            resolution_record(
                benchmarks[resolution],
                covariance,
                eigenvalues,
                singular_values,
                rank_tolerance,
                rank,
                effective_rank,
            )
        )
    reference = covariances["10K"]
    denominator = float(np.linalg.norm(reference, ord="fro"))
    convergence = {
        resolution: float(
            np.linalg.norm(covariances[resolution] - reference, ord="fro")
            / denominator
        )
        for resolution in ("2K", "5K", "10K")
    }
    report = {
        "schema_version": 1,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_kind": "cortical_only_scale_free_resolution_check",
        "model_sha256": artifact_10k.manifest["input_sha256"]["sa_nyhead.mat"],
        "leadfield_physical_scale_status": "not_established",
        "amplitude_or_snr_metrics_computed": False,
        "hippocampal_operator_used": False,
        "covariance_definition": (
            "C = L diag(vertex_area_m2) L^T, normalized to unit trace"
        ),
        "ordered_electrodes_identical": True,
        "electrode_coordinates_identical": True,
        "resolutions": records,
        "relative_frobenius_distance_to_10k": convergence,
        "ok": all(record["area_covariance_numerical_rank"] == 230 for record in records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
