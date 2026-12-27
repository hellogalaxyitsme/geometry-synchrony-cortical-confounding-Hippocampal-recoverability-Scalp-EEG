#!/usr/bin/env python3
"""Extract label-blind CCEP scalp targets and prestimulus nuisance bases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from empirical.stimulation_control import (  # noqa: E402
    average_reference,
    fiducial_head_coordinates,
    pca_targets,
    peak_topography,
    robust_channel_scales,
)
from simulation.cortical_restriction import basis_diagnostics, covariance_basis  # noqa: E402


PROTOCOL = "HIPP-ADVERSARIAL-CORTICAL-CONTROL-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def sample_index(seconds: float, zero_time: float, frequency: float) -> int:
    return int(round((seconds + zero_time) * frequency))


def endpoint_targets(mean_epoch: np.ndarray, config: dict[str, Any], frequency: float) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    zero = float(config["windows"]["zero_time_seconds"])
    windows = config["windows"]

    def take(key: str) -> tuple[np.ndarray, tuple[int, int]]:
        start_s, stop_s = (float(value) for value in windows[key])
        start = sample_index(start_s, zero, frequency)
        stop = sample_index(stop_s, zero, frequency)
        if start < 0 or stop > mean_epoch.shape[1] or start >= stop:
            raise ValueError(f"invalid endpoint window {key}: {start}:{stop}")
        return mean_epoch[:, start:stop], (start, stop)

    n1_response, n1_response_indices = take("n1_response_seconds")
    n2_response, n2_response_indices = take("n2_response_seconds")
    n1_baseline, n1_baseline_indices = take("n1_baseline_seconds")
    n2_baseline, n2_baseline_indices = take("n2_baseline_seconds")
    integrated_response = mean_epoch[:, n1_response_indices[0] : n2_response_indices[1]]
    integrated_baseline = mean_epoch[:, n1_baseline_indices[0] : n2_baseline_indices[1]]
    n1_r, n1_r_peak = peak_topography(n1_response)
    n1_b, n1_b_peak = peak_topography(n1_baseline)
    n2_r, n2_r_peak = peak_topography(n2_response)
    n2_b, n2_b_peak = peak_topography(n2_baseline)
    components = int(windows["integrated_pca_components"])
    pca_r, retained_r = pca_targets(integrated_response, components)
    pca_b, retained_b = pca_targets(integrated_baseline, components)
    targets = {
        "n1_peak_response": n1_r,
        "n1_peak_baseline": n1_b,
        "n2_peak_response": n2_r,
        "n2_peak_baseline": n2_b,
        "integrated_pca3_response": pca_r,
        "integrated_pca3_baseline": pca_b,
    }
    diagnostics = {
        "n1_response_peak_sample": n1_response_indices[0] + n1_r_peak,
        "n1_baseline_peak_sample": n1_baseline_indices[0] + n1_b_peak,
        "n2_response_peak_sample": n2_response_indices[0] + n2_r_peak,
        "n2_baseline_peak_sample": n2_baseline_indices[0] + n2_b_peak,
        "integrated_response_pca3_retained_fraction": retained_r,
        "integrated_baseline_pca3_retained_fraction": retained_b,
        "response_to_baseline_mean_energy_ratio": float(
            np.sum(integrated_response * integrated_response)
            / max(float(np.sum(integrated_baseline * integrated_baseline)), np.finfo(float).tiny)
        ),
    }
    return targets, diagnostics


def build(args: argparse.Namespace) -> dict[str, object]:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if config.get("protocol") != PROTOCOL or audit.get("ok") is not True:
        raise SystemExit("Priority 6 configuration or input audit failed")
    requested = set(args.subject or audit["subjects"])
    sessions = [row for row in audit["sessions"] if row["subject"] in requested]
    if requested != {row["subject"] for row in sessions}:
        raise ValueError("one or more requested CCEP subjects are absent")
    args.output.mkdir(parents=True, exist_ok=False)
    session_root = args.output / "sessions"
    montage_root = args.output / "montages"
    session_root.mkdir()
    montage_root.mkdir()
    reports: list[dict[str, object]] = []
    maximum_basis_error = 0.0

    for subject in sorted(requested):
        subject_rows = [row for row in sessions if row["subject"] == subject]
        first = subject_rows[0]
        eeg_dir = args.dataset / "derivatives" / "epochs" / subject / "eeg"
        electrodes_path = eeg_dir / f"{subject}_task-ccepcoreg_electrodes.tsv"
        coordsystem_path = eeg_dir / f"{subject}_task-ccepcoreg_coordsystem.json"
        electrode_rows = tsv(electrodes_path)
        names = np.asarray([row["name"] for row in electrode_rows], dtype=str)
        coordinates_mm = np.asarray(
            [[float(row[key]) for key in ("x", "y", "z")] for row in electrode_rows], dtype=np.float64
        )
        coordsystem = json.loads(coordsystem_path.read_text(encoding="utf-8"))
        if coordsystem.get("EEGCoordinateUnits") != "mm":
            raise ValueError(f"unexpected EEG units for {subject}")
        head_m = fiducial_head_coordinates(coordinates_mm, coordsystem["AnatomicalLandmarkCoordinates"])
        montage_path = montage_root / f"{subject}.npz"
        np.savez_compressed(montage_path, names=names, coordinates_t1w_mm=coordinates_mm, coordinates_head_m=head_m)

        for row in subject_rows:
            eeg_path = args.dataset / str(row["eeg_epochs"])
            channel_path = args.dataset / str(row["eeg_channels"])
            channel_rows = tsv(channel_path)
            channel_names = np.asarray([value["name"] for value in channel_rows], dtype=str)
            if not np.array_equal(channel_names, names):
                raise ValueError(f"channel/electrode order mismatch: {row['stem']}")
            good = np.flatnonzero(
                np.asarray([value["status"].lower() == config["preprocessing"]["channel_status"] for value in channel_rows])
            ).astype(np.int64)
            epochs = np.load(eeg_path, mmap_mode="r", allow_pickle=False)
            frequency = float(row["sampling_frequency_hz"])
            zero = float(config["windows"]["zero_time_seconds"])
            baseline_start = sample_index(float(config["windows"]["baseline_seconds"][0]), zero, frequency)
            baseline_stop = sample_index(float(config["windows"]["baseline_seconds"][1]), zero, frequency)
            baseline_epochs = np.asarray(epochs[:, good, baseline_start:baseline_stop], dtype=np.float64)
            scales = robust_channel_scales(baseline_epochs)
            scaled = np.asarray(epochs[:, good, :], dtype=np.float64) / scales[None, :, None]
            scaled = average_reference(scaled)
            mean_epoch = np.mean(scaled, axis=0)
            flat_baseline = scaled[:, :, baseline_start:baseline_stop].transpose(1, 0, 2).reshape(len(good), -1)
            flat_baseline -= flat_baseline.mean(axis=1, keepdims=True)
            covariance = flat_baseline @ flat_baseline.T / float(flat_baseline.shape[1])
            covariance_basis_matrix, _, covariance_retained = covariance_basis(
                covariance, float(config["preprocessing"]["covariance_retained_fraction"])
            )
            basis_report = basis_diagnostics(covariance_basis_matrix)
            maximum_basis_error = max(
                maximum_basis_error,
                basis_report["orthonormality_max_error"],
                basis_report["projector_idempotence_relative_error"],
            )
            targets, diagnostics = endpoint_targets(mean_epoch, config, frequency)
            output_path = session_root / f"{row['stem']}.npz"
            np.savez_compressed(
                output_path,
                good_indices=good,
                robust_scales=scales,
                covariance_basis=covariance_basis_matrix,
                **targets,
            )
            reports.append(
                {
                    "subject": subject,
                    "run": row["run"],
                    "stem": row["stem"],
                    "trial_count": int(epochs.shape[0]),
                    "good_channel_count": len(good),
                    "sampling_frequency_hz": frequency,
                    "covariance_rank": covariance_basis_matrix.shape[1],
                    "covariance_retained_fraction": covariance_retained,
                    "cache": output_path.relative_to(args.output).as_posix(),
                    "cache_sha256": sha256(output_path),
                    **diagnostics,
                }
            )
            del epochs, scaled, baseline_epochs, flat_baseline

    minimum_good = int(config["preprocessing"]["minimum_good_channels"])
    minimum_trials = int(config["preprocessing"]["minimum_trials"])
    expected_sessions = sum(row["subject"] in requested for row in audit["sessions"])
    report = {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "ok": bool(
            len(reports) == expected_sessions
            and all(int(row["good_channel_count"]) >= minimum_good for row in reports)
            and all(int(row["trial_count"]) >= minimum_trials for row in reports)
            and maximum_basis_error <= float(config["gates"]["maximum_basis_error"])
        ),
        "subjects": sorted(requested),
        "subject_count": len(requested),
        "session_count": len(reports),
        "minimum_good_channels": min(int(row["good_channel_count"]) for row in reports),
        "minimum_trials": min(int(row["trial_count"]) for row in reports),
        "maximum_covariance_basis_error": maximum_basis_error,
        "response_to_baseline_energy_ratio_median": float(
            np.median([float(row["response_to_baseline_mean_energy_ratio"]) for row in reports])
        ),
        "integrated_response_pca3_retained_fraction_median": float(
            np.median([float(row["integrated_response_pca3_retained_fraction"]) for row in reports])
        ),
        "sessions": reports,
        "input_audit": {"path": str(args.audit), "sha256": sha256(args.audit)},
        "config": {"path": str(args.config), "sha256": sha256(args.config)},
        "dataset_arrays_modified": False,
        "ieeg_waveforms_read": False,
        "participants_tsv_read": False,
        "shared_storage_touched": False,
    }
    report_path = args.output / "cache_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "sessions"}, indent=2, sort_keys=True))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--subject", action="append")
    args = parser.parse_args()
    return 0 if build(args)["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
