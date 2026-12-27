#!/usr/bin/env python3
"""Read-only structural and provenance audit of the Priority 6 CCEP dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable

import numpy as np


PROTOCOL = "HIPP-PRIORITY6-CCEP-DATASET-AUDIT-v3"
TRIAL = re.compile(
    r"^(?P<contact>\S+)\s+(?P<intensity>[0-9.]+)(?P<intensity_typo>ms)?ma\s+"
    r"(?P<pulse_width>[0-9.]+)ms\s+(?P<frequency>[0-9.]+)hz\s+"
    r"(?P<angle>parallel|perpend|perpendicular)\s+(?P<tissue>[A-Za-z]+_[A-Za-z]+)$",
    re.IGNORECASE,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def only(values: Iterable[str], label: str) -> str:
    unique = sorted(set(values))
    if len(unique) != 1:
        raise ValueError(f"{label} is not constant: {unique}")
    return unique[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full-hashes", action="store_true")
    args = parser.parse_args()
    root = args.dataset
    derivative = root / "derivatives" / "epochs"
    description = json.loads((root / "dataset_description.json").read_text(encoding="utf-8"))
    subjects = sorted(path.name for path in derivative.glob("sub-*") if path.is_dir())
    errors: list[str] = []
    anomalies: list[str] = []
    session_rows: list[dict[str, object]] = []
    input_files: dict[str, dict[str, object]] = {}
    metadata_paths = [root / "dataset_description.json", root / "README", root / "LICENSE"]

    for subject in subjects:
        subject_root = derivative / subject
        eeg_dir = subject_root / "eeg"
        ieeg_dir = subject_root / "ieeg"
        eeg_arrays = sorted(eeg_dir.glob(f"{subject}_task-ccepcoreg_run-*_epochs.npy"))
        ieeg_arrays = sorted(ieeg_dir.glob(f"{subject}_task-ccepcoreg_run-*_epochs.npy"))
        eeg_by_stem = {path.name.replace("_epochs.npy", ""): path for path in eeg_arrays}
        ieeg_by_stem = {path.name.replace("_epochs.npy", ""): path for path in ieeg_arrays}
        if set(eeg_by_stem) != set(ieeg_by_stem):
            errors.append(f"paired EEG/iEEG runs differ for {subject}")
            continue
        eeg_electrodes_path = eeg_dir / f"{subject}_task-ccepcoreg_electrodes.tsv"
        eeg_coordsystem_path = eeg_dir / f"{subject}_task-ccepcoreg_coordsystem.json"
        mni_path = ieeg_dir / f"{subject}_task-ccepcoreg_space-MNI152NLin2009aSym_electrodes.tsv"
        t1w_path = ieeg_dir / f"{subject}_task-ccepcoreg_space-T1w_electrodes.tsv"
        for path in (eeg_electrodes_path, eeg_coordsystem_path, mni_path, t1w_path):
            if not path.is_file():
                errors.append(f"missing coordinate metadata: {path}")
        eeg_electrodes = rows(eeg_electrodes_path)
        mni = {row["name"]: row for row in rows(mni_path)}
        native = {row["name"]: row for row in rows(t1w_path)}
        coordsystem = json.loads(eeg_coordsystem_path.read_text(encoding="utf-8"))
        metadata_paths.extend((eeg_electrodes_path, eeg_coordsystem_path, mni_path, t1w_path))
        for stem in sorted(eeg_by_stem):
            eeg_path = eeg_by_stem[stem]
            ieeg_path = ieeg_by_stem[stem]
            eeg_prefix = eeg_path.with_name(eeg_path.name.replace("_epochs.npy", ""))
            ieeg_prefix = ieeg_path.with_name(ieeg_path.name.replace("_epochs.npy", ""))
            eeg_channels_path = Path(str(eeg_prefix) + "_channels.tsv")
            ieeg_channels_path = Path(str(ieeg_prefix) + "_channels.tsv")
            eeg_epochs_path = Path(str(eeg_prefix) + "_epochs.tsv")
            ieeg_epochs_path = Path(str(ieeg_prefix) + "_epochs.tsv")
            eeg_json_path = Path(str(eeg_prefix) + "_epochs.json")
            ieeg_json_path = Path(str(ieeg_prefix) + "_epochs.json")
            paths = (
                eeg_channels_path,
                ieeg_channels_path,
                eeg_epochs_path,
                ieeg_epochs_path,
                eeg_json_path,
                ieeg_json_path,
            )
            if any(not path.is_file() for path in paths):
                errors.append(f"missing paired run metadata: {stem}")
                continue
            metadata_paths.extend(paths)
            eeg_channels = rows(eeg_channels_path)
            ieeg_channels = rows(ieeg_channels_path)
            eeg_epochs = rows(eeg_epochs_path)
            ieeg_epochs = rows(ieeg_epochs_path)
            eeg_shape = tuple(np.load(eeg_path, mmap_mode="r", allow_pickle=False).shape)
            ieeg_shape = tuple(np.load(ieeg_path, mmap_mode="r", allow_pickle=False).shape)
            if len(eeg_shape) != 3 or len(ieeg_shape) != 3:
                errors.append(f"non-three-dimensional epoch array: {stem}")
                continue
            if eeg_shape[0] != len(eeg_epochs) or ieeg_shape[0] != len(ieeg_epochs):
                errors.append(f"epoch-table/array trial count mismatch: {stem}")
            # EEG and iEEG artifact rejection was performed independently in
            # the published derivative. Therefore sessions/conditions are
            # paired, but retained trial indices are not guaranteed to align.
            # The release deliberately stores the inclusive EEG endpoint (1001
            # samples) but the iEEG endpoint is exclusive (1000 samples).
            if abs(eeg_shape[2] - ieeg_shape[2]) > 1:
                errors.append(f"paired EEG/iEEG sample count differs by more than one: {stem}")
            if eeg_shape[1] != len(eeg_channels) or ieeg_shape[1] != len(ieeg_channels):
                errors.append(f"channel-table/array count mismatch: {stem}")
            eeg_trial = only((row["trial_type"] for row in eeg_epochs), f"EEG trial type {stem}")
            ieeg_trial = only((row["trial_type"] for row in ieeg_epochs), f"iEEG trial type {stem}")
            if eeg_trial != ieeg_trial:
                errors.append(f"paired trial labels differ: {stem}")
            match = TRIAL.fullmatch(eeg_trial)
            if not match:
                errors.append(f"unparsed stimulation label: {stem}: {eeg_trial}")
                parameters = {}
                contact = ""
            else:
                parameters = match.groupdict()
                contact = parameters["contact"]
                if parameters.get("intensity_typo"):
                    anomalies.append(f"nonstandard intensity token normalized: {stem}: {eeg_trial}")
                if parameters.get("angle") == "perpend":
                    parameters["angle"] = "perpendicular"
            if contact not in mni or contact not in native:
                errors.append(f"stimulating contact absent from electrode tables: {stem}/{contact}")
                mni_xyz = [float("nan")] * 3
                native_xyz = [float("nan")] * 3
            else:
                mni_xyz = [float(mni[contact][key]) for key in ("x", "y", "z")]
                native_xyz = [float(native[contact][key]) for key in ("x", "y", "z")]
            eeg_frequency = only((row["sampling_frequency"] for row in eeg_channels), f"EEG frequency {stem}")
            ieeg_frequency = only((row["sampling_frequency"] for row in ieeg_channels), f"iEEG frequency {stem}")
            if eeg_frequency != ieeg_frequency:
                errors.append(f"paired sampling frequencies differ: {stem}")
            electrode_names = [row["name"] for row in eeg_electrodes]
            channel_names = [row["name"] for row in eeg_channels]
            if channel_names != electrode_names:
                errors.append(f"EEG channel/electrode order differs: {stem}")
            run = stem.rsplit("_run-", 1)[-1]
            session_rows.append(
                {
                    "subject": subject,
                    "run": run,
                    "stem": stem,
                    "eeg_epochs": eeg_path.relative_to(root).as_posix(),
                    "ieeg_epochs": ieeg_path.relative_to(root).as_posix(),
                    "eeg_channels": eeg_channels_path.relative_to(root).as_posix(),
                    "ieeg_channels": ieeg_channels_path.relative_to(root).as_posix(),
                    "eeg_trials": eeg_epochs_path.relative_to(root).as_posix(),
                    "trial_count": eeg_shape[0],
                    "ieeg_trial_count": ieeg_shape[0],
                    "trial_counts_equal": eeg_shape[0] == ieeg_shape[0],
                    "sample_count": eeg_shape[2],
                    "ieeg_sample_count": ieeg_shape[2],
                    "eeg_channel_count": eeg_shape[1],
                    "eeg_good_channel_count": sum(row["status"].lower() == "good" for row in eeg_channels),
                    "ieeg_channel_count": ieeg_shape[1],
                    "ieeg_good_channel_count": sum(row["status"].lower() == "good" for row in ieeg_channels),
                    "sampling_frequency_hz": float(eeg_frequency),
                    "trial_type": eeg_trial,
                    "stimulating_contact": contact,
                    "intensity_ma": float(parameters.get("intensity", "nan")),
                    "pulse_width_ms": float(parameters.get("pulse_width", "nan")),
                    "stimulation_frequency_hz": float(parameters.get("frequency", "nan")),
                    "angle": parameters.get("angle", ""),
                    "tissue": parameters.get("tissue", "").lower(),
                    "stimulating_contact_mni_m": mni_xyz,
                    "stimulating_contact_t1w_m": native_xyz,
                    "eeg_coordinate_system": coordsystem.get("EEGCoordinateSystem"),
                    "eeg_coordinate_units": coordsystem.get("EEGCoordinateUnits"),
                }
            )
            for path in (eeg_path, ieeg_path):
                relative = path.relative_to(root).as_posix()
                with path.open("rb") as stream:
                    header = stream.read(512)
                input_files[relative] = {
                    "bytes": path.stat().st_size,
                    "header_sha256": hashlib.sha256(header).hexdigest(),
                    **({"sha256": sha256(path)} if args.full_hashes else {}),
                }

    for path in sorted(set(metadata_paths)):
        relative = path.relative_to(root).as_posix()
        input_files[relative] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    tissue_counts: dict[str, int] = {}
    for row in session_rows:
        tissue_counts[str(row["tissue"])] = tissue_counts.get(str(row["tissue"]), 0) + 1
    report = {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "ok": not errors and len(subjects) == 36 and len(session_rows) == 323,
        "errors": errors,
        "anomalies": anomalies,
        "dataset_name": description.get("Name"),
        "bids_version": description.get("BIDSVersion"),
        "license": description.get("License"),
        "subjects": subjects,
        "subject_count": len(subjects),
        "session_count": len(session_rows),
        "paired_array_count": 2 * len(session_rows),
        "tissue_counts": tissue_counts,
        "trial_count_minimum": min((int(row["trial_count"]) for row in session_rows), default=0),
        "trial_count_maximum": max((int(row["trial_count"]) for row in session_rows), default=0),
        "ieeg_trial_count_minimum": min((int(row["ieeg_trial_count"]) for row in session_rows), default=0),
        "ieeg_trial_count_maximum": max((int(row["ieeg_trial_count"]) for row in session_rows), default=0),
        "equal_trial_count_session_count": sum(bool(row["trial_counts_equal"]) for row in session_rows),
        "trial_level_pairing_assumed": False,
        "eeg_sample_counts": sorted(set(int(row["sample_count"]) for row in session_rows)),
        "ieeg_sample_counts": sorted(set(int(row["ieeg_sample_count"]) for row in session_rows)),
        "eeg_good_channel_count_minimum": min((int(row["eeg_good_channel_count"]) for row in session_rows), default=0),
        "eeg_good_channel_count_maximum": max((int(row["eeg_good_channel_count"]) for row in session_rows), default=0),
        "sessions": session_rows,
        "inputs": input_files,
        "full_array_hashes": bool(args.full_hashes),
        "arrays_loaded_with_mmap": True,
        "participants_tsv_read": False,
        "shared_storage_touched": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("sessions", "inputs")}, indent=2, sort_keys=True))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
