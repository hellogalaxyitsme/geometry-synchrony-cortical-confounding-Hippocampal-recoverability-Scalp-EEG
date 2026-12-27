#!/usr/bin/env python3
"""Privacy-minimal, read-only structural audit for Priority-3 ds004752 use."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable


PROTOCOL = "HIPP-DS004752-INPUT-AUDIT-v1"
SESSION_PATTERN = re.compile(r"^(sub-[0-9]+)_(ses-[0-9]+)_task-verbalWM_run-01$")
CONTACT_PATTERN = re.compile(r"^(.*?)([0-9]+)$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_field(block: bytes) -> str:
    return block.decode("ascii", errors="replace").strip()


@dataclass(frozen=True)
class EdfHeader:
    header_bytes: int
    records: int
    record_duration_seconds: float
    signal_count: int
    signal_labels: list[str]
    samples_per_record: list[int]
    samples_per_signal: list[int]
    sampling_frequencies: list[float]
    reserved: str


def parse_edf_header(path: Path) -> EdfHeader:
    with path.open("rb") as stream:
        fixed = stream.read(256)
        if len(fixed) != 256:
            raise ValueError(f"truncated EDF fixed header: {path}")
        header_bytes = int(text_field(fixed[184:192]))
        records = int(text_field(fixed[236:244]))
        duration = float(text_field(fixed[244:252]))
        signals = int(text_field(fixed[252:256]))
        if signals <= 0 or records <= 0 or duration <= 0.0:
            raise ValueError(f"invalid EDF dimensions: {path}")
        variable = stream.read(header_bytes - 256)
    if len(variable) != signals * 256:
        raise ValueError(f"truncated EDF variable header: {path}")
    offset = 0

    def fields(width: int) -> list[str]:
        nonlocal offset
        values = [
            text_field(variable[offset + index * width : offset + (index + 1) * width])
            for index in range(signals)
        ]
        offset += width * signals
        return values

    labels = fields(16)
    fields(80)  # transducer
    fields(8)  # physical dimension
    fields(8)  # physical minimum
    fields(8)  # physical maximum
    fields(8)  # digital minimum
    fields(8)  # digital maximum
    fields(80)  # prefiltering
    samples_per_record = [int(value) for value in fields(8)]
    fields(32)  # per-signal reserved
    if offset != len(variable):
        raise AssertionError("EDF parser did not consume the variable header")
    return EdfHeader(
        header_bytes=header_bytes,
        records=records,
        record_duration_seconds=duration,
        signal_count=signals,
        signal_labels=labels,
        samples_per_record=samples_per_record,
        samples_per_signal=[records * value for value in samples_per_record],
        sampling_frequencies=[value / duration for value in samples_per_record],
        reserved=text_field(fixed[192:236]),
    )


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def distribution(values: Iterable[object]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def canonical_scalp_name(name: str) -> str:
    aliases = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    return aliases.get(name, name)


def is_hippocampal_location(location: str) -> bool:
    """Match the atlas Hipp compartment, excluding parahippocampal PhG labels."""
    return location.strip().lower().startswith("hipp,")


def adjacent_contact(name: str, available: set[str]) -> str | None:
    match = CONTACT_PATTERN.match(name)
    if match is None:
        return None
    shaft, number_text = match.groups()
    number = int(number_text)
    outward = f"{shaft}{number + 1}"
    if outward in available:
        return outward
    inward = f"{shaft}{number - 1}"
    return inward if number > 1 and inward in available else None


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hash-edf", action="store_true")
    parser.add_argument("--hash-workers", type=int, default=2)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    if not dataset.is_dir():
        raise SystemExit(f"dataset does not exist: {dataset}")
    if not 1 <= args.hash_workers <= 2:
        raise SystemExit("hash-workers must be one or two")

    description = read_json(dataset / "dataset_description.json")
    errors: list[str] = []
    sessions: list[dict[str, Any]] = []
    sidecar_paths: set[Path] = {
        dataset / "dataset_description.json",
        dataset / "README",
        dataset / "CHANGES",
    }
    edf_paths: list[Path] = []

    eeg_files = sorted(dataset.glob("sub-*/ses-*/eeg/*_eeg.edf"))
    ieeg_files = sorted(dataset.glob("sub-*/ses-*/ieeg/*_ieeg.edf"))
    eeg_by_stem = {path.name.removesuffix("_eeg.edf"): path for path in eeg_files}
    ieeg_by_stem = {path.name.removesuffix("_ieeg.edf"): path for path in ieeg_files}
    stems = sorted(set(eeg_by_stem) | set(ieeg_by_stem))
    if description.get("DatasetDOI") != "doi:10.18112/openneuro.ds004752.v1.0.1":
        errors.append("dataset DOI/version differs from the declared OpenNeuro ds004752 v1.0.1 release")
    if len(eeg_files) != 68 or len(ieeg_files) != 68 or len(stems) != 68:
        errors.append(
            "expected exactly 68 EEG and 68 iEEG recordings with 68 paired stems"
        )

    for stem in stems:
        match = SESSION_PATTERN.match(stem)
        if match is None:
            errors.append(f"unexpected recording stem: {stem}")
            continue
        subject, session = match.groups()
        eeg = eeg_by_stem.get(stem)
        ieeg = ieeg_by_stem.get(stem)
        if eeg is None or ieeg is None:
            errors.append(f"unpaired modality: {stem}")
            continue
        eeg_dir, ieeg_dir = eeg.parent, ieeg.parent
        eeg_channels_path = eeg_dir / f"{stem}_channels.tsv"
        ieeg_channels_path = ieeg_dir / f"{stem}_channels.tsv"
        eeg_events_path = eeg_dir / f"{stem}_events.tsv"
        ieeg_events_path = ieeg_dir / f"{stem}_events.tsv"
        eeg_json_path = eeg_dir / f"{stem}_eeg.json"
        ieeg_json_path = ieeg_dir / f"{stem}_ieeg.json"
        eeg_events_json_path = eeg_dir / f"{stem}_events.json"
        ieeg_events_json_path = ieeg_dir / f"{stem}_events.json"
        electrodes_path = ieeg_dir / f"{stem}_electrodes.tsv"
        electrodes_json_path = ieeg_dir / f"{stem}_electrodes.json"
        required = (
            eeg_channels_path,
            ieeg_channels_path,
            eeg_events_path,
            ieeg_events_path,
            eeg_json_path,
            ieeg_json_path,
            eeg_events_json_path,
            ieeg_events_json_path,
            electrodes_path,
            electrodes_json_path,
        )
        missing = [relative(path, dataset) for path in required if not path.is_file()]
        if missing:
            errors.append(f"missing sidecars for {stem}: {missing}")
            continue
        sidecar_paths.update(required)
        edf_paths.extend((eeg, ieeg))

        eeg_header = parse_edf_header(eeg)
        ieeg_header = parse_edf_header(ieeg)
        eeg_channels = read_tsv(eeg_channels_path)
        ieeg_channels = read_tsv(ieeg_channels_path)
        eeg_events = read_tsv(eeg_events_path)
        ieeg_events = read_tsv(ieeg_events_path)
        eeg_json = read_json(eeg_json_path)
        ieeg_json = read_json(ieeg_json_path)
        electrodes = read_tsv(electrodes_path)

        local_errors: list[str] = []
        eligibility_exclusions: list[str] = []
        eeg_names = [row["name"] for row in eeg_channels]
        ieeg_names = [row["name"] for row in ieeg_channels]
        if eeg_header.signal_labels != eeg_names:
            local_errors.append("EEG EDF/channel label mismatch")
        if ieeg_header.signal_labels != ieeg_names:
            local_errors.append("iEEG EDF/channel label mismatch")
        if len(eeg_events) != len(ieeg_events) or not eeg_events:
            local_errors.append("event count mismatch or empty session")
        metadata_columns = (
            "duration",
            "nTrial",
            "SetSize",
            "ProbeLetter",
            "Match",
            "Correct",
            "ResponseTime",
            "Artifact",
        )
        maximum_event_time_error = 0.0
        if len(eeg_events) == len(ieeg_events):
            for index, (eeg_event, ieeg_event) in enumerate(zip(eeg_events, ieeg_events)):
                if any(eeg_event[key] != ieeg_event[key] for key in metadata_columns):
                    local_errors.append(f"event metadata mismatch at row {index + 1}")
                    break
                eeg_begin = (int(eeg_event["begSample"]) - 1) / float(eeg_json["SamplingFrequency"])
                ieeg_begin = (int(ieeg_event["begSample"]) - 1) / float(ieeg_json["SamplingFrequency"])
                eeg_end = int(eeg_event["endSample"]) / float(eeg_json["SamplingFrequency"])
                ieeg_end = int(ieeg_event["endSample"]) / float(ieeg_json["SamplingFrequency"])
                maximum_event_time_error = max(
                    maximum_event_time_error,
                    abs(eeg_begin - ieeg_begin),
                    abs(eeg_end - ieeg_end),
                )
        if maximum_event_time_error > 1e-12:
            local_errors.append("EEG/iEEG event sample times differ")
        eeg_frequency = float(eeg_json["SamplingFrequency"])
        ieeg_frequency = float(ieeg_json["SamplingFrequency"])
        if any(abs(value - eeg_frequency) > 1e-12 for value in eeg_header.sampling_frequencies):
            local_errors.append("EEG header/JSON sampling mismatch")
        if any(abs(value - ieeg_frequency) > 1e-12 for value in ieeg_header.sampling_frequencies):
            local_errors.append("iEEG header/JSON sampling mismatch")
        maximum_eeg_event_sample = max(int(row["endSample"]) for row in eeg_events)
        maximum_ieeg_event_sample = max(int(row["endSample"]) for row in ieeg_events)
        if maximum_eeg_event_sample > min(eeg_header.samples_per_signal):
            local_errors.append("EEG events exceed EDF samples")
        if maximum_ieeg_event_sample > min(ieeg_header.samples_per_signal):
            local_errors.append("iEEG events exceed EDF samples")

        available = set(ieeg_names)
        hippocampal = [
            row
            for row in electrodes
            if is_hippocampal_location(row.get("AnatomicalLocation", ""))
        ]
        hippocampal_names = [row["name"] for row in hippocampal]
        if not hippocampal_names:
            eligibility_exclusions.append("no atlas-labelled hippocampal contact")
        if not set(hippocampal_names).issubset(available):
            local_errors.append("hippocampal electrode absent from channels")
        bipolar_pairs = [
            [name, neighbor]
            for name in hippocampal_names
            if (neighbor := adjacent_contact(name, available)) is not None
        ]
        if not bipolar_pairs:
            eligibility_exclusions.append(
                "no hippocampal contact has an adjacent bipolar neighbor"
            )

        canonical_eeg = [canonical_scalp_name(name) for name in eeg_names]
        if len(set(canonical_eeg)) != len(canonical_eeg):
            local_errors.append("canonical scalp aliases collide")
        if local_errors:
            errors.extend(f"{stem}: {message}" for message in local_errors)

        sessions.append(
            {
                "subject": subject,
                "session": session,
                "stem": stem,
                "eeg_edf": relative(eeg, dataset),
                "ieeg_edf": relative(ieeg, dataset),
                "eeg_edf_bytes": eeg.stat().st_size,
                "ieeg_edf_bytes": ieeg.stat().st_size,
                "eeg_channels": eeg_names,
                "canonical_eeg_channels": canonical_eeg,
                "ieeg_channel_count": len(ieeg_names),
                "hippocampal_contacts": [
                    {
                        "name": row["name"],
                        "x": float(row["x"]),
                        "y": float(row["y"]),
                        "z": float(row["z"]),
                        "anatomical_location": row["AnatomicalLocation"],
                        "bipolar_neighbor": adjacent_contact(row["name"], available),
                        "usable_for_bipolar_derivation": adjacent_contact(
                            row["name"], available
                        )
                        is not None,
                    }
                    for row in hippocampal
                ],
                "hippocampal_bipolar_pairs": bipolar_pairs,
                "events": len(eeg_events),
                "artifact_events": sum(int(row["Artifact"]) != 0 for row in eeg_events),
                "correct_nonartifact_events": sum(
                    int(row["Artifact"]) == 0 and int(row["Correct"]) == 1
                    for row in eeg_events
                ),
                "set_size_distribution": distribution(row["SetSize"] for row in eeg_events),
                "eeg_sampling_frequency": eeg_frequency,
                "ieeg_sampling_frequency": ieeg_frequency,
                "maximum_event_alignment_error_seconds": maximum_event_time_error,
                "eeg_samples": min(eeg_header.samples_per_signal),
                "ieeg_samples": min(ieeg_header.samples_per_signal),
                "eeg_header": asdict(eeg_header),
                "ieeg_header": asdict(ieeg_header),
                "ok": not local_errors,
                "errors": local_errors,
                "priority3_eligible": not local_errors and not eligibility_exclusions,
                "priority3_eligibility_exclusions": eligibility_exclusions,
            }
        )

    subject_names = sorted({row["subject"] for row in sessions})
    if len(subject_names) != 15:
        errors.append("expected exactly 15 deidentified subject codes")
    subject_channel_sets = {
        subject: set.intersection(
            *(set(row["canonical_eeg_channels"]) for row in sessions if row["subject"] == subject)
        )
        for subject in subject_names
    }
    common_channels = sorted(set.intersection(*subject_channel_sets.values()))
    union_channels = sorted(set.union(*subject_channel_sets.values()))
    hippocampal_subjects = sorted(
        {row["subject"] for row in sessions if row["hippocampal_contacts"]}
    )
    eligible_subjects = sorted(
        {row["subject"] for row in sessions if row["priority3_eligible"]}
    )

    metadata_manifest = []
    for path in sorted(sidecar_paths):
        metadata_manifest.append(
            {
                "path": relative(path, dataset),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    edf_manifest: list[dict[str, Any]] = []
    if args.hash_edf:
        with ThreadPoolExecutor(max_workers=args.hash_workers) as executor:
            hashes = list(executor.map(sha256, sorted(edf_paths)))
        edf_manifest = [
            {"path": relative(path, dataset), "bytes": path.stat().st_size, "sha256": digest}
            for path, digest in zip(sorted(edf_paths), hashes)
        ]

    report = {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "ok": not errors,
        "errors": errors,
        "privacy_policy": "participants.tsv not read; public deidentified recording codes only",
        "dataset_root": str(dataset),
        "dataset_description": {
            key: description.get(key)
            for key in ("Name", "BIDSVersion", "DatasetType", "License", "DatasetDOI")
        },
        "subjects": subject_names,
        "subject_count": len(subject_names),
        "hippocampal_subjects": hippocampal_subjects,
        "hippocampal_subject_count": len(hippocampal_subjects),
        "priority3_eligible_subjects": eligible_subjects,
        "priority3_eligible_subject_count": len(eligible_subjects),
        "session_count": len(sessions),
        "paired_eeg_ieeg_sessions": sum(row["ok"] for row in sessions),
        "priority3_eligible_session_count": sum(
            row["priority3_eligible"] for row in sessions
        ),
        "priority3_eligibility_exclusion_distribution": distribution(
            reason
            for row in sessions
            for reason in row["priority3_eligibility_exclusions"]
        ),
        "session_count_distribution": distribution(
            sum(row["subject"] == subject for row in sessions) for subject in subject_names
        ),
        "event_count_distribution": distribution(row["events"] for row in sessions),
        "scalp_channel_count_distribution": distribution(
            len(row["canonical_eeg_channels"]) for row in sessions
        ),
        "ieeg_channel_count_distribution": distribution(
            row["ieeg_channel_count"] for row in sessions
        ),
        "hippocampal_contact_count_distribution": distribution(
            len(row["hippocampal_contacts"]) for row in sessions
        ),
        "usable_hippocampal_bipolar_pair_count_distribution": distribution(
            len(row["hippocampal_bipolar_pairs"]) for row in sessions
        ),
        "unusable_hippocampal_contact_count": sum(
            sum(
                not contact["usable_for_bipolar_derivation"]
                for contact in row["hippocampal_contacts"]
            )
            for row in sessions
        ),
        "common_canonical_scalp_channels_all_subjects": common_channels,
        "common_canonical_scalp_channel_count": len(common_channels),
        "union_canonical_scalp_channels": union_channels,
        "union_canonical_scalp_channel_count": len(union_channels),
        "sampling_frequency_pairs": distribution(
            f"{row['eeg_sampling_frequency']:g}/{row['ieeg_sampling_frequency']:g}"
            for row in sessions
        ),
        "total_events": sum(row["events"] for row in sessions),
        "total_artifact_events": sum(row["artifact_events"] for row in sessions),
        "total_correct_nonartifact_events": sum(
            row["correct_nonartifact_events"] for row in sessions
        ),
        "maximum_event_alignment_error_seconds": max(
            (row["maximum_event_alignment_error_seconds"] for row in sessions), default=math.inf
        ),
        "sessions": sessions,
        "metadata_manifest": metadata_manifest,
        "edf_payload_hashes_computed": args.hash_edf,
        "edf_manifest": edf_manifest,
        "shared_storage_touched": False,
    }
    atomic_json(args.output, report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "ok",
                    "errors",
                    "subject_count",
                    "hippocampal_subject_count",
                    "priority3_eligible_subject_count",
                    "session_count",
                    "paired_eeg_ieeg_sessions",
                    "priority3_eligible_session_count",
                    "priority3_eligibility_exclusion_distribution",
                    "total_events",
                    "total_artifact_events",
                    "common_canonical_scalp_channels_all_subjects",
                    "scalp_channel_count_distribution",
                    "hippocampal_contact_count_distribution",
                    "maximum_event_alignment_error_seconds",
                    "edf_payload_hashes_computed",
                    "shared_storage_touched",
                )
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
