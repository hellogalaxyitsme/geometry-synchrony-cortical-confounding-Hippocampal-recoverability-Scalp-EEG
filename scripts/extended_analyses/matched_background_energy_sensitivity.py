#!/usr/bin/env python3
"""Matched-background and multi-energy sensitivity analysis for blind estimators.

Evaluates all seven ground-truth-blind estimators (Sparse L1, depth-balanced IAS,
LCMV, Hierarchical sparse-group, FastICA baseline K=7 contrast, eLORETA-type, MNE)
across all 50 mismatched HCP anatomy pairs x 36 patients x 323 sessions on the
primary integrated_pca3 endpoint under:
  - 3 energy scales: 0.25x, 1.0x, and 4.0x the 0.4187 calibration reference
  - 3 class-comparison arms:
      (1) cross_class:         (Baseline + H) vs. Stimulation
      (2) matched_baseline:    (Baseline + H) vs. Baseline
      (3) matched_stimulation: (Stimulation + H) vs. Stimulation
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from empirical.working_memory import roc_auc  # noqa: E402
from empirical.stimulation_control import (  # noqa: E402
    interpolate_rows,
    spherical_interpolation,
    transform_patient_operator,
)
from empirical.estimators import (  # noqa: E402
    eloreta_type_operator,
    lcmv_operator,
    minimum_norm_operator,
)
from empirical.source_scores import factor_covariance, stable_anatomical_log_power_ratio  # noqa: E402
from empirical.injection_sources import build_injection_sources  # noqa: E402
from empirical.injection_benchmark import (  # noqa: E402
    added_signal_ratio_from_total_energy_ratio,
    anatomy_derangement,
    balanced_source_schedule,
    stochastic_factor_injection_covariance,
)
from workflows.run_injection_benchmark_pairs import inverse_score, sparse_score  # noqa: E402
from scripts.extended_analyses.ias_depth_balanced_benchmark import (  # noqa: E402
    _bootstrap_mean_ci,
    _select_blind_ica_ratio,
    ias_gamma_depth_balanced,
)
from theory.recoverability import helmert_reference  # noqa: E402

ENERGY_MULTIPLIERS = (0.25, 1.0, 4.0)
METHODS = (
    "sparse_l1",
    "ias_depth_balanced_iso",
    "lcmv",
    "hierarchical_sparse_group",
    "fastica_baseline_k7_blind_contrast",
    "eloreta_type",
    "minimum_norm",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(rows[0].keys())
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _ica_contrast_val(unmixing: np.ndarray, k_sel: int, cov: np.ndarray) -> float:
    tiny = np.finfo(float).tiny
    powers = np.einsum("is,st,it->i", unmixing, cov, unmixing, optimize=True)
    other = np.arange(unmixing.shape[0]) != k_sel
    return float(np.log(max(float(powers[k_sel]), tiny) / max(float(np.mean(powers[other])), tiny)))


def _run_pair(args_tuple: tuple[str, str, dict[str, Any], dict[str, Any], Path, Path]) -> dict[str, Any]:
    det_sub, src_sub, config, cache_report, cache_root, ica_cache_dir = args_tuple
    p6_root = Path(config["priority6_root"])
    hipp_fwd_root = Path(config["hippunfold_forward_root"])
    calibration = json.loads(Path(config["calibration_report"]).read_text(encoding="utf-8"))
    total_ratio = float(calibration["mesial_event_physical_calibration"]["injection_calibration_energy_ratio"])
    base_added_ratio = added_signal_ratio_from_total_energy_ratio(total_ratio)

    with np.load(p6_root / "bundles" / det_sub / "bundle.npz", allow_pickle=False) as arc:
        detector = {name: np.asarray(arc[name]) for name in arc.files}
    with np.load(p6_root / "bundles" / src_sub / "bundle.npz", allow_pickle=False) as arc:
        src_montage_pos = np.asarray(arc["montage_positions_head_m"], dtype=np.float64)

    src_fwd = hipp_fwd_root / src_sub
    src_lf = np.load(src_fwd / "hippunfold-hippocampal-fixed-leadfield.npy", mmap_mode="r", allow_pickle=False)
    with np.load(src_fwd / "hippunfold-hippocampal-source-metadata.npz", allow_pickle=False) as sm:
        src_meta = {
            k: np.asarray(sm[k])
            for k in ("positions_m", "area_weights_m2", "longitudinal_coordinate", "proximal_distal_coordinate", "hemisphere_code")
        }
    sources, _ = build_injection_sources(src_lf, src_meta, config["source_ensemble"], src_sub, int(config["master_seed"]))
    src_ranks = np.asarray([s.factor.shape[1] for s in sources], dtype=np.int64)
    src_offsets = np.concatenate(([0], np.cumsum(src_ranks)))
    src_matrix = np.column_stack([s.factor for s in sources])

    ep = "integrated_pca3"
    schedule = balanced_source_schedule(len(cache_report["sessions"]), len(sources), int(config["master_seed"]), "source_schedule", ep)
    methods_cfg = config["methods"]

    mapped_det: dict[str, dict[str, np.ndarray]] = {}
    mapped_src: dict[str, np.ndarray] = {}
    # key: (patient, stem, method) -> dict of raw scores: base, resp, b_0.25, b_1.0, b_4.0, r_0.25, r_1.0, r_4.0
    out_scores: dict[tuple[str, str, str], tuple[float, ...]] = {}

    for session_index, session in enumerate(cache_report["sessions"]):
        patient = str(session["subject"])
        stem = str(session["stem"])
        if patient not in mapped_det:
            with np.load(cache_root / "montages" / f"{patient}.npz", allow_pickle=False) as montage:
                patient_pos = np.asarray(montage["coordinates_head_m"], dtype=np.float64)
            det_interp = spherical_interpolation(
                np.asarray(detector["montage_positions_head_m"], dtype=np.float64),
                patient_pos,
                int(config["interpolation"]["neighbours"]),
                float(config["interpolation"]["sigma_degrees"]),
            )
            h_shape = detector["hippocampal_factors"].shape
            mapped_h = interpolate_rows(
                np.asarray(detector["hippocampal_factors"], dtype=np.float64).transpose(1, 0, 2).reshape(h_shape[1], -1),
                det_interp,
            ).reshape(len(patient_pos), h_shape[0], h_shape[2]).transpose(1, 0, 2)
            mapped_det[patient] = {
                "smooth": interpolate_rows(np.asarray(detector["smooth_topographies"], dtype=np.float64), det_interp),
                "hippocampus": mapped_h,
            }
            src_interp = spherical_interpolation(
                src_montage_pos,
                patient_pos,
                int(config["interpolation"]["neighbours"]),
                float(config["interpolation"]["sigma_degrees"]),
            )
            mapped_src[patient] = interpolate_rows(src_matrix, src_interp)

        with np.load(cache_root / str(session["cache"]), allow_pickle=False) as cache:
            arrays = {name: np.asarray(cache[name], dtype=np.float64) for name in cache.files}
        good = np.asarray(arrays["good_indices"], dtype=np.int64)
        scales = np.asarray(arrays["robust_scales"], dtype=np.float64)
        contrast = np.asarray(helmert_reference(len(good)), dtype=np.float64)

        smooth = contrast @ transform_patient_operator(mapped_det[patient]["smooth"], good, scales)
        h_cols = []
        h_groups = []
        for f_idx, rank in enumerate(np.asarray(detector["factor_ranks"], dtype=np.int64)):
            t = contrast @ transform_patient_operator(mapped_det[patient]["hippocampus"][f_idx, :, : int(rank)], good, scales)
            h_cols.extend(t[:, c] for c in range(t.shape[1]))
            h_groups.extend([2 + f_idx] * t.shape[1])
        hipp = np.column_stack(h_cols)
        gain = np.column_stack((smooth, hipp))
        cort_idx = np.arange(smooth.shape[1], dtype=np.int64)
        hipp_idx = np.arange(smooth.shape[1], gain.shape[1], dtype=np.int64)
        group_ids = np.concatenate((np.repeat([0, 1], [smooth.shape[1] // 2, smooth.shape[1] - smooth.shape[1] // 2]), np.asarray(h_groups, dtype=np.int64)))
        groups = [np.flatnonzero(group_ids == v) for v in np.unique(group_ids)]
        norm_gain = gain / np.linalg.norm(gain, axis=0)[None, :]

        with np.load(ica_cache_dir / f"{stem}.npz", allow_pickle=False) as ic:
            W_b7 = np.asarray(ic["unmixing_b7"], dtype=np.float64)
        k_b7 = _select_blind_ica_ratio(W_b7, hipp, smooth)

        resp_cov = factor_covariance(contrast @ arrays[f"{ep}_response"])
        base_cov = factor_covariance(contrast @ arrays[f"{ep}_baseline"])
        src_idx = int(schedule[session_index])
        start, stop = int(src_offsets[src_idx]), int(src_offsets[src_idx + 1])
        src_factor = contrast @ transform_patient_operator(mapped_src[patient][:, start:stop], good, scales)

        # Build the 8 covariances: base, resp, base+H(0.25,1,4), resp+H(0.25,1,4)
        # Note: scale injected excess proportionally to the respective background covariance trace
        # so added-to-background energy ratio is strictly matched across both arms!
        cov_list = [base_cov, resp_cov]
        for mult in ENERGY_MULTIPLIERS:
            c_bh, _ = stochastic_factor_injection_covariance(base_cov, src_factor, base_added_ratio * mult)
            cov_list.append(c_bh)
        for mult in ENERGY_MULTIPLIERS:
            c_rh, _ = stochastic_factor_injection_covariance(resp_cov, src_factor, base_added_ratio * mult)
            cov_list.append(c_rh)

        # Linear inverse operators (fitted only from detector gain + baseline_covariance)
        norms = np.linalg.norm(gain, axis=0)
        variances = (norms / np.max(norms)) ** (-2.0 * float(methods_cfg["minimum_norm"]["depth_exponent"]))
        op_mne = minimum_norm_operator(gain, base_cov, float(methods_cfg["minimum_norm"]["parameter"]), variances)
        op_elo, _ = eloreta_type_operator(
            gain, base_cov, float(methods_cfg["eloreta_type"]["parameter"]),
            maximum_iterations=int(methods_cfg["eloreta_type"]["maximum_iterations"]),
            tolerance=float(methods_cfg["eloreta_type"]["tolerance"]),
        )
        op_lcmv = lcmv_operator(gain, base_cov, float(methods_cfg["lcmv"]["parameter"]))
        npow = np.einsum("is,st,it->i", op_lcmv, base_cov, op_lcmv, optimize=True)
        op_lcmv = op_lcmv / np.sqrt(np.maximum(npow, np.finfo(float).tiny))[:, None]

        out_scores[(patient, stem, "minimum_norm")] = tuple(inverse_score(op_mne, c, hipp_idx, cort_idx) for c in cov_list)
        out_scores[(patient, stem, "eloreta_type")] = tuple(inverse_score(op_elo, c, hipp_idx, cort_idx) for c in cov_list)
        out_scores[(patient, stem, "lcmv")] = tuple(inverse_score(op_lcmv, c, hipp_idx, cort_idx) for c in cov_list)
        out_scores[(patient, stem, "fastica_baseline_k7_blind_contrast")] = tuple(_ica_contrast_val(W_b7, k_b7, c) for c in cov_list)

        for smeth in ("sparse_l1", "hierarchical_sparse_group"):
            vals = []
            for c in cov_list:
                v, _ = sparse_score(smeth, norm_gain, c, hipp_idx, cort_idx, groups, methods_cfg[smeth])
                vals.append(float(v))
            out_scores[(patient, stem, smeth)] = tuple(vals)

        ias_vals = []
        for c in cov_list:
            X, _ = ias_gamma_depth_balanced(gain, None, c, eta=0.01, noise_reg=0.05, covariance_components=3, max_iter=250, tol=1e-4)
            ias_vals.append(float(stable_anatomical_log_power_ratio(X, hipp_idx, cort_idx)))
        out_scores[(patient, stem, "ias_depth_balanced_iso")] = tuple(ias_vals)

    return {"det": det_sub, "src": src_sub, "scores": out_scores}


def main() -> int:
    parser = argparse.ArgumentParser()
    deriv = Path(os.environ.get("HIPP_DERIVATIVES_ROOT", "derivatives"))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/priority7b_cortical_method_control_v2.json")
    parser.add_argument("--ica-cache-dir", type=Path, default=deriv / "extended_analyses_outputs/fastica_ablation/session_ica_cache")
    parser.add_argument("--ccep-anatomy-csv", type=Path, default=deriv / "extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    subjects = [s.strip() for s in (PROJECT_ROOT / str(config["hcp_subjects_file"])).read_text(encoding="utf-8").splitlines() if s.strip()]
    mapping = anatomy_derangement(subjects, int(config["cross_anatomy"]["cyclic_offset"]))
    pairs = [(d, mapping[d]) for d in subjects]
    cache_root = Path(config["priority6_root"]) / "cache"
    cache_report = json.loads((cache_root / "cache_report.json").read_text(encoding="utf-8"))
    ica_cache_dir = args.ica_cache_dir

    # Load anatomy metadata for extra-mesial gray-gray subset (n=112)
    anat_csv = args.ccep_anatomy_csv
    extra_mesial_gr_gr: set[str] = set()
    with anat_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["tissue_class"] == "gr_gr" and row["nearest_gm_lobe"] != "Mesial temporal":
                extra_mesial_gr_gr.add(str(row["stem"]))

    print(json.dumps({"stage": "matched_bg_start", "pairs": len(pairs), "workers": args.workers, "utc": _now()}), flush=True)
    acc: dict[tuple[str, str, str], list[tuple[float, ...]]] = defaultdict(list)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_pair, (d, s, config, cache_report, cache_root, ica_cache_dir)) for d, s in pairs]
        for fut in as_completed(futs):
            res = fut.result()
            for k, tup in res["scores"].items():
                acc[k].append(tup)
            done += 1
            if done % 10 == 0 or done == len(pairs):
                print(json.dumps({"stage": "matched_bg_progress", "pairs_done": done, "total": len(pairs), "utc": _now()}), flush=True)

    # Reduce across the 50 mismatched pairs by median per (patient, stem, method)
    consensus: dict[tuple[str, str, str], np.ndarray] = {
        k: np.median(np.asarray(v, dtype=np.float64), axis=0) for k, v in acc.items()
    }
    # Index layout: 0=base, 1=resp, 2=b+0.25, 3=b+1.0, 4=b+4.0, 5=r+0.25, 6=r+1.0, 7=r+4.0
    arms = [
        ("cross_class", 0.25, 2, 1, True),
        ("cross_class", 1.0, 3, 1, True),
        ("cross_class", 4.0, 4, 1, True),
        ("matched_baseline", 0.25, 2, 0, False),
        ("matched_baseline", 1.0, 3, 0, False),
        ("matched_baseline", 4.0, 4, 0, False),
        ("matched_stimulation", 0.25, 5, 1, False),
        ("matched_stimulation", 1.0, 6, 1, False),
        ("matched_stimulation", 4.0, 7, 1, False),
    ]
    subsets = [
        ("all_323", None),
        ("gr_gr_extra_mesial_112", extra_mesial_gr_gr),
    ]

    summary_rows: list[dict[str, object]] = []
    for subset_name, allowed in subsets:
        for arm_name, mult, pos_idx, neg_idx, subtract_base in arms:
            for m in METHODS:
                by_pat: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for (pat, stem, meth), vec in consensus.items():
                    if meth != m:
                        continue
                    if allowed is not None and stem not in allowed:
                        continue
                    if subtract_base:
                        pos_s = float(vec[pos_idx] - vec[0])
                        neg_s = float(vec[neg_idx] - vec[0])
                    else:
                        pos_s = float(vec[pos_idx])
                        neg_s = float(vec[neg_idx])
                    by_pat[pat].append((pos_s, neg_s))

                pat_aucs = []
                for pat in sorted(by_pat):
                    pos_arr = np.asarray([x[0] for x in by_pat[pat]], dtype=np.float64)
                    neg_arr = np.asarray([x[1] for x in by_pat[pat]], dtype=np.float64)
                    y = np.concatenate((np.ones(len(pos_arr), dtype=np.int64), np.zeros(len(neg_arr), dtype=np.int64)))
                    s = np.concatenate((pos_arr, neg_arr))
                    pat_aucs.append(float(roc_auc(y, s)))
                arr = np.asarray(pat_aucs, dtype=np.float64)
                lo, hi = _bootstrap_mean_ci(arr, 10000, 20261290)
                summary_rows.append({
                    "subset": subset_name,
                    "arm": arm_name,
                    "energy_multiplier": mult,
                    "method": m,
                    "n_patients": len(pat_aucs),
                    "mean_auc": float(np.mean(arr)),
                    "auc_ci95_low": lo,
                    "auc_ci95_high": hi,
                })

    _write_csv(args.out_dir / "matched_bg_energy_summary.csv", summary_rows)
    (args.out_dir / "matched_bg_energy_report.json").write_text(
        json.dumps({"completed_utc": _now(), "pairs": len(pairs), "rows": len(summary_rows)}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"stage": "matched_bg_complete", "rows": len(summary_rows), "utc": _now()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
