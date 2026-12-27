#!/usr/bin/env python3
"""Rank- and energy-matched cortical injection control, common-scoring matched-background
comparison, injection-pattern overlap stratification, and tissue-restriction specificity
contrasts across all 50 mismatched HCP anatomy pairs and 36 patients (323 sessions).

Evaluates all seven injection-blind estimators (Sparse L1, depth-balanced IAS, LCMV,
Hierarchical sparse-group, FastICA baseline K=7 contrast, eLORETA-type, MNE) under a
single unified scoring rule (per-pair baseline subtraction followed by 50-pair median)
across:
  1. Cross-class:                (Baseline + H) vs. Stimulation
  2. Matched baseline:           (Baseline + H) vs. Baseline
  3. Matched stimulation:        (Stimulation + H) vs. Stimulation
  4. Rank/energy-matched cortex: (Baseline + H) vs. (Baseline + C) and
                                 (Stimulation + H) vs. (Stimulation + C)
     where C is a held-out focal cortical source from the mismatched source anatomy
     matched in exact rank and added sensor-space energy to H.
  5. Injection-pattern overlap:  7 in-dictionary vs. 16 out-of-dictionary patterns.
  6. Tissue-restriction paired contrasts: all 323 vs. gray-gray (115), extra-mesial
     gray-gray (112, cortical parcel + hippocampus exclusion), and extra-mesial
     gray-gray (111, additionally excluding amygdala voxel code 54).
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
    _fast_patient_equal_thresholds,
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

# Exact 7 patterns whose (hemisphere, location, extent, wave_cycles) coincide with the
# 18-column detector hippocampal dictionary defined in priority6_ccepcoreg_v1_1.json.
IN_DICTIONARY_SOURCE_IDS = frozenset(
    {
        "left_whole_zero",
        "right_whole_zero",
        "bilateral_whole_zero",
        "bilateral_anterior_p025_zero",
        "bilateral_middle_p025_zero",
        "bilateral_posterior_p025_zero",
        "bilateral_whole_wave_1",
    }
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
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


def _build_heldout_cortical_factors(
    cort_lf: np.ndarray,
    cort_pos_m: np.ndarray,
    cort_area_m2: np.ndarray,
    target_ranks: np.ndarray,
    src_subject: str,
    master_seed: int,
    patch_sigma_m: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct held-out focal cortical factors on the mismatched source anatomy.

    For each of the 23 scheduled source slots, builds a rank-matched (1 or 2 columns)
    focal cortical Gaussian patch factor centered at a deterministic source-anatomy
    cortical vertex (distinct from the detector's 64-anchor smooth basis).
    """
    n_slots = len(target_ranks)
    n_verts = cort_pos_m.shape[0]
    seed = (master_seed * 1315423911 + int(src_subject)) % (2**32 - 1)
    rng = np.random.default_rng(seed)

    # Deterministic well-spread cortical anchors on the source anatomy
    anchors = rng.choice(n_verts, size=n_slots, replace=False)
    factors: list[np.ndarray] = []
    ranks: list[int] = []

    for idx in range(n_slots):
        rank = int(target_ranks[idx])
        center = cort_pos_m[anchors[idx]]
        d2 = np.sum((cort_pos_m - center[None, :]) ** 2, axis=1)
        w = cort_area_m2 * np.exp(-0.5 * d2 / (patch_sigma_m**2))
        w = w / max(float(np.sum(w)), np.finfo(float).tiny)
        col1 = cort_lf @ w
        col1 = col1 - np.mean(col1)
        if rank == 1:
            fac = col1[:, None]
        else:
            # Second orthogonal gradient mode across the same focal cortical patch
            rel = cort_pos_m - center[None, :]
            # Pick local principal axis along patch
            w_sub = w > (0.05 * float(np.max(w)))
            rel_local = rel[w_sub]
            if rel_local.shape[0] >= 3:
                _, _, vh = np.linalg.svd(rel_local - rel_local.mean(axis=0, keepdims=True), full_matrices=False)
                axis = vh[0]
            else:
                axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            coord = rel @ axis
            phase = np.pi * np.tanh(coord / patch_sigma_m)
            w_cos = w * np.cos(phase)
            w_sin = w * np.sin(phase)
            c1 = cort_lf @ w_cos
            c2 = cort_lf @ w_sin
            c1 -= np.mean(c1)
            c2 -= np.mean(c2)
            fac = np.column_stack((c1, c2))
        factors.append(fac)
        ranks.append(fac.shape[1])

    offsets = np.concatenate(([0], np.cumsum(ranks)))
    return np.column_stack(factors), offsets


def _run_pair(
    args_tuple: tuple[str, str, dict[str, Any], dict[str, Any], Path, Path, Path]
) -> dict[str, Any]:
    det_sub, src_sub, config, cache_report, cache_root, ica_cache_dir, cort_fwd_root = args_tuple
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

    # Load mismatched source anatomy cortical lead field for held-out cortical injections
    src_cort_dir = cort_fwd_root / src_sub
    src_cort_lf = np.asarray(
        np.load(src_cort_dir / "cortical-fixed-leadfield.npy", mmap_mode="r", allow_pickle=False),
        dtype=np.float64,
    )
    with np.load(src_cort_dir / "cortical-source-metadata.npz", allow_pickle=False) as cm:
        cort_pos_m = np.asarray(cm["positions_m"], dtype=np.float64)
        cort_area_m2 = np.asarray(cm["area_weights_m2"], dtype=np.float64)
    cort_matrix, cort_offsets = _build_heldout_cortical_factors(
        src_cort_lf, cort_pos_m, cort_area_m2, src_ranks, src_sub, int(config["master_seed"])
    )

    ep = "integrated_pca3"
    schedule = balanced_source_schedule(len(cache_report["sessions"]), len(sources), int(config["master_seed"]), "source_schedule", ep)
    methods_cfg = config["methods"]

    mapped_det: dict[str, dict[str, np.ndarray]] = {}
    mapped_src_h: dict[str, np.ndarray] = {}
    mapped_src_c: dict[str, np.ndarray] = {}

    # Per-pair BASELINE-SUBTRACTED scores (unified scoring across ALL arms):
    # Layout (14 values):
    #   0: resp - base
    #   1..3:  (base + H(0.25, 1.0, 4.0)) - base
    #   4..6:  (resp + H(0.25, 1.0, 4.0)) - base
    #   7..9:  (base + C(0.25, 1.0, 4.0)) - base
    #   10..12:(resp + C(0.25, 1.0, 4.0)) - base
    #   13:    0.0 (base - base reference)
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
            mapped_src_h[patient] = interpolate_rows(src_matrix, src_interp)
            mapped_src_c[patient] = interpolate_rows(cort_matrix, src_interp)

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
        h_start, h_stop = int(src_offsets[src_idx]), int(src_offsets[src_idx + 1])
        c_start, c_stop = int(cort_offsets[src_idx]), int(cort_offsets[src_idx + 1])
        h_factor = contrast @ transform_patient_operator(mapped_src_h[patient][:, h_start:h_stop], good, scales)
        c_factor = contrast @ transform_patient_operator(mapped_src_c[patient][:, c_start:c_stop], good, scales)

        # Build the 14 covariances:
        #   0: base, 1: resp
        #   2..4:  base + H (0.25, 1.0, 4.0)
        #   5..7:  resp + H (0.25, 1.0, 4.0)
        #   8..10: base + C (0.25, 1.0, 4.0)
        #   11..13:resp + C (0.25, 1.0, 4.0)
        cov_list = [base_cov, resp_cov]
        for mult in ENERGY_MULTIPLIERS:
            cov_list.append(stochastic_factor_injection_covariance(base_cov, h_factor, base_added_ratio * mult)[0])
        for mult in ENERGY_MULTIPLIERS:
            cov_list.append(stochastic_factor_injection_covariance(resp_cov, h_factor, base_added_ratio * mult)[0])
        for mult in ENERGY_MULTIPLIERS:
            cov_list.append(stochastic_factor_injection_covariance(base_cov, c_factor, base_added_ratio * mult)[0])
        for mult in ENERGY_MULTIPLIERS:
            cov_list.append(stochastic_factor_injection_covariance(resp_cov, c_factor, base_added_ratio * mult)[0])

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

        def _delta(raw_vals: list[float]) -> tuple[float, ...]:
            b0 = raw_vals[0]
            # Store baseline-subtracted (index 0=resp-base, 1..12=cond-base, 13=0.0)
            return tuple(float(v - b0) for v in raw_vals[1:]) + (0.0,)

        out_scores[(patient, stem, "minimum_norm")] = _delta([inverse_score(op_mne, c, hipp_idx, cort_idx) for c in cov_list])
        out_scores[(patient, stem, "eloreta_type")] = _delta([inverse_score(op_elo, c, hipp_idx, cort_idx) for c in cov_list])
        out_scores[(patient, stem, "lcmv")] = _delta([inverse_score(op_lcmv, c, hipp_idx, cort_idx) for c in cov_list])
        out_scores[(patient, stem, "fastica_baseline_k7_blind_contrast")] = _delta([_ica_contrast_val(W_b7, k_b7, c) for c in cov_list])

        for smeth in ("sparse_l1", "hierarchical_sparse_group"):
            vals = [float(sparse_score(smeth, norm_gain, c, hipp_idx, cort_idx, groups, methods_cfg[smeth])[0]) for c in cov_list]
            out_scores[(patient, stem, smeth)] = _delta(vals)

        ias_vals = []
        for c in cov_list:
            X, _ = ias_gamma_depth_balanced(gain, None, c, eta=0.01, noise_reg=0.05, covariance_components=3, max_iter=250, tol=1e-4)
            ias_vals.append(float(stable_anatomical_log_power_ratio(X, hipp_idx, cort_idx)))
        out_scores[(patient, stem, "ias_depth_balanced_iso")] = _delta(ias_vals)

    return {"det": det_sub, "src": src_sub, "scores": out_scores}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rank/energy-matched cortical injection control, common-scoring matched-background, and pattern-overlap analysis."
    )
    deriv = Path(os.environ.get("HIPP_DERIVATIVES_ROOT", "derivatives"))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/priority7b_cortical_method_control_v2.json")
    parser.add_argument("--cortical-forward-root", type=Path, default=deriv / "hcp_forward_population_v3_1_r2")
    parser.add_argument("--ica-cache-dir", type=Path, default=deriv / "extended_analyses_outputs/fastica_ablation/session_ica_cache")
    parser.add_argument("--ccep-anatomy-csv", type=Path, default=deriv / "extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv")
    parser.add_argument("--p7b-consensus", type=Path, default=None, help="Optional authoritative priority7b consensus CSV for reconciled tissue specificity contrasts")
    parser.add_argument("--ias-consensus", type=Path, default=None, help="Optional authoritative IAS/FastICA consensus CSV for reconciled tissue specificity contrasts")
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

    # Schedule mapping session stem -> source ID (for in-dictionary vs out-of-dictionary stratification)
    source_ids = [str(row["id"]) for row in config["source_ensemble"]["sources"]]
    schedule = balanced_source_schedule(len(cache_report["sessions"]), len(source_ids), int(config["master_seed"]), "source_schedule", "integrated_pca3")
    stem_to_src_id = {str(sess["stem"]): source_ids[int(schedule[i])] for i, sess in enumerate(cache_report["sessions"])}
    in_dict_stems = {st for st, sid in stem_to_src_id.items() if sid in IN_DICTIONARY_SOURCE_IDS}
    out_dict_stems = {st for st, sid in stem_to_src_id.items() if sid not in IN_DICTIONARY_SOURCE_IDS}

    # Anatomical subsets (reconciled: both 4-session cortical-parcel+hippocampus and 5-session incl. amygdala)
    anat_rows = list(csv.DictReader(args.ccep_anatomy_csv.open("r", encoding="utf-8", newline="")))
    mesial_4 = {r["stem"] for r in anat_rows if r["nearest_gm_lobe"] == "Mesial temporal" or int(r["voxel_fs_code"]) in (17, 53)}
    mesial_5 = {r["stem"] for r in anat_rows if r["nearest_gm_lobe"] == "Mesial temporal" or int(r["voxel_fs_code"]) in (17, 53, 18, 54)}
    gr_gr_115 = {r["stem"] for r in anat_rows if r["tissue_class"] == "gr_gr"}
    gr_gr_112 = {r["stem"] for r in anat_rows if r["tissue_class"] == "gr_gr" and r["stem"] not in mesial_4}
    gr_gr_111 = {r["stem"] for r in anat_rows if r["tissue_class"] == "gr_gr" and r["stem"] not in mesial_5}

    print(
        json.dumps(
            {
                "stage": "cortical_injection_control_start",
                "pairs": len(pairs),
                "workers": args.workers,
                "in_dict_sessions": len(in_dict_stems),
                "out_dict_sessions": len(out_dict_stems),
                "utc": _now(),
            }
        ),
        flush=True,
    )

    acc: dict[tuple[str, str, str], list[tuple[float, ...]]] = defaultdict(list)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(_run_pair, (d, s, config, cache_report, cache_root, args.ica_cache_dir, args.cortical_forward_root))
            for d, s in pairs
        ]
        for fut in as_completed(futs):
            res = fut.result()
            for k, tup in res["scores"].items():
                acc[k].append(tup)
            done += 1
            if done % 10 == 0 or done == len(pairs):
                print(json.dumps({"stage": "progress", "pairs_done": done, "total": len(pairs), "utc": _now()}), flush=True)

    # Consensus across the 50 mismatched pairs by median of per-pair baseline-subtracted scores
    consensus: dict[tuple[str, str, str], np.ndarray] = {
        k: np.median(np.asarray(v, dtype=np.float64), axis=0) for k, v in acc.items()
    }

    # Index layout in consensus vector (all baseline-subtracted per pair before median):
    #   0: resp - base
    #   1: (base+H 0.25) - base, 2: (base+H 1.0) - base, 3: (base+H 4.0) - base
    #   4: (resp+H 0.25) - base, 5: (resp+H 1.0) - base, 6: (resp+H 4.0) - base
    #   7: (base+C 0.25) - base, 8: (base+C 1.0) - base, 9: (base+C 4.0) - base
    #   10:(resp+C 0.25) - base, 11:(resp+C 1.0) - base, 12:(resp+C 4.0) - base
    #   13: 0.0 (base - base)
    arms = [
        ("cross_class", 0.25, 1, 0),
        ("cross_class", 1.0, 2, 0),
        ("cross_class", 4.0, 3, 0),
        ("matched_baseline_vs_base", 0.25, 1, 13),
        ("matched_baseline_vs_base", 1.0, 2, 13),
        ("matched_baseline_vs_base", 4.0, 3, 13),
        ("matched_stim_vs_stim", 0.25, 4, 0),
        ("matched_stim_vs_stim", 1.0, 5, 0),
        ("matched_stim_vs_stim", 4.0, 6, 0),
        ("matched_baseline_H_vs_C", 0.25, 1, 7),
        ("matched_baseline_H_vs_C", 1.0, 2, 8),
        ("matched_baseline_H_vs_C", 4.0, 3, 9),
        ("matched_stim_H_vs_C", 0.25, 4, 10),
        ("matched_stim_H_vs_C", 1.0, 5, 11),
        ("matched_stim_H_vs_C", 4.0, 6, 12),
    ]
    subsets = [
        ("all_323", None),
        ("gr_gr_115", gr_gr_115),
        ("gr_gr_extra_mesial_112", gr_gr_112),
        ("gr_gr_extra_mesial_no_amygdala_111", gr_gr_111),
        ("in_dictionary_7_patterns", in_dict_stems),
        ("out_of_dictionary_16_patterns", out_dict_stems),
    ]

    summary_rows: list[dict[str, object]] = []
    for subset_name, allowed in subsets:
        for arm_name, mult, pos_idx, neg_idx in arms:
            # Restrict subset x arm combinations to keep CSV focused
            if subset_name in ("gr_gr_115", "gr_gr_extra_mesial_no_amygdala_111", "in_dictionary_7_patterns", "out_of_dictionary_16_patterns") and mult != 1.0:
                continue
            for m in METHODS:
                by_pat: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for (pat, stem, meth), vec in consensus.items():
                    if meth != m:
                        continue
                    if allowed is not None and stem not in allowed:
                        continue
                    by_pat[pat].append((float(vec[pos_idx]), float(vec[neg_idx])))
                pat_aucs = []
                for pat in sorted(by_pat):
                    pos_arr = np.asarray([x[0] for x in by_pat[pat]], dtype=np.float64)
                    neg_arr = np.asarray([x[1] for x in by_pat[pat]], dtype=np.float64)
                    y = np.concatenate((np.ones(len(pos_arr), dtype=np.int64), np.zeros(len(neg_arr), dtype=np.int64)))
                    s = np.concatenate((pos_arr, neg_arr))
                    pat_aucs.append(float(roc_auc(y, s)))
                arr = np.asarray(pat_aucs, dtype=np.float64)
                lo, hi = _bootstrap_mean_ci(arr, 10000, 20261295)
                summary_rows.append(
                    {
                        "subset": subset_name,
                        "arm": arm_name,
                        "energy_multiplier": mult,
                        "method": m,
                        "n_patients": len(pat_aucs),
                        "n_sessions": sum(len(v) for v in by_pat.values()),
                        "mean_auc": float(np.mean(arr)),
                        "auc_ci95_low": lo,
                        "auc_ci95_high": hi,
                    }
                )

    # Leave-one-patient-out specificity at 0.80 target on cross_class 1.0x using the same
    # patient-equal threshold calibration as Table 3 and Table S10. When authoritative consensus
    # CSVs are provided, use them directly so Tables S10 and S12 reconcile identically.
    spec_source: dict[str, dict[str, list[tuple[str, float, float]]]] = {m: defaultdict(list) for m in METHODS}
    if args.p7b_consensus is not None and args.ias_consensus is not None:
        for csv_path in (args.p7b_consensus, args.ias_consensus):
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("endpoint") != "integrated_pca3":
                        continue
                    meth = row.get("method", "")
                    if meth in spec_source:
                        spec_source[meth][str(row["patient"])].append(
                            (str(row["stem"]), float(row["injection_delta_median"]), float(row["response_delta_median"]))
                        )
    else:
        for (pat, stem, meth), vec in consensus.items():
            if meth in spec_source:
                spec_source[meth][pat].append((stem, float(vec[2]), float(vec[0])))

    tissue_spec_rows: list[dict[str, object]] = []
    for m in METHODS:
        by_pat_all = spec_source[m]
        all_pats = sorted(by_pat_all)
        pat_spec: dict[str, dict[str, float]] = {k: {} for k in ("all_323", "gr_gr_115", "gr_gr_112", "gr_gr_111")}
        pat_auc_111: dict[str, float] = {}
        for held in all_pats:
            tr_scores = np.asarray([x[1] for p in all_pats if p != held for x in by_pat_all[p]], dtype=np.float64)
            tr_pats = np.asarray([p for p in all_pats if p != held for _ in by_pat_all[p]], dtype=str)
            best_thr = float(_fast_patient_equal_thresholds(tr_scores, tr_pats, [0.80])[0])
            held_items = by_pat_all[held]
            pat_spec["all_323"][held] = float(1.0 - np.mean([x[2] > best_thr for x in held_items]))
            for sname, sset in (("gr_gr_115", gr_gr_115), ("gr_gr_112", gr_gr_112), ("gr_gr_111", gr_gr_111)):
                sub_items = [x for x in held_items if x[0] in sset]
                if sub_items:
                    pat_spec[sname][held] = float(1.0 - np.mean([x[2] > best_thr for x in sub_items]))
                    if sname == "gr_gr_111":
                        iv = np.asarray([x[1] for x in sub_items], dtype=np.float64)
                        rv = np.asarray([x[2] for x in sub_items], dtype=np.float64)
                        y = np.concatenate((np.ones(len(iv), dtype=np.int64), np.zeros(len(rv), dtype=np.int64)))
                        pat_auc_111[held] = float(roc_auc(y, np.concatenate((iv, rv))))

        for sname in ("gr_gr_115", "gr_gr_112", "gr_gr_111"):
            common_pats = sorted(pat_spec[sname])
            all_vals = np.asarray([pat_spec["all_323"][p] for p in common_pats], dtype=np.float64)
            sub_vals = np.asarray([pat_spec[sname][p] for p in common_pats], dtype=np.float64)
            diff = sub_vals - all_vals
            lo_s, hi_s = _bootstrap_mean_ci(sub_vals, 10000, 20261296)
            lo_d, hi_d = _bootstrap_mean_ci(diff, 10000, 20261297)
            auc_val = float(np.mean([pat_auc_111[p] for p in common_pats])) if sname == "gr_gr_111" else float("nan")
            lo_a, hi_a = _bootstrap_mean_ci(np.asarray([pat_auc_111[p] for p in common_pats]), 10000, 20261295) if sname == "gr_gr_111" else (float("nan"), float("nan"))
            tissue_spec_rows.append(
                {
                    "method": m,
                    "subset": sname,
                    "n_patients": len(common_pats),
                    "mean_spec_all323_common": float(np.mean(all_vals)),
                    "mean_spec_subset": float(np.mean(sub_vals)),
                    "spec_ci95_low": lo_s,
                    "spec_ci95_high": hi_s,
                    "paired_spec_diff_subset_minus_all": float(np.mean(diff)),
                    "paired_diff_ci95_low": lo_d,
                    "paired_diff_ci95_high": hi_d,
                    "cross_auc_n111": auc_val,
                    "cross_auc_n111_ci95_low": lo_a,
                    "cross_auc_n111_ci95_high": hi_a,
                }
            )

    _write_csv(args.out_dir / "cortical_injection_and_overlap_summary.csv", summary_rows)
    _write_csv(args.out_dir / "tissue_paired_specificity_contrasts.csv", tissue_spec_rows)
    (args.out_dir / "cortical_injection_control_report.json").write_text(
        json.dumps(
            {
                "completed_utc": _now(),
                "pairs": len(pairs),
                "summary_rows": len(summary_rows),
                "tissue_spec_rows": len(tissue_spec_rows),
                "in_dictionary_source_ids": sorted(IN_DICTIONARY_SOURCE_IDS),
                "in_dictionary_sessions": len(in_dict_stems),
                "out_of_dictionary_sessions": len(out_dict_stems),
                "mesial_4_excluded": sorted(mesial_4),
                "mesial_5_incl_amygdala_excluded": sorted(mesial_5),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"stage": "cortical_injection_control_complete", "rows": len(summary_rows), "utc": _now()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
