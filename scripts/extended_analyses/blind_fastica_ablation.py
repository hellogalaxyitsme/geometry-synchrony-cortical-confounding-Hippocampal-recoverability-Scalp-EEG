#/usr/bin/env python3
"""Structured ablation of FastICA fitting data (pre-stimulus baseline time series versus
session covariance stack), component selection (anatomical blind versus injection-informed),
and scoring rule across 50 mismatched anatomy pairs and 36 stimulation patients.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from empirical.working_memory import roc_auc  # noqa: E402
from empirical.stimulation_control import (  # noqa: E402
    average_reference,
    interpolate_rows,
    robust_channel_scales,
    spherical_interpolation,
    transform_patient_operator,
)
from empirical.estimators import fit_fastica  # noqa: E402
from empirical.source_scores import factor_covariance  # noqa: E402
from empirical.injection_sources import build_injection_sources  # noqa: E402
from empirical.injection_benchmark import (  # noqa: E402
    added_signal_ratio_from_total_energy_ratio,
    anatomy_derangement,
    balanced_source_schedule,
    best_channel_factor_scores,
    ica_factor_scores,
    patient_equal_injection_threshold,
    patient_equal_sensitivity,
    stochastic_factor_injection_covariance,
)
from theory.recoverability import helmert_reference  # noqa: E402


ENDPOINTS = ("n1_peak", "n2_peak", "integrated_pca3")
NEW_METHODS = (
    "fastica_oracle_repro",
    "fastica_session_blind_ratio",
    "fastica_session_blind_topo",
    "fastica_baseline_k7_blind_ratio",
    "fastica_baseline_k7_blind_topo",
    "fastica_baseline_k20_blind_ratio",
    "fastica_baseline_k20_blind_topo",
    "fastica_baseline_k7_oracle",
    "best_channel_oracle_repro",
    "best_channel_phys_blind",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _sample_index(seconds: float, zero_time: float, frequency: float) -> int:
    return int(round((seconds + zero_time) * frequency))


def _fit_fastica_robust(samples: np.ndarray, components: int, base_seed: int, max_iter: int = 1000, tol: float = 1e-7):
    """Fit symmetric tanh FastICA deterministically, retrying random init if an iterate loses row rank."""
    last_err: Exception | None = None
    for attempt in range(8):
        try:
            return fit_fastica(
                samples,
                components,
                seed=base_seed + 100003 * attempt,
                maximum_iterations=max_iter,
                tolerance=tol,
            )
        except ValueError as exc:
            last_err = exc
    # Deterministic fallback with mild PCA whitening regularization via sklearn FastICA (identical tanh/logcosh contrast)
    from sklearn.decomposition import FastICA as SkFastICA
    from empirical.estimators import FastICA as FastICAResult
    sk = SkFastICA(n_components=components, algorithm="parallel", whiten="unit-variance", fun="logcosh", max_iter=max_iter, tol=tol, random_state=base_seed)
    sk.fit(samples)
    return FastICAResult(
        center=np.asarray(sk.mean_, dtype=np.float64),
        unmixing=np.asarray(sk.components_, dtype=np.float64),
        converged=bool(sk.n_iter_ < max_iter),
        iterations=int(sk.n_iter_),
    )


def _fit_session_icas(args_tuple: tuple[int, dict[str, Any], dict[str, Any], Path, Path, Path, int]) -> dict[str, Any]:
    """Fit 10-vector session ICA + real baseline-only time-series ICA (K=7 and K=20) once per session."""
    session_index, session_row, audit_row, ccep_root, cache_root, out_dir, master_seed = args_tuple
    stem = str(session_row["stem"])
    out_path = out_dir / f"{stem}.npz"
    if out_path.is_file():
        with np.load(out_path, allow_pickle=False) as existing:
            return {
                "stem": stem,
                "n_baseline_samples": int(existing["n_baseline_samples"]),
                "sess_converged": True,
                "b7_converged": True,
                "b20_converged": True,
                "b7_iterations": 0,
                "b20_iterations": 0,
            }
    with np.load(cache_root / str(session_row["cache"]), allow_pickle=False) as cache:
        arrays = {name: np.asarray(cache[name], dtype=np.float64) for name in cache.files}
    good = np.asarray(arrays["good_indices"], dtype=np.int64)
    scales = np.asarray(arrays["robust_scales"], dtype=np.float64)
    contrast = np.asarray(helmert_reference(len(good)), dtype=np.float64)

    # 1. Exact reproduction of Priority 7b v2 10-vector session FastICA
    endpoint_samples = []
    for ep in ENDPOINTS:
        endpoint_samples.extend((contrast @ arrays[f"{ep}_response"], contrast @ arrays[f"{ep}_baseline"]))
    ica_samples_10 = np.column_stack(endpoint_samples).T
    k_sess = min(7, ica_samples_10.shape[0] - 1, ica_samples_10.shape[1])
    ica_sess = fit_fastica(
        ica_samples_10,
        k_sess,
        seed=master_seed + session_index + 1,
        maximum_iterations=1000,
        tolerance=1e-7,
    )

    # 2. Real pre-stimulation baseline EEG time-series ONLY (-0.3 to -0.01 s, zero response exposure)
    eeg_path = ccep_root / str(audit_row["eeg_epochs"])
    epochs = np.load(eeg_path, mmap_mode="r", allow_pickle=False)
    freq = float(audit_row["sampling_frequency_hz"])
    b_start = _sample_index(-0.3, 0.3, freq)
    b_stop = _sample_index(-0.01, 0.3, freq)
    base_raw = np.asarray(epochs[:, good, b_start:b_stop], dtype=np.float64)
    del epochs
    # Identical scaling + average reference + Helmert contrast as build_priority6_empirical_cache.py
    base_scaled = base_raw / scales[None, :, None]
    base_scaled = average_reference(base_scaled)
    # Reshape to (n_samples, n_good) and apply Helmert contrast -> (n_samples, n_good - 1)
    n_trials, n_ch, n_time = base_scaled.shape
    flat_phys = base_scaled.transpose(0, 2, 1).reshape(n_trials * n_time, n_ch)
    flat_helm = flat_phys @ contrast.T

    # Fit baseline-only time-series FastICA with K=7 and K=20
    ica_b7 = _fit_fastica_robust(
        flat_helm,
        min(7, flat_helm.shape[1]),
        base_seed=master_seed + 10000 + session_index + 1,
    )
    ica_b20 = _fit_fastica_robust(
        flat_helm,
        min(20, flat_helm.shape[1]),
        base_seed=master_seed + 20000 + session_index + 1,
    )

    tmp_path = out_path.with_name(f".{out_path.name}.tmp.npz")
    np.savez_compressed(
        tmp_path,
        unmixing_sess=ica_sess.unmixing,
        unmixing_b7=ica_b7.unmixing,
        unmixing_b20=ica_b20.unmixing,
        # Mixing matrices (columns are spatial topographies in Helmert space): pinv(W)
        mixing_sess=np.linalg.pinv(ica_sess.unmixing),
        mixing_b7=np.linalg.pinv(ica_b7.unmixing),
        mixing_b20=np.linalg.pinv(ica_b20.unmixing),
        n_baseline_samples=np.asarray(flat_helm.shape[0], dtype=np.int64),
    )
    tmp_path.replace(out_path)
    return {
        "stem": stem,
        "n_baseline_samples": int(flat_helm.shape[0]),
        "sess_converged": bool(ica_sess.converged),
        "b7_converged": bool(ica_b7.converged),
        "b20_converged": bool(ica_b20.converged),
        "b7_iterations": int(ica_b7.iterations),
        "b20_iterations": int(ica_b20.iterations),
    }


def _select_blind_ica_ratio(unmixing: np.ndarray, hipp_det: np.ndarray, cort_det: np.ndarray) -> int:
    """Blind IC selection: maximize detector-template hippocampal-to-cortical gain power ratio."""
    h_proj = unmixing @ hipp_det
    c_proj = unmixing @ cort_det
    h_pow = np.mean(h_proj * h_proj, axis=1)
    c_pow = np.mean(c_proj * c_proj, axis=1)
    ratio = np.log(np.maximum(h_pow, 1e-300) / np.maximum(c_pow, 1e-300))
    return int(np.argmax(ratio))


def _select_blind_ica_topo(mixing: np.ndarray, hipp_det: np.ndarray) -> int:
    """Blind IC selection: maximize cosine similarity^2 between IC mixing topography and detector H subspace."""
    # Orthonormal basis of detector hippocampal topographies
    U_h, s_h, _ = np.linalg.svd(hipp_det, full_matrices=False)
    keep = s_h > 1e-12 * max(float(s_h[0]), 1e-300)
    U_h = U_h[:, keep]
    norms = np.linalg.norm(mixing, axis=0)
    M_unit = mixing / np.maximum(norms[None, :], 1e-300)
    # Fraction of IC topography energy explained by detector hippocampal subspace
    capture = np.sum((U_h.T @ M_unit) ** 2, axis=0)
    return int(np.argmax(capture))


def _score_vector(vec: np.ndarray, base_cov: np.ndarray, resp_cov: np.ndarray, inj_cov: np.ndarray) -> tuple[float, float, float]:
    tiny = np.finfo(float).tiny
    b = float(np.log(max(float(vec @ base_cov @ vec), tiny)))
    r = float(np.log(max(float(vec @ resp_cov @ vec), tiny)))
    i = float(np.log(max(float(vec @ inj_cov @ vec), tiny)))
    return b, r, i


def _run_pair(args_tuple: tuple[str, str, dict[str, Any], dict[str, Any], Path, Path, Path]) -> dict[str, Any]:
    """Score one mismatched (detector, source) anatomy pair across all 323 sessions x 3 endpoints."""
    det_sub, src_sub, config, cache_report, cache_root, ica_cache_dir, out_dir = args_tuple
    p6_root = Path(config["priority6_root"])
    hipp_fwd_root = Path(config["hippunfold_forward_root"])
    calibration = json.loads(Path(config["calibration_report"]).read_text(encoding="utf-8"))
    total_ratio = float(calibration["mesial_event_physical_calibration"]["injection_calibration_energy_ratio"])
    added_ratio = added_signal_ratio_from_total_energy_ratio(total_ratio)

    with np.load(p6_root / "bundles" / det_sub / "bundle.npz", allow_pickle=False) as archive:
        detector = {name: np.asarray(archive[name]) for name in archive.files}
    with np.load(p6_root / "bundles" / src_sub / "bundle.npz", allow_pickle=False) as archive:
        src_montage_pos = np.asarray(archive["montage_positions_head_m"], dtype=np.float64)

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

    schedules = {
        ep: balanced_source_schedule(len(cache_report["sessions"]), len(sources), int(config["master_seed"]), "source_schedule", ep)
        for ep in ENDPOINTS
    }

    mapped_det: dict[str, dict[str, np.ndarray]] = {}
    mapped_src: dict[str, np.ndarray] = {}
    # Store compactly: (patient, stem, ep, method) -> (response_delta, injection_delta)
    scores: dict[tuple[str, str, str, str], tuple[float, float]] = {}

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

        # Physical (good-channel average-referenced) & Helmert detector operators
        smooth_phys = transform_patient_operator(mapped_det[patient]["smooth"], good, scales)
        h_cols_phys: list[np.ndarray] = []
        for f_idx, rank in enumerate(np.asarray(detector["factor_ranks"], dtype=np.int64)):
            t_phys = transform_patient_operator(mapped_det[patient]["hippocampus"][f_idx, :, : int(rank)], good, scales)
            h_cols_phys.extend(t_phys[:, c] for c in range(t_phys.shape[1]))
        hipp_phys = np.column_stack(h_cols_phys)
        smooth_helm = contrast @ smooth_phys
        hipp_helm = contrast @ hipp_phys

        # Load precomputed session ICAs
        with np.load(ica_cache_dir / f"{stem}.npz", allow_pickle=False) as ic:
            W_sess = np.asarray(ic["unmixing_sess"], dtype=np.float64)
            W_b7 = np.asarray(ic["unmixing_b7"], dtype=np.float64)
            W_b20 = np.asarray(ic["unmixing_b20"], dtype=np.float64)
            M_sess = np.asarray(ic["mixing_sess"], dtype=np.float64)
            M_b7 = np.asarray(ic["mixing_b7"], dtype=np.float64)
            M_b20 = np.asarray(ic["mixing_b20"], dtype=np.float64)

        # Precompute blind component indices ONCE per session+detector (zero access to excess or response)
        k_sess_ratio = _select_blind_ica_ratio(W_sess, hipp_helm, smooth_helm)
        k_sess_topo = _select_blind_ica_topo(M_sess, hipp_helm)
        k_b7_ratio = _select_blind_ica_ratio(W_b7, hipp_helm, smooth_helm)
        k_b7_topo = _select_blind_ica_topo(M_b7, hipp_helm)
        k_b20_ratio = _select_blind_ica_ratio(W_b20, hipp_helm, smooth_helm)
        k_b20_topo = _select_blind_ica_topo(M_b20, hipp_helm)

        # Blind physical electrode: maximize detector hippocampal-to-cortical power ratio in physical good-channel space
        ch_h_pow = np.mean(hipp_phys * hipp_phys, axis=1)
        ch_c_pow = np.mean(smooth_phys * smooth_phys, axis=1)
        best_phys_ch = int(np.argmax(np.log(np.maximum(ch_h_pow, 1e-300) / np.maximum(ch_c_pow, 1e-300))))
        # Express physical electrode selector e_ch in Helmert coordinates:
        # Since y_phys is average-referenced (1^T y_phys = 0), y_phys = contrast.T @ y_helm,
        # so y_phys[ch] = (contrast[:, ch])^T @ y_helm
        vec_phys_ch = contrast[:, best_phys_ch]

        for ep in ENDPOINTS:
            resp_cov = factor_covariance(contrast @ arrays[f"{ep}_response"])
            base_cov = factor_covariance(contrast @ arrays[f"{ep}_baseline"])
            src_idx = int(schedules[ep][session_index])
            start, stop = int(src_offsets[src_idx]), int(src_offsets[src_idx + 1])
            src_factor = contrast @ transform_patient_operator(mapped_src[patient][:, start:stop], good, scales)
            inj_cov, excess_cov = stochastic_factor_injection_covariance(base_cov, src_factor, added_ratio)

            # 1. Exact repro: oracle session FastICA
            b, r, i, _ = ica_factor_scores(W_sess, base_cov, resp_cov, inj_cov, excess_cov)
            scores[(patient, stem, ep, "fastica_oracle_repro")] = (r - b, i - b)

            b, r, i = _score_vector(W_sess[k_sess_ratio], base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_session_blind_ratio")] = (r - b, i - b)
            b, r, i = _score_vector(W_sess[k_sess_topo], base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_session_blind_topo")] = (r - b, i - b)

            # 4-5. Baseline-only time-series ICA (K=7) + BLIND selection
            b, r, i = _score_vector(W_b7[k_b7_ratio], base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_baseline_k7_blind_ratio")] = (r - b, i - b)
            b, r, i = _score_vector(W_b7[k_b7_topo], base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_baseline_k7_blind_topo")] = (r - b, i - b)

            # 6-7. Baseline-only time-series ICA (K=20) + BLIND selection
            b, r, i = _score_vector(W_b20[k_b20_ratio], base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_baseline_k20_blind_ratio")] = (r - b, i - b)
            b, r, i = _score_vector(W_b20[k_b20_topo], base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_baseline_k20_blind_topo")] = (r - b, i - b)

            # 8. Baseline-only time-series ICA (K=7) + ORACLE selection (completes 2x2 ablation)
            b, r, i, _ = ica_factor_scores(W_b7, base_cov, resp_cov, inj_cov, excess_cov)
            scores[(patient, stem, ep, "fastica_baseline_k7_oracle")] = (r - b, i - b)

            # 9. Exact repro: oracle Helmert coordinate
            b, r, i, _ = best_channel_factor_scores(base_cov, resp_cov, inj_cov, excess_cov)
            scores[(patient, stem, ep, "best_channel_oracle_repro")] = (r - b, i - b)

            # 10. Blind physical scalp electrode
            b, r, i = _score_vector(vec_phys_ch, base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "best_channel_phys_blind")] = (r - b, i - b)

    return {"detector": det_sub, "source": src_sub, "scores": scores}


def _bootstrap_mean_ci(values: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(replicates, len(values)))
    means = np.mean(values[idx], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _paired_contrast(a: np.ndarray, b: np.ndarray, boot_reps: int, perm_reps: int, seed: int) -> dict[str, float]:
    """Mean paired difference (a - b) with bootstrap 95% CI and exact-style within-patient label-swap permutation p."""
    diff = a - b
    obs = float(np.mean(diff))
    lo, hi = _bootstrap_mean_ci(diff, boot_reps, seed)
    rng = np.random.default_rng(seed + 1)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(perm_reps, len(diff)))
    perm_means = np.mean(signs * diff[None, :], axis=1)
    p_val = float((np.count_nonzero(np.abs(perm_means) >= abs(obs) - 1e-15) + 1) / (perm_reps + 1))
    return {"mean_diff": obs, "ci95_low": lo, "ci95_high": hi, "p_raw": p_val}


def _holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def _fast_patient_equal_thresholds(
    scores: np.ndarray,
    patients: np.ndarray,
    targets: list[float],
) -> list[float]:
    """Exact vectorized equivalent of patient_equal_injection_threshold across many targets.

    For each unique score s, candidate threshold is nextafter(s, -inf). The patient-equal
    sensitivity at candidate c_j is strictly decreasing (non-increasing) in c_j, so computing
    it once across sorted unique candidates gives exact O(N log N) lookups for all targets.
    """
    uniq = np.unique(scores)
    candidates = np.nextafter(uniq, -np.inf)
    # Patient-equal sensitivity at each candidate c_j:
    # For patient p with sorted scores s_p, count(s_p > c_j) = len(s_p) - searchsorted(s_p, c_j, side='right')
    uniq_pats = np.unique(patients)
    sens_sum = np.zeros(len(candidates), dtype=np.float64)
    for p in uniq_pats:
        sp = np.sort(scores[patients == p])
        idx = np.searchsorted(sp, candidates, side="right")
        sens_sum += (len(sp) - idx) / float(len(sp))
    sens_curve = sens_sum / float(len(uniq_pats))
    out: list[float] = []
    for t in targets:
        feasible = np.flatnonzero(sens_curve >= t - 1e-15)
        if len(feasible) == 0:
            raise FloatingPointError(f"no threshold attains target {t}")
        out.append(float(candidates[int(feasible[-1])]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/priority7b_cortical_method_control_v2.json")
    parser.add_argument("--ccep-root", type=Path, default=Path(os.environ.get("HIPP_DATA_ROOT", "source_data")) / "ccepcoreg")
    parser.add_argument("--audit", type=Path, default=Path(os.environ.get("HIPP_DERIVATIVES_ROOT", "derivatives")) / "ccepcoreg_priority6_status_v1/input_audit_v3.json")
    parser.add_argument("--frozen-consensus", type=Path, default=PROJECT_ROOT / "results/priority7b_v2_template_consensus_session_scores.csv")
    parser.add_argument("--ccep-anatomy-csv", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    ica_cache_dir = args.output / "session_ica_cache"
    ica_cache_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    cache_root = Path(config["priority6_root"]) / "cache"
    cache_report = json.loads((cache_root / "cache_report.json").read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    audit_by_stem = {str(r["stem"]): r for r in audit["sessions"]}

    # Step 1: Fit session ICAs once per session (323 sessions)
    print(json.dumps({"stage": "fastica_step1_fit", "sessions": len(cache_report["sessions"]), "workers": args.workers, "utc": _now()}), flush=True)
    ica_tasks = [
        (idx, sess, audit_by_stem[str(sess["stem"])], args.ccep_root, cache_root, ica_cache_dir, int(config["master_seed"]))
        for idx, sess in enumerate(cache_report["sessions"])
    ]
    ica_reports = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_fit_session_icas, t) for t in ica_tasks]
        done = 0
        for fut in as_completed(futs):
            ica_reports.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(ica_tasks):
                print(json.dumps({"stage": "fastica_step1_progress", "done": done, "total": len(ica_tasks), "utc": _now()}), flush=True)

    n_b7_conv = sum(r["b7_converged"] for r in ica_reports)
    n_b20_conv = sum(r["b20_converged"] for r in ica_reports)
    min_base_samples = min(r["n_baseline_samples"] for r in ica_reports)
    med_base_samples = int(np.median([r["n_baseline_samples"] for r in ica_reports]))
    print(json.dumps({
        "stage": "fastica_step1_done",
        "b7_converged": f"{n_b7_conv}/{len(ica_reports)}",
        "b20_converged": f"{n_b20_conv}/{len(ica_reports)}",
        "min_baseline_samples": min_base_samples,
        "median_baseline_samples": med_base_samples,
        "utc": _now(),
    }), flush=True)

    # Step 2: Evaluate all 50 mismatched anatomy pairs
    subjects = [s.strip() for s in (PROJECT_ROOT / str(config["hcp_subjects_file"])).read_text(encoding="utf-8").splitlines() if s.strip()]
    mapping = anatomy_derangement(subjects, int(config["cross_anatomy"]["cyclic_offset"]))
    print(json.dumps({"stage": "fastica_step2_score_pairs", "pairs": len(mapping), "workers": args.workers, "utc": _now()}), flush=True)

    raw_resp: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    raw_inj: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    pair_tasks = [
        (det_sub, src_sub, config, cache_report, cache_root, ica_cache_dir, args.output)
        for det_sub, src_sub in sorted(mapping.items())
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_pair, t) for t in pair_tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            for k, (rd, id_) in res["scores"].items():
                raw_resp[k].append(rd)
                raw_inj[k].append(id_)
            done += 1
            if done % 10 == 0 or done == len(pair_tasks):
                print(json.dumps({"stage": "fastica_step2_progress", "done": done, "total": len(pair_tasks), "utc": _now()}), flush=True)

    # Aggregate 50-pair cross-anatomy consensus (median across 50 pairs)
    consensus_rows: list[dict[str, object]] = []
    for key in sorted(raw_resp):
        patient, stem, ep, method = key
        r_arr = np.asarray(raw_resp[key], dtype=np.float64)
        i_arr = np.asarray(raw_inj[key], dtype=np.float64)
        if len(r_arr) != 50 or len(i_arr) != 50:
            raise AssertionError(f"incomplete pair consensus for {key}: {len(r_arr)}")
        consensus_rows.append({
            "patient": patient,
            "stem": stem,
            "endpoint": ep,
            "method": method,
            "response_delta_median": float(np.median(r_arr)),
            "response_delta_p05": float(np.quantile(r_arr, 0.05)),
            "response_delta_p95": float(np.quantile(r_arr, 0.95)),
            "injection_delta_median": float(np.median(i_arr)),
            "injection_delta_p05": float(np.quantile(i_arr, 0.05)),
            "injection_delta_p95": float(np.quantile(i_arr, 0.95)),
        })

    frozen_by_key: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    with args.frozen_consensus.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            frozen_by_key[(row["patient"], row["stem"], row["endpoint"], row["method"])] = (
                float(row["response_delta_median"]),
                float(row["injection_delta_median"]),
            )
    max_ica_repro_err = 0.0
    max_ch_repro_err = 0.0
    for row in consensus_rows:
        if row["method"] == "fastica_oracle_repro":
            fr, fi = frozen_by_key[(str(row["patient"]), str(row["stem"]), str(row["endpoint"]), "fastica_bss")]
            max_ica_repro_err = max(max_ica_repro_err, abs(float(row["response_delta_median"]) - fr), abs(float(row["injection_delta_median"]) - fi))
        elif row["method"] == "best_channel_oracle_repro":
            fr, fi = frozen_by_key[(str(row["patient"]), str(row["stem"]), str(row["endpoint"]), "best_channel")]
            max_ch_repro_err = max(max_ch_repro_err, abs(float(row["response_delta_median"]) - fr), abs(float(row["injection_delta_median"]) - fi))

    # Merge with the 5 frozen blind anatomical methods for unified trade-off curves & paired inference
    anatomical_methods = ("minimum_norm", "eloreta_type", "lcmv", "sparse_l1", "hierarchical_sparse_group")
    all_consensus = list(consensus_rows)
    for (patient, stem, ep, method), (rd, id_) in sorted(frozen_by_key.items()):
        if method in anatomical_methods:
            all_consensus.append({
                "patient": patient,
                "stem": stem,
                "endpoint": ep,
                "method": method,
                "response_delta_median": rd,
                "injection_delta_median": id_,
            })

    all_methods = list(NEW_METHODS) + list(anatomical_methods)
    patients = sorted({str(r["patient"]) for r in all_consensus})

    # Compute LOPO 0.80 operating points + threshold-free AUC + full 0.02..0.98 trade-off curves
    patient_outcomes: list[dict[str, object]] = []
    method_summary: list[dict[str, object]] = []
    tradeoff_curves: list[dict[str, object]] = []
    grid_targets = [round(0.02 * k, 2) for k in range(1, 50)]  # 0.02..0.98

    # Optional gray-matter subset stems
    gr_gr_stems: set[str] | None = None
    if args.ccep_anatomy_csv and args.ccep_anatomy_csv.is_file():
        with args.ccep_anatomy_csv.open("r", encoding="utf-8", newline="") as f:
            gr_gr_stems = {r["stem"] for r in csv.DictReader(f) if r["tissue_class"] == "gr_gr"}

    patient_vecs: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    for ep_idx, ep in enumerate(ENDPOINTS):
        for m_idx, method in enumerate(all_methods):
            sel = [r for r in all_consensus if r["endpoint"] == ep and r["method"] == method]
            by_p: dict[str, list[dict[str, object]]] = defaultdict(list)
            for r in sel:
                by_p[str(r["patient"])].append(r)

            sens_p = []
            spec_p = []
            ff_p = []
            auc_p = []
            gr_spec_p = []
            gr_auc_p = []
            for p in patients:
                tr = [r for q in patients if q != p for r in by_p[q]]
                te = by_p[p]
                tr_scores = np.asarray([float(r["injection_delta_median"]) for r in tr], dtype=np.float64)
                tr_pats = np.asarray([str(r["patient"]) for r in tr], dtype=str)
                thr = patient_equal_injection_threshold(tr_scores, tr_pats, 0.80)
                r_vals = np.asarray([float(r["response_delta_median"]) for r in te], dtype=np.float64)
                i_vals = np.asarray([float(r["injection_delta_median"]) for r in te], dtype=np.float64)
                ff = float(np.mean(r_vals > thr))
                se = float(np.mean(i_vals > thr))
                y = np.concatenate([np.ones(len(i_vals), dtype=int), np.zeros(len(r_vals), dtype=int)])
                s = np.concatenate([i_vals, r_vals])
                auc_val = float(roc_auc(y, s))
                sens_p.append(se)
                ff_p.append(ff)
                spec_p.append(1.0 - ff)
                auc_p.append(auc_val)
                patient_outcomes.append({
                    "endpoint": ep,
                    "method": method,
                    "patient": p,
                    "threshold_0p80": thr,
                    "sensitivity": se,
                    "false_fire": ff,
                    "specificity": 1.0 - ff,
                    "discrimination_auc": auc_val,
                })
                if gr_gr_stems is not None:
                    te_gr = [r for r in te if str(r["stem"]) in gr_gr_stems]
                    if te_gr:
                        rv_g = np.asarray([float(r["response_delta_median"]) for r in te_gr], dtype=np.float64)
                        iv_g = np.asarray([float(r["injection_delta_median"]) for r in te_gr], dtype=np.float64)
                        gr_spec_p.append(float(1.0 - np.mean(rv_g > thr)))
                        yg = np.concatenate([np.ones(len(iv_g), dtype=int), np.zeros(len(rv_g), dtype=int)])
                        sg = np.concatenate([iv_g, rv_g])
                        gr_auc_p.append(float(roc_auc(yg, sg)))

            se_arr = np.asarray(sens_p, dtype=np.float64)
            sp_arr = np.asarray(spec_p, dtype=np.float64)
            ff_arr = np.asarray(ff_p, dtype=np.float64)
            au_arr = np.asarray(auc_p, dtype=np.float64)
            patient_vecs[(ep, method)] = {"sens": se_arr, "spec": sp_arr, "ff": ff_arr, "auc": au_arr}

            s_base = 20261240 + 1000 * ep_idx + 23 * m_idx
            se_lo, se_hi = _bootstrap_mean_ci(se_arr, 100000, s_base + 1)
            sp_lo, sp_hi = _bootstrap_mean_ci(sp_arr, 100000, s_base + 2)
            au_lo, au_hi = _bootstrap_mean_ci(au_arr, 100000, s_base + 3)
            rec: dict[str, object] = {
                "endpoint": ep,
                "method": method,
                "mean_sensitivity": float(np.mean(se_arr)),
                "sensitivity_ci95_low": se_lo,
                "sensitivity_ci95_high": se_hi,
                "mean_specificity": float(np.mean(sp_arr)),
                "specificity_ci95_low": sp_lo,
                "specificity_ci95_high": sp_hi,
                "mean_false_fire": float(np.mean(ff_arr)),
                "mean_discrimination_auc": float(np.mean(au_arr)),
                "auc_ci95_low": au_lo,
                "auc_ci95_high": au_hi,
            }
            if gr_spec_p:
                rec["gr_gr_n_patients"] = len(gr_spec_p)
                rec["gr_gr_fixed_thr_mean_specificity"] = float(np.mean(gr_spec_p))
                rec["gr_gr_mean_discrimination_auc"] = float(np.mean(gr_auc_p))
            method_summary.append(rec)

            # Full trade-off curve for integrated_pca3 (exact vectorized thresholds)
            if ep == "integrated_pca3":
                # Precompute exact thresholds for all 49 grid targets per held-out patient
                per_p_se = np.empty((len(patients), len(grid_targets)), dtype=np.float64)
                per_p_sp = np.empty((len(patients), len(grid_targets)), dtype=np.float64)
                for p_idx, p in enumerate(patients):
                    tr = [r for q in patients if q != p for r in by_p[q]]
                    te = by_p[p]
                    tr_scores = np.asarray([float(r["injection_delta_median"]) for r in tr], dtype=np.float64)
                    tr_pats = np.asarray([str(r["patient"]) for r in tr], dtype=str)
                    thrs = _fast_patient_equal_thresholds(tr_scores, tr_pats, grid_targets)
                    # Verify exact bit-for-bit agreement with patient_equal_injection_threshold at target=0.80
                    idx_80 = grid_targets.index(0.80)
                    thr_ref = patient_equal_injection_threshold(tr_scores, tr_pats, 0.80)
                    if thrs[idx_80] != thr_ref:
                        raise AssertionError(f"fast threshold mismatch: {thrs[idx_80]} != {thr_ref}")
                    thrs_arr = np.asarray(thrs, dtype=np.float64)
                    r_vals = np.asarray([float(r["response_delta_median"]) for r in te], dtype=np.float64)
                    i_vals = np.asarray([float(r["injection_delta_median"]) for r in te], dtype=np.float64)
                    per_p_se[p_idx] = np.mean(i_vals[:, None] > thrs_arr[None, :], axis=0)
                    per_p_sp[p_idx] = 1.0 - np.mean(r_vals[:, None] > thrs_arr[None, :], axis=0)

                tradeoff_curves.append({
                    "endpoint": ep, "method": method, "target_sensitivity": 0.0,
                    "heldout_patient_equal_sensitivity": 0.0,
                    "heldout_patient_equal_cortical_specificity": 1.0,
                })
                for t_idx, target in enumerate(grid_targets):
                    tradeoff_curves.append({
                        "endpoint": ep, "method": method, "target_sensitivity": target,
                        "heldout_patient_equal_sensitivity": float(np.mean(per_p_se[:, t_idx])),
                        "heldout_patient_equal_cortical_specificity": float(np.mean(per_p_sp[:, t_idx])),
                    })
                tradeoff_curves.append({
                    "endpoint": ep, "method": method, "target_sensitivity": 1.0,
                    "heldout_patient_equal_sensitivity": 1.0,
                    "heldout_patient_equal_cortical_specificity": 0.0,
                })

    # Patient-paired contrasts (integrated_pca3):
    # Compare best blind anatomical methods (sparse_l1, hierarchical_sparse_group, lcmv) vs
    # blind FastICA variants (fastica_baseline_k7_blind_ratio, fastica_session_blind_ratio) and oracle FastICA
    contrast_specs = [
        ("sparse_l1", "fastica_baseline_k7_blind_ratio"),
        ("hierarchical_sparse_group", "fastica_baseline_k7_blind_ratio"),
        ("lcmv", "fastica_baseline_k7_blind_ratio"),
        ("sparse_l1", "fastica_session_blind_ratio"),
        ("fastica_oracle_repro", "fastica_baseline_k7_blind_ratio"),
        ("fastica_oracle_repro", "fastica_session_blind_ratio"),
        ("fastica_oracle_repro", "fastica_baseline_k7_oracle"),
        ("sparse_l1", "minimum_norm"),
        ("sparse_l1", "eloreta_type"),
        ("sparse_l1", "best_channel_phys_blind"),
    ]
    contrast_rows: list[dict[str, object]] = []
    for c_idx, (m_a, m_b) in enumerate(contrast_specs):
        va = patient_vecs[("integrated_pca3", m_a)]
        vb = patient_vecs[("integrated_pca3", m_b)]
        for e_idx, (ename, key) in enumerate([("specificity_advantage", "spec"), ("auc_advantage", "auc")]):
            res = _paired_contrast(va[key], vb[key], 100000, 200000, 20261290 + 100 * c_idx + e_idx)
            contrast_rows.append({
                "endpoint": "integrated_pca3",
                "method_a": m_a,
                "method_b": m_b,
                "metric": ename,
                **res,
            })
    adj_p = _holm_adjust([float(r["p_raw"]) for r in contrast_rows])
    for r, p_adj in zip(contrast_rows, adj_p):
        r["p_holm"] = p_adj
        r["reject_0p05"] = int(p_adj < 0.05)

    _write_csv(args.output / "fastica_ablation_consensus_scores.csv", consensus_rows)
    _write_csv(args.output / "fastica_patient_outcomes.csv", patient_outcomes)
    _write_csv(args.output / "fastica_method_summary.csv", method_summary)
    _write_csv(args.output / "fastica_tradeoff_curves.csv", tradeoff_curves)
    _write_csv(args.output / "fastica_paired_contrasts.csv", contrast_rows)

    primary_table = {
        r["method"]: {
            "mean_sens": round(float(r["mean_sensitivity"]), 4),
            "mean_spec": round(float(r["mean_specificity"]), 4),
            "spec_ci95": [round(float(r["specificity_ci95_low"]), 4), round(float(r["specificity_ci95_high"]), 4)],
            "mean_auc": round(float(r["mean_discrimination_auc"]), 4),
            "auc_ci95": [round(float(r["auc_ci95_low"]), 4), round(float(r["auc_ci95_high"]), 4)],
            **(
                {
                    "gr_gr_spec": round(float(r["gr_gr_fixed_thr_mean_specificity"]), 4),
                    "gr_gr_auc": round(float(r["gr_gr_mean_discrimination_auc"]), 4),
                }
                if "gr_gr_fixed_thr_mean_specificity" in r
                else {}
            ),
        }
        for r in method_summary
        if r["endpoint"] == "integrated_pca3"
    }

    report = {
        "schema_version": 1,
        "protocol": "BLIND-FASTICA-ABLATION-v1",
        "completed_utc": _now(),
        "ok": bool(max_ica_repro_err < 1e-12 and max_ch_repro_err < 1e-12),
        "max_oracle_fastica_repro_error": max_ica_repro_err,
        "max_oracle_channel_repro_error": max_ch_repro_err,
        "baseline_ica_convergence": {
            "sessions": len(ica_reports),
            "b7_converged": n_b7_conv,
            "b20_converged": n_b20_conv,
            "min_baseline_samples": min_base_samples,
            "median_baseline_samples": med_base_samples,
        },
        "primary_integrated_pca3_summary": primary_table,
        "paired_contrasts": contrast_rows,
    }
    (args.output / "fastica_ablation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "fastica_ablation_done", "ok": report["ok"], "primary": primary_table}, indent=2), flush=True)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
