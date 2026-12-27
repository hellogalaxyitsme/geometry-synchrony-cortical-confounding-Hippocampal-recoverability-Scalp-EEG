#/usr/bin/env python3
"""Depth-balanced hierarchical Bayesian iterative alternating sequential (IAS) estimator
adapted for EEG covariances, contrast-normalized blind FastICA, and extra-mesial
subset evaluations across OpenNeuro ds004752 and the intracerebral stimulation cohort.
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
import traceback
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from empirical.working_memory import bootstrap_macro_auc, roc_auc  # noqa: E402
from empirical.stimulation_control import (  # noqa: E402
    interpolate_rows,
    spherical_interpolation,
    transform_patient_operator,
)
from empirical.estimators import (  # noqa: E402
    _inverse_sqrt,
    covariance_factors,
    event_covariances,
    patient_block_folds,
)
from empirical.source_scores import factor_covariance, stable_anatomical_log_power_ratio  # noqa: E402
from empirical.injection_sources import build_injection_sources  # noqa: E402
from empirical.injection_benchmark import (  # noqa: E402
    added_signal_ratio_from_total_energy_ratio,
    anatomy_derangement,
    balanced_source_schedule,
    patient_equal_injection_threshold,
    stochastic_factor_injection_covariance,
)
from theory.recoverability import helmert_reference  # noqa: E402

ENDPOINTS = ("n1_peak", "n2_peak", "integrated_pca3")
EXTENDED_METHODS = (
    "ias_depth_balanced_iso",
    "ias_depth_balanced_regwhite",
    "fastica_baseline_k7_blind_contrast",
    "fastica_baseline_k20_blind_contrast",
    "fastica_session_blind_contrast",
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


def ias_gamma_depth_balanced(
    leadfield: np.ndarray,
    noise_covariance: np.ndarray | None,
    target_covariance: np.ndarray,
    *,
    eta: float = 0.01,
    noise_reg: float = 0.05,
    cov_ridge_fraction: float = 0.05,
    covariance_components: int = 3,
    max_iter: int = 250,
    tol: float = 1e-4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Calvetti et al. (2019, Brain Topography 32:363-393) hierarchical Bayesian IAS
    algorithm with Gamma hyperprior and automatic sensitivity-based depth weighting.

    If noise_covariance is None, uses isotropic sensor metric (matching sparse_l1
    and hierarchical_sparse_group). If noise_covariance is provided, applies a
    ridge-regularized whitening (cov + cov_ridge_fraction * (tr/m) * I, matching
    LCMV) to avoid artificial null-space amplification on low-rank covariances.
    """
    n_sensors, n_sources = leadfield.shape
    eye_m = np.eye(n_sensors, dtype=np.float64)
    if noise_covariance is None:
        G_w = np.asarray(leadfield, dtype=np.float64)
        factors = covariance_factors(target_covariance, covariance_components)
        Y_w = factors
    else:
        cov_s = 0.5 * (noise_covariance + noise_covariance.T)
        scale = float(np.trace(cov_s) / n_sensors)
        reg_cov = cov_s + cov_ridge_fraction * max(scale, 1e-30) * eye_m
        whitening = _inverse_sqrt(reg_cov, relative_floor=1e-6)
        G_w = whitening @ leadfield
        factors = covariance_factors(target_covariance, covariance_components)
        Y_w = whitening @ factors
    y_norm = float(np.linalg.norm(Y_w, ord="fro"))
    if y_norm <= 1e-30:
        return np.zeros((n_sources, Y_w.shape[1]), dtype=np.float64), {"converged": True, "iterations": 0}
    Y_w = Y_w / y_norm

    col_norm_sq = np.sum(G_w * G_w, axis=0)
    col_norm_sq = np.maximum(col_norm_sq, 1e-18 * float(np.max(col_norm_sq)))
    # Sensitivity-balanced prior scale theta*_j = c / ||g_tilde_j||_2^2
    theta_star = 1.0 / (float(n_sources) * col_norm_sq)
    theta = theta_star.copy()

    converged = False
    rel_change = float("inf")
    iters = max_iter
    X = np.zeros((n_sources, Y_w.shape[1]), dtype=np.float64)

    for it in range(1, max_iter + 1):
        G_theta = G_w * theta[None, :]
        S = G_theta @ G_w.T
        S = 0.5 * (S + S.T) + noise_reg * eye_m
        Z = np.linalg.solve(S, Y_w)
        X = G_theta.T @ Z

        x_sq = np.sum(X * X, axis=1)
        theta_new = 0.5 * theta_star * (eta + np.sqrt(eta * eta + 2.0 * x_sq / np.maximum(theta_star, 1e-300)))
        denom = max(float(np.linalg.norm(theta)), 1e-30)
        rel_change = float(np.linalg.norm(theta_new - theta) / denom)
        theta = theta_new
        if rel_change <= tol:
            converged = True
            iters = it
            break

    return X, {"converged": converged, "iterations": iters, "rel_change": rel_change}


def _select_blind_ica_ratio(unmixing: np.ndarray, hipp_det: np.ndarray, cort_det: np.ndarray) -> int:
    h_proj = unmixing @ hipp_det
    c_proj = unmixing @ cort_det
    h_pow = np.mean(h_proj * h_proj, axis=1)
    c_pow = np.mean(c_proj * c_proj, axis=1)
    ratio = np.log(np.maximum(h_pow, 1e-300) / np.maximum(c_pow, 1e-300))
    return int(np.argmax(ratio))


def _score_ica_contrast(
    unmixing: np.ndarray,
    selected_idx: int,
    base_cov: np.ndarray,
    resp_cov: np.ndarray,
    inj_cov: np.ndarray,
) -> tuple[float, float, float]:
    """Contrast-normalized IC score: log(power of IC k*) - log(mean power of other K-1 ICs)."""
    tiny = np.finfo(float).tiny
    k_all = unmixing.shape[0]
    other = np.arange(k_all) != selected_idx

    def _s(cov: np.ndarray) -> float:
        powers = np.einsum("is,st,it->i", unmixing, cov, unmixing, optimize=True)
        p_sel = max(float(powers[selected_idx]), tiny)
        p_oth = max(float(np.mean(powers[other])), tiny)
        return float(np.log(p_sel / p_oth))

    return _s(base_cov), _s(resp_cov), _s(inj_cov)


def _fast_patient_equal_thresholds(scores: np.ndarray, patients: np.ndarray, targets: list[float]) -> list[float]:
    uniq = np.unique(scores)
    candidates = np.nextafter(uniq, -np.inf)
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


def _bootstrap_mean_ci(values: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(replicates, len(values)))
    means = np.mean(values[idx], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _paired_contrast(a: np.ndarray, b: np.ndarray, boot_reps: int, perm_reps: int, seed: int) -> dict[str, float]:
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


# ---------------------------------------------------------------------------
# Part 1A: Calvetti et al. (2019) IAS on OpenNeuro ds004752 (14 held-out patients)
# ---------------------------------------------------------------------------
def _score_ds004752_template(args_tuple: tuple[dict[str, Any], np.ndarray, np.ndarray, float]) -> tuple[np.ndarray, float]:
    template, train_cov, event_covs, eta = args_tuple
    gain = template["leadfield"]
    family = template["family"]
    hipp = np.flatnonzero(family == 1)
    cort = np.flatnonzero(family == 0)
    vals = np.empty(len(event_covs), dtype=np.float64)
    conv_count = 0
    for e_idx, cov in enumerate(event_covs):
        X, rep = ias_gamma_depth_balanced(gain, train_cov, cov, eta=eta, noise_reg=0.05, cov_ridge_fraction=0.05, covariance_components=3, max_iter=250, tol=1e-4)
        vals[e_idx] = stable_anatomical_log_power_ratio(X, hipp, cort)
        conv_count += int(rep["converged"])
    return vals, conv_count / max(len(event_covs), 1)


def run_ias_ds004752(workers: int, p7_root: Path) -> dict[str, Any]:
    print(json.dumps({"stage": "ias_ds004752_start", "utc": _now()}), flush=True)
    p7_cfg = json.loads((PROJECT_ROOT / "configs/priority7_method_benchmark_v1.json").read_text(encoding="utf-8"))
    subjects = [s.strip() for s in (PROJECT_ROOT / str(p7_cfg["hcp_subjects_file"])).read_text(encoding="utf-8").splitlines() if s.strip()]

    # Load epochs identically to scripts/run_priority7_benchmark.py
    ep_list, lab_list, pat_list, blk_list = [], [], [], []
    for path in sorted((p7_root / "epochs/sessions").glob("*.npz")):
        with np.load(path, allow_pickle=False) as arc:
            ep_list.append(np.asarray(arc["theta_epochs"], dtype=np.float64))
            lab_list.append(np.asarray(arc["labels"], dtype=np.int64))
            pat_list.append(np.repeat(str(arc["subject"].item()), len(arc["labels"])))
            blk_list.append(np.asarray(arc["block_ids"], dtype=np.int64))
    epochs = np.concatenate(ep_list, axis=0)
    labels = np.concatenate(lab_list, axis=0)
    patients = np.concatenate(pat_list, axis=0)
    blocks = np.concatenate(blk_list, axis=0)

    # Transform to 7D Helmert basis and compute per-event covariances
    templates = []
    ref_helmert = None
    for sub in subjects:
        with np.load(p7_root / "templates" / sub / "source_dictionary.npz", allow_pickle=False) as arc:
            if ref_helmert is None:
                ref_helmert = np.asarray(arc["helmert_reference"], dtype=np.float64)
            templates.append({
                "subject": sub,
                "leadfield": np.asarray(arc["leadfield"], dtype=np.float64),
                "family": np.asarray(arc["source_family"], dtype=np.int8),
            })
    assert ref_helmert is not None
    # Epochs are (E, 8, T) -> Helmert (E, 7, T)
    helm_epochs = np.einsum("rs,est->ert", ref_helmert, epochs, optimize=True)
    ev_covs = event_covariances(helm_epochs)

    # For each outer fold p, estimate label-blind theta covariance across early/middle blocks of training patients (q != p),
    # then select eta in {0.001, 0.01, 0.1} and score sign on outer training patients.
    eta_grid = [0.001, 0.01, 0.1]
    cohort = sorted(np.unique(patients).tolist())
    patient_aucs: list[dict[str, object]] = []
    conv_rates = []

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for heldout in cohort:
            train_mask = (patients != heldout) & np.isin(blocks, [0, 1])
            test_mask = (patients == heldout) & (blocks == 2)
            # Label-blind outer training theta sensor covariance
            train_cov = np.mean(ev_covs[train_mask], axis=0)
            train_cov = 0.5 * (train_cov + train_cov.T)

            # Evaluate all events needed (outer train + outer test) for each eta across 50 templates in parallel
            eval_mask = train_mask | test_mask
            eval_indices = np.flatnonzero(eval_mask)
            eval_covs = ev_covs[eval_indices]

            best_inner = (-1.0, 0.01, 1.0, None)
            for eta in eta_grid:
                futs = [pool.submit(_score_ds004752_template, (tpl, train_cov, eval_covs, eta)) for tpl in templates]
                tpl_scores = []
                for fut in futs:
                    sc, cr = fut.result()
                    tpl_scores.append(sc)
                    conv_rates.append(cr)
                med_scores = np.median(np.vstack(tpl_scores), axis=0)
                full_scores = np.full(len(labels), np.nan, dtype=np.float64)
                full_scores[eval_indices] = med_scores

                # Determine sign on outer training (pooled signed AUC) and inner LOPO score
                tr_raw = roc_auc(labels[train_mask], full_scores[train_mask])
                sign = 1.0 if tr_raw >= 0.5 else -1.0
                # Inner LOPO across training patients (train blocks 0 vs block 1 or block 0/1 pooled)
                inner_aucs = []
                for inner_p in [q for q in cohort if q != heldout]:
                    ip_mask = (patients == inner_p) & np.isin(blocks, [0, 1])
                    if len(np.unique(labels[ip_mask])) == 2:
                        inner_aucs.append(float(roc_auc(labels[ip_mask], sign * full_scores[ip_mask])))
                inner_mean = float(np.mean(inner_aucs))
                if inner_mean > best_inner[0]:
                    best_inner = (inner_mean, eta, sign, full_scores[test_mask].copy())

            _, chosen_eta, chosen_sign, test_scores = best_inner
            assert test_scores is not None
            test_auc = float(roc_auc(labels[test_mask], chosen_sign * test_scores))
            patient_aucs.append({
                "patient": heldout,
                "chosen_eta": chosen_eta,
                "chosen_sign": chosen_sign,
                "test_events": int(np.count_nonzero(test_mask)),
                "ias_depth_balanced_auc": test_auc,
            })

    auc_vals = [float(r["ias_depth_balanced_auc"]) for r in patient_aucs]
    boot = bootstrap_macro_auc(auc_vals, 10000, 20261250)
    print(json.dumps({
        "stage": "ias_ds004752_done",
        "macro_auc": boot,
        "mean_convergence": float(np.mean(conv_rates)),
        "utc": _now(),
    }), flush=True)
    return {
        "patient_rows": patient_aucs,
        "macro_auc_bootstrap": boot,
        "mean_convergence_fraction": float(np.mean(conv_rates)),
    }


# ---------------------------------------------------------------------------
# Part 1B + Part 2: IAS + Contrast-Normalized Blind FastICA on Priority 7b v2
# ---------------------------------------------------------------------------
def _run_p7b_extended_pair(args_tuple: tuple[str, str, dict[str, Any], dict[str, Any], Path, Path]) -> dict[str, Any]:
    det_sub, src_sub, config, cache_report, cache_root, ica_cache_dir = args_tuple
    p6_root = Path(config["priority6_root"])
    hipp_fwd_root = Path(config["hippunfold_forward_root"])
    calibration = json.loads(Path(config["calibration_report"]).read_text(encoding="utf-8"))
    total_ratio = float(calibration["mesial_event_physical_calibration"]["injection_calibration_energy_ratio"])
    added_ratio = added_signal_ratio_from_total_energy_ratio(total_ratio)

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

    schedules = {
        ep: balanced_source_schedule(len(cache_report["sessions"]), len(sources), int(config["master_seed"]), "source_schedule", ep)
        for ep in ENDPOINTS
    }

    mapped_det: dict[str, dict[str, np.ndarray]] = {}
    mapped_src: dict[str, np.ndarray] = {}
    scores: dict[tuple[str, str, str, str], tuple[float, float]] = {}
    ias_conv_hits = 0
    ias_total_calls = 0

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

        smooth_helm = contrast @ transform_patient_operator(mapped_det[patient]["smooth"], good, scales)
        h_cols = []
        for f_idx, rank in enumerate(np.asarray(detector["factor_ranks"], dtype=np.int64)):
            t_helm = contrast @ transform_patient_operator(mapped_det[patient]["hippocampus"][f_idx, :, : int(rank)], good, scales)
            h_cols.extend(t_helm[:, c] for c in range(t_helm.shape[1]))
        hipp_helm = np.column_stack(h_cols)
        gain = np.column_stack((smooth_helm, hipp_helm))
        cort_idx = np.arange(smooth_helm.shape[1], dtype=np.int64)
        hipp_idx = np.arange(smooth_helm.shape[1], gain.shape[1], dtype=np.int64)

        with np.load(ica_cache_dir / f"{stem}.npz", allow_pickle=False) as ic:
            W_sess = np.asarray(ic["unmixing_sess"], dtype=np.float64)
            W_b7 = np.asarray(ic["unmixing_b7"], dtype=np.float64)
            W_b20 = np.asarray(ic["unmixing_b20"], dtype=np.float64)

        k_sess = _select_blind_ica_ratio(W_sess, hipp_helm, smooth_helm)
        k_b7 = _select_blind_ica_ratio(W_b7, hipp_helm, smooth_helm)
        k_b20 = _select_blind_ica_ratio(W_b20, hipp_helm, smooth_helm)

        for ep in ENDPOINTS:
            resp_cov = factor_covariance(contrast @ arrays[f"{ep}_response"])
            base_cov = factor_covariance(contrast @ arrays[f"{ep}_baseline"])
            src_idx = int(schedules[ep][session_index])
            start, stop = int(src_offsets[src_idx]), int(src_offsets[src_idx + 1])
            src_factor = contrast @ transform_patient_operator(mapped_src[patient][:, start:stop], good, scales)
            inj_cov, _ = stochastic_factor_injection_covariance(base_cov, src_factor, added_ratio)

            # 1a. Calvetti et al. (2019) depth-balanced IAS — isotropic metric (matches sparse_l1 & hierarchical_sparse_group)
            ias_iso_vals = []
            for cov in (base_cov, resp_cov, inj_cov):
                X, rep = ias_gamma_depth_balanced(gain, None, cov, eta=0.01, noise_reg=0.05, covariance_components=3, max_iter=250, tol=1e-4)
                ias_iso_vals.append(stable_anatomical_log_power_ratio(X, hipp_idx, cort_idx))
                ias_conv_hits += int(rep["converged"])
                ias_total_calls += 1
            b_i, r_i, i_i = ias_iso_vals
            scores[(patient, stem, ep, "ias_depth_balanced_iso")] = (r_i - b_i, i_i - b_i)

            # 1b. Calvetti et al. (2019) depth-balanced IAS — ridge-regularized baseline whitening (matches LCMV ridge 0.05)
            ias_rw_vals = []
            for cov in (base_cov, resp_cov, inj_cov):
                X, rep = ias_gamma_depth_balanced(gain, base_cov, cov, eta=0.01, noise_reg=0.05, cov_ridge_fraction=0.05, covariance_components=3, max_iter=250, tol=1e-4)
                ias_rw_vals.append(stable_anatomical_log_power_ratio(X, hipp_idx, cort_idx))
                ias_conv_hits += int(rep["converged"])
                ias_total_calls += 1
            b_r, r_r, i_r = ias_rw_vals
            scores[(patient, stem, ep, "ias_depth_balanced_regwhite")] = (r_r - b_r, i_r - b_r)

            # 2. Contrast-normalized blind FastICA variants
            b, r, i = _score_ica_contrast(W_b7, k_b7, base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_baseline_k7_blind_contrast")] = (r - b, i - b)
            b, r, i = _score_ica_contrast(W_b20, k_b20, base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_baseline_k20_blind_contrast")] = (r - b, i - b)
            b, r, i = _score_ica_contrast(W_sess, k_sess, base_cov, resp_cov, inj_cov)
            scores[(patient, stem, ep, "fastica_session_blind_contrast")] = (r - b, i - b)

    return {
        "detector": det_sub,
        "source": src_sub,
        "scores": scores,
        "ias_conv_hits": ias_conv_hits,
        "ias_total_calls": ias_total_calls,
    }


def _eval_subset_all_methods(
    consensus_rows: list[dict[str, object]],
    allowed_stems: set[str],
    all_thresholds: dict[tuple[str, str, str], float],
    replicates: int,
    seed: int,
) -> list[dict[str, object]]:
    methods = sorted({str(r["method"]) for r in consensus_rows})
    endpoints = ("integrated_pca3", "n1_peak", "n2_peak")
    subset = [r for r in consensus_rows if str(r["stem"]) in allowed_stems]
    out: list[dict[str, object]] = []
    for ep_idx, ep in enumerate(endpoints):
        for m_idx, method in enumerate(methods):
            sel = [r for r in subset if str(r["endpoint"]) == ep and str(r["method"]) == method]
            by_p: dict[str, list[dict[str, object]]] = defaultdict(list)
            for r in sel:
                by_p[str(r["patient"])].append(r)
            patients = sorted(by_p)
            if len(patients) < 2:
                continue
            se_list, sp_list, auc_list = [], [], []
            for p in patients:
                te = by_p[p]
                thr = all_thresholds[(ep, method, p)]
                rv = np.asarray([float(r["response_delta_median"]) for r in te], dtype=np.float64)
                iv = np.asarray([float(r["injection_delta_median"]) for r in te], dtype=np.float64)
                se_list.append(float(np.mean(iv > thr)))
                sp_list.append(float(1.0 - np.mean(rv > thr)))
                y = np.concatenate([np.ones(len(iv), dtype=int), np.zeros(len(rv), dtype=int)])
                s = np.concatenate([iv, rv])
                auc_list.append(float(roc_auc(y, s)))
            se_arr = np.asarray(se_list, dtype=np.float64)
            sp_arr = np.asarray(sp_list, dtype=np.float64)
            au_arr = np.asarray(auc_list, dtype=np.float64)
            sb = seed + 1000 * ep_idx + 19 * m_idx
            sp_lo, sp_hi = _bootstrap_mean_ci(sp_arr, replicates, sb + 1)
            au_lo, au_hi = _bootstrap_mean_ci(au_arr, replicates, sb + 2)
            out.append({
                "endpoint": ep,
                "method": method,
                "n_patients": len(patients),
                "n_sessions": len(sel),
                "mean_sensitivity": float(np.mean(se_arr)),
                "mean_specificity": float(np.mean(sp_arr)),
                "spec_ci95_low": sp_lo,
                "spec_ci95_high": sp_hi,
                "mean_auc": float(np.mean(au_arr)),
                "auc_ci95_low": au_lo,
                "auc_ci95_high": au_hi,
            })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    deriv = Path(os.environ.get("HIPP_DERIVATIVES_ROOT", "derivatives"))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/priority7b_cortical_method_control_v2.json")
    parser.add_argument("--p7-root", type=Path, default=deriv / "priority7_method_benchmark_v1/full")
    parser.add_argument("--ica-cache-dir", type=Path, default=deriv / "extended_analyses_outputs/fastica_ablation/session_ica_cache")
    parser.add_argument("--fastica-consensus-csv", type=Path, default=deriv / "extended_analyses_outputs/fastica_ablation/fastica_ablation_consensus_scores.csv")
    parser.add_argument("--frozen-consensus", type=Path, default=deriv / "priority7b_cortical_method_control_v2/summary/template_consensus_session_scores.csv")
    parser.add_argument("--ccep-anatomy-csv", type=Path, default=deriv / "extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv")
    parser.add_argument("--p6-session-csv", type=Path, default=deriv / "priority6_ccepcoreg_v1_1/full/summary/session_consensus.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # Part 1A: IAS on ds004752
    ds_res = run_ias_ds004752(args.workers, args.p7_root)
    _write_csv(args.output / "ias_ds004752_patient_aucs.csv", ds_res["patient_rows"])

    # Part 1B + 2: IAS + contrast-normalized blind FastICA on Priority 7b v2
    config = json.loads(args.config.read_text(encoding="utf-8"))
    cache_root = Path(config["priority6_root"]) / "cache"
    cache_report = json.loads((cache_root / "cache_report.json").read_text(encoding="utf-8"))
    ica_cache_dir = args.ica_cache_dir
    subjects = [s.strip() for s in (PROJECT_ROOT / str(config["hcp_subjects_file"])).read_text(encoding="utf-8").splitlines() if s.strip()]
    mapping = anatomy_derangement(subjects, int(config["cross_anatomy"]["cyclic_offset"]))

    print(json.dumps({"stage": "ias_ccep_pairs_start", "pairs": len(mapping), "workers": args.workers, "utc": _now()}), flush=True)
    raw_resp: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    raw_inj: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    ias_conv_hits = 0
    ias_total_calls = 0
    tasks = [(d, s, config, cache_report, cache_root, ica_cache_dir) for d, s in sorted(mapping.items())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_p7b_extended_pair, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            ias_conv_hits += int(res["ias_conv_hits"])
            ias_total_calls += int(res["ias_total_calls"])
            for k, (rd, id_) in res["scores"].items():
                raw_resp[k].append(rd)
                raw_inj[k].append(id_)
            done += 1
            if done % 10 == 0 or done == len(tasks):
                print(json.dumps({"stage": "ias_ccep_pairs_progress", "done": done, "total": len(tasks), "utc": _now()}), flush=True)

    extended_consensus: list[dict[str, object]] = []
    for key in sorted(raw_resp):
        p, stem, ep, method = key
        r_arr = np.asarray(raw_resp[key], dtype=np.float64)
        i_arr = np.asarray(raw_inj[key], dtype=np.float64)
        extended_consensus.append({
            "patient": p,
            "stem": stem,
            "endpoint": ep,
            "method": method,
            "response_delta_median": float(np.median(r_arr)),
            "injection_delta_median": float(np.median(i_arr)),
        })
    _write_csv(args.output / "ias_extended_consensus_scores.csv", extended_consensus)

    combined: list[dict[str, object]] = list(extended_consensus)
    with args.frozen_consensus.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            combined.append({
                "patient": row["patient"],
                "stem": row["stem"],
                "endpoint": row["endpoint"],
                "method": row["method"],
                "response_delta_median": float(row["response_delta_median"]),
                "injection_delta_median": float(row["injection_delta_median"]),
            })
    fastica_cons = args.fastica_consensus_csv
    with fastica_cons.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] in ("fastica_baseline_k7_blind_ratio", "fastica_session_blind_ratio", "best_channel_phys_blind"):
                combined.append({
                    "patient": row["patient"],
                    "stem": row["stem"],
                    "endpoint": row["endpoint"],
                    "method": row["method"],
                    "response_delta_median": float(row["response_delta_median"]),
                    "injection_delta_median": float(row["injection_delta_median"]),
                })

    # Compute LOPO all-323 thresholds for every method x endpoint x patient
    all_methods = sorted({str(r["method"]) for r in combined})
    patients = sorted({str(r["patient"]) for r in combined})
    all_thresholds: dict[tuple[str, str, str], float] = {}
    patient_vecs: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    tradeoff_curves: list[dict[str, object]] = []
    grid_targets = [round(0.02 * k, 2) for k in range(1, 50)]

    for ep in ENDPOINTS:
        for method in all_methods:
            sel = [r for r in combined if r["endpoint"] == ep and r["method"] == method]
            by_p: dict[str, list[dict[str, object]]] = defaultdict(list)
            for r in sel:
                by_p[str(r["patient"])].append(r)
            sp_list, se_list, au_list = [], [], []
            per_p_se = np.empty((len(patients), len(grid_targets)), dtype=np.float64)
            per_p_sp = np.empty((len(patients), len(grid_targets)), dtype=np.float64)
            for p_idx, p in enumerate(patients):
                tr = [r for q in patients if q != p for r in by_p[q]]
                te = by_p[p]
                tr_scores = np.asarray([float(r["injection_delta_median"]) for r in tr], dtype=np.float64)
                tr_pats = np.asarray([str(r["patient"]) for r in tr], dtype=str)
                thrs = _fast_patient_equal_thresholds(tr_scores, tr_pats, grid_targets)
                idx_80 = grid_targets.index(0.80)
                thr_80 = thrs[idx_80]
                all_thresholds[(ep, method, p)] = thr_80
                rv = np.asarray([float(r["response_delta_median"]) for r in te], dtype=np.float64)
                iv = np.asarray([float(r["injection_delta_median"]) for r in te], dtype=np.float64)
                se_list.append(float(np.mean(iv > thr_80)))
                sp_list.append(float(1.0 - np.mean(rv > thr_80)))
                y = np.concatenate([np.ones(len(iv), dtype=int), np.zeros(len(rv), dtype=int)])
                s = np.concatenate([iv, rv])
                au_list.append(float(roc_auc(y, s)))
                if ep == "integrated_pca3" and method in EXTENDED_METHODS:
                    thrs_arr = np.asarray(thrs, dtype=np.float64)
                    per_p_se[p_idx] = np.mean(iv[:, None] > thrs_arr[None, :], axis=0)
                    per_p_sp[p_idx] = 1.0 - np.mean(rv[:, None] > thrs_arr[None, :], axis=0)
            patient_vecs[(ep, method)] = {
                "sens": np.asarray(se_list, dtype=np.float64),
                "spec": np.asarray(sp_list, dtype=np.float64),
                "auc": np.asarray(au_list, dtype=np.float64),
            }
            if ep == "integrated_pca3" and method in EXTENDED_METHODS:
                tradeoff_curves.append({"endpoint": ep, "method": method, "target_sensitivity": 0.0, "heldout_patient_equal_sensitivity": 0.0, "heldout_patient_equal_cortical_specificity": 1.0})
                for t_idx, target in enumerate(grid_targets):
                    tradeoff_curves.append({
                        "endpoint": ep, "method": method, "target_sensitivity": target,
                        "heldout_patient_equal_sensitivity": float(np.mean(per_p_se[:, t_idx])),
                        "heldout_patient_equal_cortical_specificity": float(np.mean(per_p_sp[:, t_idx])),
                    })
                tradeoff_curves.append({"endpoint": ep, "method": method, "target_sensitivity": 1.0, "heldout_patient_equal_sensitivity": 1.0, "heldout_patient_equal_cortical_specificity": 0.0})

    _write_csv(args.output / "ias_extended_tradeoff_curves.csv", tradeoff_curves)

    # Part 3: Extra-mesial-temporal subsets (cortical parcel + hippocampus exclusion, and sensitivity excluding amygdala voxels)
    anat_csv = args.ccep_anatomy_csv
    with anat_csv.open("r", encoding="utf-8", newline="") as f:
        anat_rows = list(csv.DictReader(f))
    mesial_stems = {r["stem"] for r in anat_rows if r["nearest_gm_lobe"] == "Mesial temporal" or int(r["voxel_fs_code"]) in (17, 53)}
    mesial_stems_incl_amygdala = {r["stem"] for r in anat_rows if r["nearest_gm_lobe"] == "Mesial temporal" or int(r["voxel_fs_code"]) in (17, 53, 18, 54)}
    subsets = {
        "all_323": {r["stem"] for r in anat_rows},
        "extra_mesial_319": {r["stem"] for r in anat_rows if r["stem"] not in mesial_stems},
        "extra_mesial_no_amygdala_318": {r["stem"] for r in anat_rows if r["stem"] not in mesial_stems_incl_amygdala},
        "gr_gr_115": {r["stem"] for r in anat_rows if r["tissue_class"] == "gr_gr"},
        "gr_gr_extra_mesial_112": {r["stem"] for r in anat_rows if r["tissue_class"] == "gr_gr" and r["stem"] not in mesial_stems},
        "gr_gr_extra_mesial_no_amygdala_111": {r["stem"] for r in anat_rows if r["tissue_class"] == "gr_gr" and r["stem"] not in mesial_stems_incl_amygdala},
        "non_temporal_253": {r["stem"] for r in anat_rows if r["nearest_gm_lobe"] not in ("Temporal", "Mesial temporal")},
    }
    subset_rows: list[dict[str, object]] = []
    for sname, stems in subsets.items():
        rows = _eval_subset_all_methods(combined, stems, all_thresholds, 20000, 20261260)
        for r in rows:
            subset_rows.append({"subset": sname, **r})
    _write_csv(args.output / "all_methods_extra_mesial_subsets.csv", subset_rows)

    # Priority 6 strictly extra-mesial-temporal subsets
    p6_csv = args.p6_session_csv
    p6_out = []
    if p6_csv.is_file():
        with p6_csv.open("r", encoding="utf-8", newline="") as f:
            p6_sess = list(csv.DictReader(f))
        stem_to_key = {r["stem"]: (r["subject"], r["run"]) for r in anat_rows}
        for sname in ("all_323", "extra_mesial_319", "gr_gr_115", "gr_gr_extra_mesial_112"):
            allowed_keys = {stem_to_key[st] for st in subsets[sname]}
            by_g: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
            for row in p6_sess:
                if row["endpoint"] == "integrated_pca3" and (row["ccepcoreg_subject"], row["run"]) in allowed_keys:
                    by_g[(row["restriction"], row["ccepcoreg_subject"])].append(row)
            for rest in sorted({k[0] for k in by_g}):
                pats = sorted({k[1] for k in by_g if k[0] == rest})
                rm = [float(np.median([float(x["response_conditional_template_median"]) for x in by_g[(rest, p)]])) for p in pats]
                ff = [float(np.mean([float(x["response_conditional_template_median"]) > 0.10 for x in by_g[(rest, p)]])) for p in pats]
                p6_out.append({
                    "subset": sname, "restriction": rest, "n_patients": len(pats),
                    "n_sessions": sum(len(by_g[(rest, p)]) for p in pats),
                    "patient_equal_response_cond_median": float(np.median(rm)),
                    "patient_equal_false_fire_median": float(np.median(ff)),
                })
        _write_csv(args.output / "ccep_restriction_extra_mesial_subsets.csv", p6_out)

    # Paired contrasts for IAS and contrast-normalized blind FastICA
    contrast_specs = [
        ("ias_depth_balanced_iso", "minimum_norm"),
        ("ias_depth_balanced_iso", "eloreta_type"),
        ("ias_depth_balanced_iso", "lcmv"),
        ("ias_depth_balanced_iso", "sparse_l1"),
        ("ias_depth_balanced_iso", "hierarchical_sparse_group"),
        ("ias_depth_balanced_iso", "fastica_baseline_k7_blind_contrast"),
        ("ias_depth_balanced_regwhite", "sparse_l1"),
        ("ias_depth_balanced_regwhite", "lcmv"),
        ("ias_depth_balanced_regwhite", "fastica_baseline_k7_blind_contrast"),
        ("sparse_l1", "fastica_baseline_k7_blind_contrast"),
        ("sparse_l1", "fastica_baseline_k20_blind_contrast"),
        ("sparse_l1", "fastica_session_blind_contrast"),
    ]
    c_rows = []
    for c_idx, (ma, mb) in enumerate(contrast_specs):
        va, vb = patient_vecs[("integrated_pca3", ma)], patient_vecs[("integrated_pca3", mb)]
        for e_idx, (en, k) in enumerate([("specificity_advantage", "spec"), ("auc_advantage", "auc")]):
            res = _paired_contrast(va[k], vb[k], 100000, 200000, 20261270 + 50 * c_idx + e_idx)
            c_rows.append({"endpoint": "integrated_pca3", "method_a": ma, "method_b": mb, "metric": en, **res})
    adj = _holm_adjust([float(r["p_raw"]) for r in c_rows])
    for r, pa in zip(c_rows, adj):
        r["p_holm"] = pa
        r["reject_0p05"] = int(pa < 0.05)
    _write_csv(args.output / "ias_paired_contrasts.csv", c_rows)

    summary_pca3 = {
        sname: {
            r["method"]: {
                "sens": round(float(r["mean_sensitivity"]), 4),
                "spec": round(float(r["mean_specificity"]), 4),
                "spec_ci95": [round(float(r["spec_ci95_low"]), 4), round(float(r["spec_ci95_high"]), 4)],
                "auc": round(float(r["mean_auc"]), 4),
                "auc_ci95": [round(float(r["auc_ci95_low"]), 4), round(float(r["auc_ci95_high"]), 4)],
            }
            for r in subset_rows
            if r["subset"] == sname and r["endpoint"] == "integrated_pca3"
        }
        for sname in ("all_323", "extra_mesial_319", "gr_gr_115", "gr_gr_extra_mesial_112")
    }

    report = {
        "schema_version": 1,
        "protocol": "IAS-DEPTH-BALANCED-BENCHMARK-v1",
        "completed_utc": _now(),
        "ok": True,
        "ds004752_ias_depth_balanced": {
            "macro_auc_bootstrap": ds_res["macro_auc_bootstrap"],
            "mean_convergence_fraction": ds_res["mean_convergence_fraction"],
        },
        "p7b_ias_convergence_fraction": ias_conv_hits / max(ias_total_calls, 1),
        "mesial_temporal_excluded_stems": sorted(mesial_stems),
        "integrated_pca3_by_subset": summary_pca3,
        "p6_extra_mesial": p6_out,
        "paired_contrasts": c_rows,
    }
    (args.output / "ias_benchmark_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "stage": "ias_benchmark_done",
        "ds004752_ias": ds_res["macro_auc_bootstrap"],
        "p7b_ias_conv": round(ias_conv_hits / max(ias_total_calls, 1), 4),
        "extended_all_323": {m: summary_pca3["all_323"][m] for m in EXTENDED_METHODS},
        "extended_gr_gr_112": {m: summary_pca3["gr_gr_extra_mesial_112"][m] for m in (*EXTENDED_METHODS, "sparse_l1", "lcmv", "hierarchical_sparse_group")},
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
