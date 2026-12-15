#/usr/bin/env python3
"""Multiplicative decomposition of support-normalized retained power (R_E = C_E * H_E)
and area-weighted minimum-norm cortical mimic cost across 50 HCP anatomies.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import traceback
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from anatomical.hippunfold_ensembles import (  # noqa: E402
    build_source_supports,
    deterministic_phase,
    oriented_intrinsic_coordinates,
    random_correlated_phases,
    referenced_leadfield,
    support_identifier,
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


def _decompose_phase_locked(
    leadfield_ref: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    phases_rad: np.ndarray,
    full_denominator: float,
    full_area_fraction: float,
) -> dict[str, float]:
    """Compute R_E, C_E, H_E, sqrt(C_E), CV_u(||g_i||), and P_E with exact identity check."""
    G_e = leadfield_ref[:, indices]
    norms = np.linalg.norm(G_e, axis=0)
    norms_sq = norms * norms
    u = weights
    # Weighted moments of ||g_i||_2
    m1 = float(np.sum(u * norms))
    m2 = float(np.sum(u * norms_sq))
    if m1 <= 0.0 or m2 <= 0.0:
        raise ValueError("support has non-positive lead-field norm moment")
    # Coherent field vector: h = sum_i u_i exp(i * phase_i) g_i
    real = G_e @ (u * np.cos(phases_rad))
    imag = G_e @ (u * np.sin(phases_rad))
    coherent_power = float(np.dot(real, real) + np.dot(imag, imag))
    R_E = coherent_power / m2
    C_E = coherent_power / (m1 * m1)
    H_E = (m1 * m1) / m2
    # Exact multiplicative identity check
    identity_err = abs(R_E - C_E * H_E)
    if identity_err > 1e-13:
        raise AssertionError(f"R_E != C_E * H_E: err={identity_err}")
    if not (-1e-12 <= R_E <= 1.0 + 1e-12 and -1e-12 <= C_E <= 1.0 + 1e-12 and 0.0 < H_E <= 1.0 + 1e-12):
        raise AssertionError(f"bounds violated: R={R_E}, C={C_E}, H={H_E}")
    R_E = min(max(R_E, 0.0), 1.0)
    C_E = min(max(C_E, 0.0), 1.0)
    H_E = min(max(H_E, 0.0), 1.0)
    cv_gain = math.sqrt(max(1.0 / H_E - 1.0, 0.0))
    P_E = (full_area_fraction ** 2) * coherent_power / full_denominator
    return {
        "R_E": R_E,
        "C_E": C_E,
        "H_E": H_E,
        "ahlfors_ic": math.sqrt(C_E),
        "gain_cv": cv_gain,
        "P_E": P_E,
        "identity_err": identity_err,
    }


def _decompose_patch_coherence(
    leadfield_ref: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    anterior: np.ndarray,
    pd_coord: np.ndarray,
    hemisphere_code: np.ndarray,
    bin_width: float,
    hemispheres_independent: bool,
    full_denominator: float,
    full_area_fraction: float,
) -> dict[str, float]:
    """Compute patch-coherent R_E = C_E * H_E with identical bin definition to Priority 2."""
    G_e = leadfield_ref[:, indices]
    norms = np.linalg.norm(G_e, axis=0)
    u = weights
    m1 = float(np.sum(u * norms))
    m2 = float(np.sum(u * norms * norms))

    ap = anterior[indices]
    pd = pd_coord[indices]
    hemi = hemisphere_code[indices]
    ap_bin = np.floor(np.clip(ap / bin_width, 0.0, 1.0 / bin_width - 1e-12)).astype(np.int64)
    pd_bin = np.floor(np.clip(pd / bin_width, 0.0, 1.0 / bin_width - 1e-12)).astype(np.int64)

    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for local_idx in range(len(indices)):
        hkey = int(hemi[local_idx]) if hemispheres_independent else 0
        groups[(hkey, int(ap_bin[local_idx]), int(pd_bin[local_idx]))].append(local_idx)

    # Sum of squared norms of within-patch coherent sums (matches anatomical/hippunfold_ensembles.py)
    patch_power = 0.0
    for members in groups.values():
        m_arr = np.asarray(members, dtype=np.int64)
        patch_field = G_e[:, m_arr] @ u[m_arr]
        patch_power += float(np.dot(patch_field, patch_field))

    R_E = patch_power / m2
    C_E = patch_power / (m1 * m1)
    H_E = (m1 * m1) / m2
    identity_err = abs(R_E - C_E * H_E)
    if identity_err > 1e-13:
        raise AssertionError(f"patch R_E != C_E * H_E: err={identity_err}")
    return {
        "R_E": min(max(R_E, 0.0), 1.0),
        "C_E": min(max(C_E, 0.0), 1.0),
        "H_E": min(max(H_E, 0.0), 1.0),
        "ahlfors_ic": math.sqrt(min(max(C_E, 0.0), 1.0)),
        "gain_cv": math.sqrt(max(1.0 / min(max(H_E, 1e-15), 1.0) - 1.0, 0.0)),
        "P_E": (full_area_fraction ** 2) * patch_power / full_denominator,
        "patch_count": float(len(groups)),
        "identity_err": identity_err,
    }


def _cortical_mimic_plausibility(
    hipp_leadfield_ref: np.ndarray,
    cort_leadfield_ref: np.ndarray,
    hipp_areas: np.ndarray,
    cort_areas: np.ndarray,
    supports: dict[str, Any],
) -> dict[str, float]:
    """Compute Proposition 1 minimum-norm cortical mimic plausibility ratios.

    For unit-moment hippocampal source patterns a (scaled so sum_i |a_i| = 1 or
    ||a||_2 = 1; we report both total current-moment L1 ratio and L2 dipole-moment
    ratio, plus area-weighted current-density L2 and L_inf ratios) producing sensor
    field h = G_h a, solve the exact minimum-norm cortical mimic b = G_c^+ h and
    area-weighted minimum current-density mimic b_cd.
    """
    # Fast exact pseudoinverse via 338x338 Gram eigendecomposition:
    # Since G_c is 338 x N_c (N_c >> 338), G_c^+ h = G_c^T (G_c G_c^T)^+ h.
    gram_c = cort_leadfield_ref @ cort_leadfield_ref.T
    gram_c = 0.5 * (gram_c + gram_c.T)
    eig_c, U_c = np.linalg.eigh(gram_c)
    order_c = np.argsort(eig_c)[::-1]
    eig_c = np.maximum(eig_c[order_c], 0.0)
    U_c = U_c[:, order_c]
    keep = eig_c > (1e-12 ** 2) * max(float(eig_c[0]), 1e-300)
    rank_c = int(np.count_nonzero(keep))
    inv_gram_c = (U_c[:, keep] / eig_c[keep][None, :]) @ U_c[:, keep].T

    # Area-weighted current-density operator: G_cd = G_c diag(sqrt(a_c))
    # G_cd G_cd^T = G_c diag(a_c) G_c^T (also 338 x 338)
    sqrt_ac = np.sqrt(cort_areas)
    G_cd = cort_leadfield_ref * sqrt_ac[None, :]
    gram_cd = G_cd @ G_cd.T
    gram_cd = 0.5 * (gram_cd + gram_cd.T)
    eig_cd, U_cd = np.linalg.eigh(gram_cd)
    order_cd = np.argsort(eig_cd)[::-1]
    eig_cd = np.maximum(eig_cd[order_cd], 0.0)
    U_cd = U_cd[:, order_cd]
    keep_cd = eig_cd > (1e-12 ** 2) * max(float(eig_cd[0]), 1e-300)
    inv_gram_cd = (U_cd[:, keep_cd] / eig_cd[keep_cd][None, :]) @ U_cd[:, keep_cd].T

    results: dict[str, float] = {
        "cortical_rank": float(rank_c),
        "cortical_sources": float(cort_leadfield_ref.shape[1]),
        "hippocampal_sources": float(hipp_leadfield_ref.shape[1]),
        "cortical_total_area_mm2": float(np.sum(cort_areas) * 1e6),
        "hippocampal_total_area_mm2": float(np.sum(hipp_areas) * 1e6),
    }

    # Evaluate canonical hippocampal patterns: bilateral whole zero-phase, anterior 25% zero-phase
    for label, sup_id in [
        ("bilateral_whole_zero", support_identifier("bilateral", "whole", 1.0)),
        ("bilateral_ant25_zero", support_identifier("bilateral", "anterior", 0.25)),
        ("left_whole_zero", support_identifier("left", "whole", 1.0)),
    ]:
        sup = supports[sup_id]
        # Uniform current density j_h = 1 A/m on active support => dipole moment a_i = area_i (A*m)
        a_h = np.zeros(hipp_leadfield_ref.shape[1], dtype=np.float64)
        a_h[sup.indices] = hipp_areas[sup.indices]
        h = hipp_leadfield_ref @ a_h
        h_norm = float(np.linalg.norm(h))

        # 1. Unweighted minimum-norm cortical dipole mimic: b = G_c^+ h = G_c^T (G_c G_c^T)^+ h
        b_mn = cort_leadfield_ref.T @ (inv_gram_c @ h)
        res_mn = float(np.linalg.norm(h - cort_leadfield_ref @ b_mn) / max(h_norm, 1e-30))
        # Current density of unweighted mimic j_c = b_mn / a_c
        j_mn = b_mn / cort_areas
        # 2. Area-weighted minimum current-density mimic: minimizes integral j_c^2 dA
        z_cd = G_cd.T @ (inv_gram_cd @ h)
        b_cd = sqrt_ac * z_cd
        j_cd = z_cd / sqrt_ac
        res_cd = float(np.linalg.norm(h - cort_leadfield_ref @ b_cd) / max(h_norm, 1e-30))

        # Hippocampal norms for j_h = 1 on support E:
        #   L1 dipole moment = sum_{i in E} a_i = A_E
        #   L2 dipole moment = sqrt(sum a_i^2)
        #   RMS current density = 1.0 (integrated sqrt(integral j_h^2 dA / A_E) = 1)
        #   Integrated current-density energy = integral j_h^2 dA = A_E
        hipp_l1_moment = float(np.sum(np.abs(a_h)))
        hipp_l2_moment = float(np.linalg.norm(a_h))
        hipp_cd_energy = float(np.sum(hipp_areas[sup.indices]))  # j_h = 1 on E
        cort_cd_energy = float(np.sum(cort_areas * (j_cd ** 2)))  # integral j_c^2 dA
        cort_rms_cd = math.sqrt(cort_cd_energy / float(np.sum(cort_areas)))
        # Participation / effective cortical area fraction capturing 90% of squared moment
        b_sq_sorted = np.sort(b_cd ** 2)[::-1]
        cum = np.cumsum(b_sq_sorted) / max(float(np.sum(b_sq_sorted)), 1e-30)
        frac_sources_90 = float((int(np.searchsorted(cum, 0.90)) + 1) / len(b_cd))

        results[f"{label}__res_mn"] = res_mn
        results[f"{label}__res_cd"] = res_cd
        results[f"{label}__mn_l1_moment_ratio"] = float(np.sum(np.abs(b_mn)) / hipp_l1_moment)
        results[f"{label}__mn_l2_moment_ratio"] = float(np.linalg.norm(b_mn) / hipp_l2_moment)
        results[f"{label}__cd_l1_moment_ratio"] = float(np.sum(np.abs(b_cd)) / hipp_l1_moment)
        results[f"{label}__cd_energy_ratio"] = float(cort_cd_energy / hipp_cd_energy)
        results[f"{label}__cd_rms_ratio_to_hipp_unit"] = float(cort_rms_cd)
        results[f"{label}__cd_peak_density_ratio_to_hipp_unit"] = float(np.max(np.abs(j_cd)))
        results[f"{label}__cd_p95_density_ratio_to_hipp_unit"] = float(np.quantile(np.abs(j_cd), 0.95))
        results[f"{label}__cd_90pct_energy_source_fraction"] = frac_sources_90
        results[f"{label}__mn_peak_density_ratio"] = float(np.max(np.abs(j_mn)))

    # Also evaluate 15 leading SVD modes of area-weighted hippocampal lead field (via 338x338 Gram)
    sqrt_ah = np.sqrt(hipp_areas)
    G_hd = hipp_leadfield_ref * sqrt_ah[None, :]
    gram_hd = G_hd @ G_hd.T
    gram_hd = 0.5 * (gram_hd + gram_hd.T)
    eig_h, U_h = np.linalg.eigh(gram_hd)
    order_h = np.argsort(eig_h)[::-1]
    s_h = np.sqrt(np.maximum(eig_h[order_h], 0.0))
    U_h = U_h[:, order_h]
    mode_ratios = []
    mode_residuals = []
    for k in range(min(15, len(s_h))):
        # Unit-energy hippocampal mode: ||z_h||_2 = 1 => h_k = s_k u_k
        h_k = s_h[k] * U_h[:, k]
        z_ck = G_cd.T @ (inv_gram_cd @ h_k)
        res_k = float(np.linalg.norm(h_k - G_cd @ z_ck) / max(float(np.linalg.norm(h_k)), 1e-30))
        # Ratio of cortical integrated current-density energy ||z_c||_2^2 to hippocampal ||z_h||_2^2 = 1
        mode_ratios.append(float(np.dot(z_ck, z_ck)))
        mode_residuals.append(res_k)
    results["top15_modes__max_rel_residual"] = float(max(mode_residuals))
    results["top15_modes__median_cd_energy_ratio"] = float(np.median(mode_ratios))
    results["top15_modes__min_cd_energy_ratio"] = float(np.min(mode_ratios))
    results["top15_modes__max_cd_energy_ratio"] = float(np.max(mode_ratios))
    results["mode1__cd_energy_ratio"] = float(mode_ratios[0])
    return results


def process_subject(args_tuple: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    subject, config = args_tuple
    hipp_dir = Path(config["hippunfold_forward_root"]) / subject
    leg_dir = Path(config["legacy_forward_root"]) / subject

    hipp_lf_raw = np.load(hipp_dir / "hippunfold-hippocampal-fixed-leadfield.npy", allow_pickle=False)
    with np.load(hipp_dir / "hippunfold-hippocampal-source-metadata.npz", allow_pickle=False) as meta:
        positions_m = np.asarray(meta["positions_m"], dtype=np.float64)
        areas_m2 = np.asarray(meta["area_weights_m2"], dtype=np.float64)
        ap_raw = np.asarray(meta["longitudinal_coordinate"], dtype=np.float64)
        pd_raw = np.asarray(meta["proximal_distal_coordinate"], dtype=np.float64)
        hemi_code = np.asarray(meta["hemisphere_code"], dtype=np.int8)

    hipp_lf_ref = referenced_leadfield(hipp_lf_raw)
    sup_cfg = config["support"]
    anterior, pd_norm, _ = oriented_intrinsic_coordinates(
        positions_m,
        ap_raw,
        pd_raw,
        hemi_code,
        areas_m2,
        endpoint_decile=float(sup_cfg["endpoint_decile"]),
        minimum_endpoint_separation_m=float(sup_cfg["minimum_endpoint_separation_m"]),
    )
    supports, _ = build_source_supports(
        anterior,
        pd_norm,
        hemi_code,
        areas_m2,
        hemisphere_families=sup_cfg["hemisphere_families"],
        focal_locations=sup_cfg["focal_locations"],
        focal_extents=sup_cfg["focal_extents"],
        include_whole_extent=bool(sup_cfg["include_whole_extent"]),
    )

    full_sup = supports[support_identifier("bilateral", "whole", 1.0)]
    full_norms_sq = np.sum(hipp_lf_ref[:, full_sup.indices] ** 2, axis=0)
    full_denom = float(np.sum(full_sup.conditional_weights * full_norms_sq))

    # 1. Deterministic supports x wave cycles
    det_rows: list[dict[str, object]] = []
    regimes = [("zero_phase", 0.0)] + [
        (f"wave_{c:g}_cycles", float(c)) for c in config["deterministic_phase"]["wave_cycles"]
    ]
    max_id_err = 0.0
    for sup_id, sup in sorted(supports.items()):
        for reg_name, cycles in regimes:
            phases = deterministic_phase(anterior[sup.indices], cycles)
            m = _decompose_phase_locked(
                hipp_lf_ref, sup.indices, sup.conditional_weights, phases, full_denom, sup.full_sheet_area_fraction
            )
            max_id_err = max(max_id_err, m["identity_err"])
            det_rows.append({
                "subject": subject,
                "support_id": sup_id,
                "hemisphere": sup.hemisphere,
                "location": sup.location,
                "target_extent": sup.target_extent,
                "regime": reg_name,
                "wave_cycles": cycles,
                **{k: v for k, v in m.items() if k != "identity_err"},
            })

    # 2. Patch coherence (whole sheets + focal 25% bilateral)
    patch_rows: list[dict[str, object]] = []
    patch_cfg = config["patch_coherence"]
    for sup_id, sup in sorted(supports.items()):
        if sup.location != "whole" and not (sup.hemisphere == "bilateral" and abs(sup.target_extent - 0.25) < 1e-9):
            continue
        for bw in patch_cfg["intrinsic_bin_widths"]:
            m = _decompose_patch_coherence(
                hipp_lf_ref,
                sup.indices,
                sup.conditional_weights,
                anterior,
                pd_norm,
                hemi_code,
                float(bw),
                bool(patch_cfg["hemispheres_independent"]),
                full_denom,
                sup.full_sheet_area_fraction,
            )
            max_id_err = max(max_id_err, m["identity_err"])
            patch_rows.append({
                "subject": subject,
                "support_id": sup_id,
                "hemisphere": sup.hemisphere,
                "location": sup.location,
                "target_extent": sup.target_extent,
                "intrinsic_bin_width": float(bw),
                **{k: v for k, v in m.items() if k != "identity_err"},
            })

    # 3. Random correlated phases (exact Priority 2 supports & seeds -> subject median over 32 reps)
    rand_rows: list[dict[str, object]] = []
    rand_cfg = config["random_phase"]
    for sup_spec in rand_cfg["supports"]:
        sup_id = support_identifier(str(sup_spec["hemisphere"]), str(sup_spec["location"]), float(sup_spec["extent"]))
        sup = supports[sup_id]
        for corr_len in rand_cfg["intrinsic_correlation_lengths"]:
            rep_metrics = []
            for rep_idx in range(int(rand_cfg["replicates"])):
                phases_rad, _ = random_correlated_phases(
                    anterior[sup.indices],
                    pd_norm[sup.indices],
                    hemi_code[sup.indices],
                    sup.conditional_weights,
                    correlation_length=float(corr_len),
                    features=int(rand_cfg["random_fourier_features"]),
                    phase_standard_deviation_rad=float(rand_cfg["marginal_phase_standard_deviation_rad"]),
                    master_seed=int(rand_cfg["master_seed"]),
                    seed_components=("random_phase", subject, sup_id, f"{float(corr_len):.6f}", rep_idx),
                )
                rep_metrics.append(
                    _decompose_phase_locked(
                        hipp_lf_ref, sup.indices, sup.conditional_weights, phases_rad, full_denom, sup.full_sheet_area_fraction
                    )
                )
            max_id_err = max(max_id_err, max(x["identity_err"] for x in rep_metrics))
            rand_rows.append({
                "subject": subject,
                "support_id": sup_id,
                "hemisphere": sup.hemisphere,
                "location": sup.location,
                "target_extent": sup.target_extent,
                "intrinsic_correlation_length": float(corr_len),
                "R_E": float(np.median([x["R_E"] for x in rep_metrics])),
                "C_E": float(np.median([x["C_E"] for x in rep_metrics])),
                "H_E": float(np.median([x["H_E"] for x in rep_metrics])),
                "ahlfors_ic": float(np.median([x["ahlfors_ic"] for x in rep_metrics])),
                "gain_cv": float(rep_metrics[0]["gain_cv"]),
                "P_E": float(np.median([x["P_E"] for x in rep_metrics])),
            })

    # 4. Proposition 1 cortical-mimic plausibility
    cort_lf_raw = np.load(leg_dir / "cortical-fixed-leadfield.npy", allow_pickle=False)
    with np.load(leg_dir / "cortical-source-metadata.npz", allow_pickle=False) as cmeta:
        cort_areas = np.asarray(cmeta["area_weights_m2"], dtype=np.float64)
    cort_lf_ref = referenced_leadfield(cort_lf_raw)
    mimic = {"subject": subject, **_cortical_mimic_plausibility(hipp_lf_ref, cort_lf_ref, areas_m2, cort_areas, supports)}

    return {
        "subject": subject,
        "det_rows": det_rows,
        "patch_rows": patch_rows,
        "rand_rows": rand_rows,
        "mimic": mimic,
        "max_identity_error": max_id_err,
    }


def _bootstrap_median_ci(values: np.ndarray, replicates: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(replicates, len(values)))
    meds = np.median(values[idx], axis=1)
    return float(np.quantile(meds, 0.025)), float(np.quantile(meds, 0.975))


def _summarize_group(
    rows: list[dict[str, object]],
    group_keys: tuple[str, ...],
    metric_keys: tuple[str, ...],
    replicates: int,
    seed: int,
) -> list[dict[str, object]]:
    grouped: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in group_keys)].append(row)
    out: list[dict[str, object]] = []
    for idx, (gkey, group) in enumerate(sorted(grouped.items())):
        rec: dict[str, object] = {k: v for k, v in zip(group_keys, gkey)}
        rec["n_subjects"] = len(group)
        for m_idx, mk in enumerate(metric_keys):
            arr = np.asarray([float(r[mk]) for r in group], dtype=np.float64)
            lo, hi = _bootstrap_median_ci(arr, replicates, seed + 1000 * idx + m_idx)
            rec[f"{mk}__median"] = float(np.median(arr))
            rec[f"{mk}__mean"] = float(np.mean(arr))
            rec[f"{mk}__q1"] = float(np.quantile(arr, 0.25))
            rec[f"{mk}__q3"] = float(np.quantile(arr, 0.75))
            rec[f"{mk}__min"] = float(np.min(arr))
            rec[f"{mk}__max"] = float(np.max(arr))
            rec[f"{mk}__ci95_low"] = lo
            rec[f"{mk}__ci95_high"] = hi
        out.append(rec)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/hcp_hippunfold_ensembles_v1_1.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    subjects = [
        line.strip()
        for line in (PROJECT_ROOT / str(config["subjects_file"])).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(json.dumps({"stage": "eq2_start", "utc": _now(), "subjects": len(subjects), "workers": args.workers}), flush=True)

    det_all: list[dict[str, object]] = []
    patch_all: list[dict[str, object]] = []
    rand_all: list[dict[str, object]] = []
    mimic_all: list[dict[str, object]] = []
    max_id_err = 0.0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_subject, (sub, config)): sub for sub in subjects}
        done = 0
        for fut in as_completed(futs):
            sub = futs[fut]
            res = fut.result()
            det_all.extend(res["det_rows"])
            patch_all.extend(res["patch_rows"])
            rand_all.extend(res["rand_rows"])
            mimic_all.append(res["mimic"])
            max_id_err = max(max_id_err, float(res["max_identity_error"]))
            done += 1
            if done % 10 == 0 or done == len(subjects):
                print(json.dumps({"stage": "eq2_progress", "done": done, "total": len(subjects), "utc": _now()}), flush=True)

    metric_keys = ("R_E", "C_E", "H_E", "ahlfors_ic", "gain_cv", "P_E")
    det_pop = _summarize_group(
        det_all,
        ("support_id", "hemisphere", "location", "target_extent", "regime", "wave_cycles"),
        metric_keys,
        args.bootstrap_replicates,
        20261215,
    )
    patch_pop = _summarize_group(
        patch_all,
        ("support_id", "hemisphere", "location", "target_extent", "intrinsic_bin_width"),
        metric_keys,
        args.bootstrap_replicates,
        20261216,
    )
    rand_pop = _summarize_group(
        rand_all,
        ("support_id", "hemisphere", "location", "target_extent", "intrinsic_correlation_length"),
        metric_keys,
        args.bootstrap_replicates,
        20261217,
    )

    frozen_p2 = PROJECT_ROOT / "results/priority2_deterministic_population_v1_1.csv"
    max_frozen_diff = 0.0
    if frozen_p2.is_file():
        frozen_map: dict[tuple[str, str], float] = {}
        with frozen_p2.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                frozen_map[(row["support_id"], row["regime"])] = float(
                    row["support_normalized_retained_power_ratio__median"]
                )
        for row in det_pop:
            key = (str(row["support_id"]), str(row["regime"]))
            if key in frozen_map:
                max_frozen_diff = max(max_frozen_diff, abs(float(row["R_E__median"]) - frozen_map[key]))

    # Summarize mimic plausibility across 50 anatomies
    mimic_keys = [k for k in mimic_all[0] if k != "subject"]
    mimic_summary: dict[str, dict[str, float]] = {}
    for idx, mk in enumerate(mimic_keys):
        arr = np.asarray([float(r[mk]) for r in mimic_all], dtype=np.float64)
        lo, hi = _bootstrap_median_ci(arr, args.bootstrap_replicates, 20261218 + idx)
        mimic_summary[mk] = {
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "ci95_low": lo,
            "ci95_high": hi,
        }

    _write_csv(args.output / "eq2_decomposition_deterministic_population.csv", det_pop)
    _write_csv(args.output / "eq2_decomposition_patch_population.csv", patch_pop)
    _write_csv(args.output / "eq2_decomposition_random_population.csv", rand_pop)
    _write_csv(args.output / "eq2_decomposition_subject_whole_zero.csv", [
        r for r in det_all if r["location"] == "whole" and abs(float(r["target_extent"]) - 1.0) < 1e-9
    ])
    _write_csv(args.output / "cortical_mimic_plausibility_subjects.csv", sorted(mimic_all, key=lambda r: str(r["subject"])))

    # Extract headline highlights
    headline_det = {}
    for row in det_pop:
        if (row["location"] == "whole" and row["regime"] == "zero_phase") or (
            row["hemisphere"] == "bilateral" and row["location"] == "whole"
        ) or (
            row["hemisphere"] == "bilateral" and row["regime"] == "zero_phase" and row["target_extent"] in (0.05, 0.25, 0.5)
        ):
            tag = f"{row['support_id']}__{row['regime']}"
            headline_det[tag] = {
                "R_E_pct": 100.0 * float(row["R_E__median"]),
                "R_E_ci95": [100.0 * float(row["R_E__ci95_low"]), 100.0 * float(row["R_E__ci95_high"])],
                "C_E_pct": 100.0 * float(row["C_E__median"]),
                "C_E_ci95": [100.0 * float(row["C_E__ci95_low"]), 100.0 * float(row["C_E__ci95_high"])],
                "H_E_pct": 100.0 * float(row["H_E__median"]),
                "H_E_ci95": [100.0 * float(row["H_E__ci95_low"]), 100.0 * float(row["H_E__ci95_high"])],
                "ahlfors_ic_median": float(row["ahlfors_ic__median"]),
                "gain_cv_median": float(row["gain_cv__median"]),
                "P_E_pct": 100.0 * float(row["P_E__median"]),
            }

    report = {
        "schema_version": 1,
        "protocol": "EQ2-DECOMPOSITION-AND-MIMIC-COST-v1",
        "completed_utc": _now(),
        "ok": bool(max_id_err < 1e-13 and max_frozen_diff < 1e-12 and len(mimic_all) == 50),
        "subject_count": len(subjects),
        "max_multiplicative_identity_error": max_id_err,
        "max_diff_vs_frozen_priority2_R_E_median": max_frozen_diff,
        "headline_eq2_decomposition": headline_det,
        "cortical_mimic_plausibility_summary": mimic_summary,
    }
    (args.output / "eq2_decomposition_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "eq2_done", "ok": report["ok"], "max_id_err": max_id_err, "max_frozen_diff": max_frozen_diff}, indent=2), flush=True)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
