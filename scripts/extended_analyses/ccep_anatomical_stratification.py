#/usr/bin/env python3
"""Anatomical parcellation (MNI152 Desikan-Killiany consensus lobes, hippocampal distance,
and bipolar tissue class) and stratified evaluation of the intracerebral stimulation dataset.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import json
import os
import math
from pathlib import Path
import sys
import traceback
from typing import Any

import nibabel as nib
import numpy as np
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from empirical.working_memory import roc_auc  # noqa: E402
from empirical.injection_benchmark import (  # noqa: E402
    patient_equal_injection_threshold,
    patient_equal_sensitivity,
)

# Standard FreeSurfer Desikan-Killiany cortical parcel IDs (1000+ LH, 2000+ RH)
DK_LABELS: dict[int, tuple[str, str]] = {
    1: ("bankssts", "Temporal"),
    2: ("caudalanteriorcingulate", "Cingulate"),
    3: ("caudalmiddlefrontal", "Frontal"),
    5: ("cuneus", "Occipital"),
    6: ("entorhinal", "Mesial temporal"),
    7: ("fusiform", "Temporal"),
    8: ("inferiorparietal", "Parietal"),
    9: ("inferiortemporal", "Temporal"),
    10: ("isthmuscingulate", "Cingulate"),
    11: ("lateraloccipital", "Occipital"),
    12: ("lateralorbitofrontal", "Frontal"),
    13: ("lingual", "Occipital"),
    14: ("medialorbitofrontal", "Frontal"),
    15: ("middletemporal", "Temporal"),
    16: ("parahippocampal", "Mesial temporal"),
    17: ("paracentral", "Frontal"),
    18: ("parsopercularis", "Frontal"),
    19: ("parsorbitalis", "Frontal"),
    20: ("parstriangularis", "Frontal"),
    21: ("pericalcarine", "Occipital"),
    22: ("postcentral", "Parietal"),
    23: ("posteriorcingulate", "Cingulate"),
    24: ("precentral", "Frontal"),
    25: ("precuneus", "Parietal"),
    26: ("rostralanteriorcingulate", "Cingulate"),
    27: ("rostralmiddlefrontal", "Frontal"),
    28: ("superiorfrontal", "Frontal"),
    29: ("superiorparietal", "Parietal"),
    30: ("superiortemporal", "Temporal"),
    31: ("supramarginal", "Parietal"),
    32: ("frontalpole", "Frontal"),
    33: ("temporalpole", "Temporal"),
    34: ("transversetemporal", "Temporal"),
    35: ("insula", "Insula"),
}

SUBCORTICAL_LABELS: dict[int, tuple[str, str]] = {
    2: ("Left-Cerebral-White-Matter", "White matter"),
    41: ("Right-Cerebral-White-Matter", "White matter"),
    10: ("Left-Thalamus", "Subcortical"),
    49: ("Right-Thalamus", "Subcortical"),
    11: ("Left-Caudate", "Subcortical"),
    50: ("Right-Caudate", "Subcortical"),
    12: ("Left-Putamen", "Subcortical"),
    51: ("Right-Putamen", "Subcortical"),
    13: ("Left-Pallidum", "Subcortical"),
    52: ("Right-Pallidum", "Subcortical"),
    17: ("Left-Hippocampus", "Mesial temporal"),
    53: ("Right-Hippocampus", "Mesial temporal"),
    18: ("Left-Amygdala", "Mesial temporal"),
    54: ("Right-Amygdala", "Mesial temporal"),
    26: ("Left-Accumbens", "Subcortical"),
    58: ("Right-Accumbens", "Subcortical"),
}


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


def _decode_fs_label(code: int) -> tuple[str, str, str]:
    """Return (hemisphere, region_name, lobe)."""
    if 1000 < code < 1100 and (code - 1000) in DK_LABELS:
        name, lobe = DK_LABELS[code - 1000]
        return "left", f"ctx-lh-{name}", lobe
    if 2000 < code < 2100 and (code - 2000) in DK_LABELS:
        name, lobe = DK_LABELS[code - 2000]
        return "right", f"ctx-rh-{name}", lobe
    if code in SUBCORTICAL_LABELS:
        name, lobe = SUBCORTICAL_LABELS[code]
        hemi = "left" if name.startswith("Left-") else "right"
        return hemi, name, lobe
    return "unknown", f"fs-{code}", "Other"


def _build_mni152_consensus_atlas(hcp_root: Path, subjects: list[str]) -> tuple[np.ndarray, np.ndarray, cKDTree, np.ndarray, cKDTree]:
    """Build a 50-subject MNI152 majority-vote cortical + hippocampal atlas."""
    print(json.dumps({"stage": "ccep_building_mni152_atlas", "subjects": len(subjects), "utc": _now()}), flush=True)
    ref_img = nib.load(str(hcp_root / subjects[0] / "MNINonLinear/aparc+aseg.nii.gz"))
    affine = np.asarray(ref_img.affine, dtype=np.float64)
    shape = ref_img.shape[:3]
    # Collect hippocampal probability mask and cortical gray-matter voxel votes
    hipp_count = np.zeros(shape, dtype=np.int16)
    # Track per-voxel cortical parcel votes using a subset of cortical IDs (1001..1035, 2001..2035) + subcortical
    # Memory-efficient: stack only for the 323 queried neighborhoods? Even simpler:
    # For 20 subjects (or all 50), 50 * 260*311*260 uint16 = ~2 GB We have 125 GB RAM, or we can subsample/query per point
    # Querying exact 50-subject mode AT EACH OF THE 323 POINTS + 5mm sphere is instant AND exact
    # First build a fast hippocampus union/majority mask over all 50 subjects:
    for sub in subjects:
        data = np.asarray(nib.load(str(hcp_root / sub / "MNINonLinear/aparc+aseg.nii.gz")).dataobj)
        hipp_count += ((data == 17) | (data == 53)).astype(np.int16)
    hipp_mask = hipp_count >= (len(subjects) // 2)  # >= 50% consensus MNI152 hippocampus
    hipp_ijk = np.argwhere(hipp_mask)
    hipp_xyz_mm = nib.affines.apply_affine(affine, hipp_ijk)
    hipp_tree = cKDTree(hipp_xyz_mm)

    # Also build cortical gray-matter majority mask from first subject + verify via 50-subject mode at contacts
    # Actually let's build a cortical parcel lookup from all 50 subjects on a 50-subject cortical majority map:
    # We'll return affine, hipp_tree, and do exact 50-subject voting at each contact + nearest cortical GM parcel
    # Build cortical GM voxel positions from >=25% consensus cortical ribbon across 50 subjects:
    gm_count = np.zeros(shape, dtype=np.int16)
    # Store 10 evenly spaced subjects' full volumes? No, even better: store ALL 50 subjects' volumes?
    # Wait: 260*311*260 = 21,023,600 voxels. 50 * 21M * 2 bytes = 2.1 GB Easily fits in 125 GB RAM
    all_vols = np.empty((len(subjects), *shape), dtype=np.int16)
    for idx, sub in enumerate(subjects):
        vol = np.asarray(nib.load(str(hcp_root / sub / "MNINonLinear/aparc+aseg.nii.gz")).dataobj, dtype=np.int16)
        all_vols[idx] = vol
        gm_count += (((vol > 1000) & (vol < 1100)) | ((vol > 2000) & (vol < 2100))).astype(np.int16)
    gm_mask = gm_count >= (len(subjects) // 2)
    gm_ijk = np.argwhere(gm_mask)
    gm_xyz_mm = nib.affines.apply_affine(affine, gm_ijk)
    gm_tree = cKDTree(gm_xyz_mm)
    print(json.dumps({"stage": "ccep_atlas_ready", "hipp_voxels": int(len(hipp_ijk)), "gm_voxels": int(len(gm_ijk)), "utc": _now()}), flush=True)
    return all_vols, affine, gm_tree, gm_ijk, hipp_tree


def _bootstrap_ci(values: np.ndarray, func, replicates: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(replicates, len(values)))
    samples = func(values[idx], axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def _eval_p7b_subset(
    consensus_rows: list[dict[str, str]],
    allowed_stems: set[str],
    all_thresholds: dict[tuple[str, str, str], float],
    replicates: int,
    seed: int,
) -> list[dict[str, object]]:
    """Evaluate Priority 7b v2 metrics on a subset of sessions.

    Computes BOTH:
      (a) fixed_all_session_threshold: using the exact leave-one-patient-out threshold
          learned from all sessions (tests whether cortical specificity changes on the
          subset without changing the operating threshold), AND
      (b) recalibrated_subset_threshold: re-learning the LOPO 0.80-sensitivity threshold
          within the subset (when >= 2 patients remain), plus threshold-free AUC.
    """
    methods = sorted({r["method"] for r in consensus_rows})
    endpoints = sorted({r["endpoint"] for r in consensus_rows})
    subset = [r for r in consensus_rows if r["stem"] in allowed_stems]
    out: list[dict[str, object]] = []
    for ep_idx, ep in enumerate(endpoints):
        for m_idx, method in enumerate(methods):
            sel = [r for r in subset if r["endpoint"] == ep and r["method"] == method]
            by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
            for r in sel:
                by_patient[r["patient"]].append(r)
            patients = sorted(by_patient)
            if len(patients) < 2:
                continue

            # Fixed-threshold evaluation
            ff_fixed = []
            sens_fixed = []
            # Recalibrated LOPO threshold evaluation
            ff_recal = []
            sens_recal = []
            # Threshold-free patient AUC (injection vs response)
            patient_aucs = []
            for p in patients:
                test_rows = by_patient[p]
                thr_fix = all_thresholds[(ep, method, p)]
                resp_vals = np.asarray([float(r["response_delta_median"]) for r in test_rows], dtype=np.float64)
                inj_vals = np.asarray([float(r["injection_delta_median"]) for r in test_rows], dtype=np.float64)
                ff_fixed.append(float(np.mean(resp_vals > thr_fix)))
                sens_fixed.append(float(np.mean(inj_vals > thr_fix)))

                # Recalibrated threshold from other patients in subset
                train_rows = [r for q in patients if q != p for r in by_patient[q]]
                tr_scores = np.asarray([float(r["injection_delta_median"]) for r in train_rows], dtype=np.float64)
                tr_pats = np.asarray([r["patient"] for r in train_rows], dtype=str)
                if len(set(tr_pats)) >= 2:
                    thr_rec = patient_equal_injection_threshold(tr_scores, tr_pats, 0.80)
                    ff_recal.append(float(np.mean(resp_vals > thr_rec)))
                    sens_recal.append(float(np.mean(inj_vals > thr_rec)))

                # Patient-level ROC AUC (injection=1 vs cortical response=0)
                y = np.concatenate([np.ones(len(inj_vals), dtype=int), np.zeros(len(resp_vals), dtype=int)])
                s = np.concatenate([inj_vals, resp_vals])
                patient_aucs.append(float(roc_auc(y, s)))

            ff_fix_arr = np.asarray(ff_fixed, dtype=np.float64)
            spec_fix_arr = 1.0 - ff_fix_arr
            sens_fix_arr = np.asarray(sens_fixed, dtype=np.float64)
            auc_arr = np.asarray(patient_aucs, dtype=np.float64)

            s_base = seed + 1000 * ep_idx + 17 * m_idx
            spec_lo, spec_hi = _bootstrap_ci(spec_fix_arr, np.mean, replicates, s_base + 1)
            sens_lo, sens_hi = _bootstrap_ci(sens_fix_arr, np.mean, replicates, s_base + 2)
            auc_lo, auc_hi = _bootstrap_ci(auc_arr, np.mean, replicates, s_base + 3)
            spec_rec_mean = float(1.0 - np.mean(ff_recal)) if ff_recal else float("nan")
            sens_rec_mean = float(np.mean(sens_recal)) if sens_recal else float("nan")

            out.append({
                "endpoint": ep,
                "method": method,
                "n_patients": len(patients),
                "n_sessions": len(sel),
                "fixed_thr_mean_sensitivity": float(np.mean(sens_fix_arr)),
                "fixed_thr_mean_sensitivity_ci95_low": sens_lo,
                "fixed_thr_mean_sensitivity_ci95_high": sens_hi,
                "fixed_thr_mean_specificity": float(np.mean(spec_fix_arr)),
                "fixed_thr_mean_specificity_ci95_low": spec_lo,
                "fixed_thr_mean_specificity_ci95_high": spec_hi,
                "fixed_thr_median_false_fire": float(np.median(ff_fix_arr)),
                "recal_thr_mean_sensitivity": sens_rec_mean,
                "recal_thr_mean_specificity": spec_rec_mean,
                "mean_discrimination_auc": float(np.mean(auc_arr)),
                "mean_discrimination_auc_ci95_low": auc_lo,
                "mean_discrimination_auc_ci95_high": auc_hi,
            })
    return out


def _eval_p6_subset(
    p6_session_rows: list[dict[str, Any]],
    allowed_keys: set[tuple[str, str]],
    threshold: float,
    replicates: int,
    seed: int,
) -> list[dict[str, object]]:
    """Re-summarize Priority 6 conditional attribution & false-fire fraction on a session subset."""
    by_group: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in p6_session_rows:
        if (row["ccepcoreg_subject"], row["run"]) not in allowed_keys:
            continue
        by_group[(row["endpoint"], row["restriction"], row["ccepcoreg_subject"])].append(row)

    endpoints = sorted({k[0] for k in by_group})
    restrictions = sorted({k[1] for k in by_group})
    out: list[dict[str, object]] = []
    for ep_idx, ep in enumerate(endpoints):
        for r_idx, rest in enumerate(restrictions):
            patients = sorted({k[2] for k in by_group if k[0] == ep and k[1] == rest})
            if not patients:
                continue
            resp_meds = []
            diff_meds = []
            ff_fracs = []
            n_sess = 0
            for p in patients:
                grp = by_group[(ep, rest, p)]
                n_sess += len(grp)
                rv = np.asarray([float(x["response_conditional_template_median"]) for x in grp], dtype=np.float64)
                bv = np.asarray([float(x["baseline_conditional_template_median"]) for x in grp], dtype=np.float64)
                resp_meds.append(float(np.median(rv)))
                diff_meds.append(float(np.median(rv - bv)))
                ff_fracs.append(float(np.mean(rv > threshold)))
            r_arr = np.asarray(resp_meds, dtype=np.float64)
            d_arr = np.asarray(diff_meds, dtype=np.float64)
            f_arr = np.asarray(ff_fracs, dtype=np.float64)
            s_base = seed + 500 * ep_idx + 13 * r_idx
            r_lo, r_hi = _bootstrap_ci(r_arr, np.median, replicates, s_base + 1)
            f_lo, f_hi = _bootstrap_ci(f_arr, np.median, replicates, s_base + 2)
            out.append({
                "endpoint": ep,
                "restriction": rest,
                "n_patients": len(patients),
                "n_sessions": n_sess,
                "patient_equal_response_conditional_median": float(np.median(r_arr)),
                "patient_equal_response_conditional_ci95_low": r_lo,
                "patient_equal_response_conditional_ci95_high": r_hi,
                "patient_equal_response_minus_baseline_median": float(np.median(d_arr)),
                "patient_equal_false_fire_fraction_median": float(np.median(f_arr)),
                "patient_equal_false_fire_fraction_mean": float(np.mean(f_arr)),
                "patient_equal_false_fire_ci95_low": f_lo,
                "patient_equal_false_fire_ci95_high": f_hi,
            })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ccep-root", type=Path, default=Path(os.environ.get("HIPP_DATA_ROOT", "source_data")) / "ccepcoreg")
    parser.add_argument("--audit", type=Path, default=Path(os.environ.get("HIPP_DERIVATIVES_ROOT", "derivatives")) / "ccepcoreg_priority6_status_v1/input_audit_v3.json")
    parser.add_argument("--hcp-root", type=Path, default=Path(os.environ.get("HIPP_DATA_ROOT", "source_data")) / "hcp_ya")
    parser.add_argument("--subjects-file", type=Path, default=PROJECT_ROOT / "configs/hcp_ya_50_subjects.txt")
    parser.add_argument("--p6-session-csv", type=Path, default=Path(os.environ.get("HIPP_DERIVATIVES_ROOT", "derivatives")) / "priority6_ccepcoreg_v1_1/full/summary/session_consensus.csv")
    parser.add_argument("--p7b-consensus-csv", type=Path, default=PROJECT_ROOT / "results/priority7b_v2_template_consensus_session_scores.csv")
    parser.add_argument("--p7b-patient-csv", type=Path, default=PROJECT_ROOT / "results/priority7b_v2_patient_metrics.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    subjects = [s.strip() for s in args.subjects_file.read_text(encoding="utf-8").splitlines() if s.strip()]

    # Build 50-subject MNI152 consensus atlas
    all_vols, affine, gm_tree, gm_ijk, hipp_tree = _build_mni152_consensus_atlas(args.hcp_root, subjects)
    inv_affine = np.linalg.inv(affine)
    shape = all_vols.shape[1:]

    # Parse all 323 CCEP sessions
    epochs_root = args.ccep_root / "derivatives/epochs"
    mni_cache: dict[str, dict[str, tuple[float, float, float]]] = {}
    session_meta: list[dict[str, object]] = []

    for s in audit["sessions"]:
        sub = str(s["subject"])
        run = str(s["run"])
        stem = str(s["stem"])
        if sub not in mni_cache:
            elec_path = epochs_root / sub / "ieeg" / f"{sub}_task-ccepcoreg_space-MNI152NLin2009aSym_electrodes.tsv"
            coords: dict[str, tuple[float, float, float]] = {}
            with elec_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f, delimiter="\t"):
                    # Coordinates in OSF TSV are in METERS -> convert to mm
                    coords[row["name"].strip()] = (
                        float(row["x"]) * 1000.0,
                        float(row["y"]) * 1000.0,
                        float(row["z"]) * 1000.0,
                    )
            mni_cache[sub] = coords

        jpath = epochs_root / sub / "eeg" / f"{stem}_epochs.json"
        meta = json.loads(jpath.read_text(encoding="utf-8"))
        desc = str(meta.get("Description", ""))
        body = desc.split("Stimulation of ")[-1].split(" (")[0].strip()
        tokens = body.split()
        contact = tokens[0]
        intensity = tokens[1] if len(tokens) > 1 else ""
        duration = tokens[2] if len(tokens) > 2 else ""
        freq = tokens[3] if len(tokens) > 3 else ""
        angle = tokens[4] if len(tokens) > 4 else ""
        tissue = tokens[-1]

        if contact not in mni_cache[sub]:
            raise KeyError(f"Contact {contact} not found in MNI electrodes TSV for {sub} ({stem})")
        x_mm, y_mm, z_mm = mni_cache[sub][contact]
        xyz = np.array([x_mm, y_mm, z_mm], dtype=np.float64)

        # Distance to MNI152 consensus hippocampus
        hipp_dist_mm = float(hipp_tree.query(xyz, k=1)[0])

        # Exact voxel majority label across 50 HCP subjects
        ijk = np.rint(nib.affines.apply_affine(inv_affine, xyz)).astype(int)
        ijk = np.clip(ijk, [0, 0, 0], [shape[0] - 1, shape[1] - 1, shape[2] - 1])
        voxel_codes = all_vols[:, ijk[0], ijk[1], ijk[2]]
        # Majority non-zero code at voxel
        nz = voxel_codes[voxel_codes > 0]
        voxel_mode = int(Counter(nz.tolist()).most_common(1)[0][0]) if len(nz) else 0
        v_hemi, v_region, v_lobe = _decode_fs_label(voxel_mode)

        # Nearest cortical gray-matter Desikan-Killiany parcel (using majority across 50 subjects at nearest GM voxel)
        gm_dist_mm, gm_idx = gm_tree.query(xyz, k=1)
        g_ijk = gm_ijk[int(gm_idx)]
        gm_codes = all_vols[:, g_ijk[0], g_ijk[1], g_ijk[2]]
        gm_only = gm_codes[((gm_codes > 1000) & (gm_codes < 1100)) | ((gm_codes > 2000) & (gm_codes < 2100))]
        gm_mode = int(Counter(gm_only.tolist()).most_common(1)[0][0]) if len(gm_only) else 0
        gm_hemi, gm_region, gm_lobe = _decode_fs_label(gm_mode)

        session_meta.append({
            "subject": sub,
            "run": run,
            "stem": stem,
            "contact": contact,
            "intensity": intensity,
            "duration": duration,
            "frequency": freq,
            "angle": angle,
            "tissue_class": tissue,
            "mni_x_mm": round(x_mm, 3),
            "mni_y_mm": round(y_mm, 3),
            "mni_z_mm": round(z_mm, 3),
            "hippocampus_distance_mm": round(hipp_dist_mm, 3),
            "voxel_fs_code": voxel_mode,
            "voxel_region": v_region,
            "voxel_lobe": v_lobe,
            "nearest_gm_distance_mm": round(float(gm_dist_mm), 3),
            "nearest_gm_hemisphere": gm_hemi,
            "nearest_gm_region": gm_region,
            "nearest_gm_lobe": gm_lobe,
        })

    _write_csv(args.output / "ccep_323_sessions_anatomy.csv", session_meta)

    # Summary counts by tissue class, lobe, region, hemisphere, distance
    tissue_counts = Counter(str(r["tissue_class"]) for r in session_meta)
    lobe_counts = Counter(str(r["nearest_gm_lobe"]) for r in session_meta)
    lobe_by_tissue: dict[str, dict[str, int]] = {}
    for tc in sorted(tissue_counts):
        lobe_by_tissue[tc] = dict(Counter(str(r["nearest_gm_lobe"]) for r in session_meta if r["tissue_class"] == tc))
    region_counts = Counter(str(r["nearest_gm_region"]).replace("ctx-lh-", "").replace("ctx-rh-", "") for r in session_meta)
    hemi_counts = Counter(str(r["nearest_gm_hemisphere"]) for r in session_meta)
    hipp_dists = np.asarray([float(r["hippocampus_distance_mm"]) for r in session_meta], dtype=np.float64)
    in_hipp_count = sum(int(r["voxel_fs_code"]) in (17, 53) for r in session_meta)
    near_hipp_15mm = sum(float(r["hippocampus_distance_mm"]) <= 15.0 for r in session_meta)
    near_hipp_25mm = sum(float(r["hippocampus_distance_mm"]) <= 25.0 for r in session_meta)

    # Define stratification subsets
    subsets: dict[str, list[dict[str, object]]] = {
        "all_323": session_meta,
        "gr_gr_only": [r for r in session_meta if r["tissue_class"] == "gr_gr"],
        "gr_wh_only": [r for r in session_meta if r["tissue_class"] == "gr_wh"],
        "wh_wh_only": [r for r in session_meta if r["tissue_class"] == "wh_wh"],
        "gray_involved_gr_gr_plus_gr_wh": [r for r in session_meta if r["tissue_class"] in ("gr_gr", "gr_wh")],
        "non_temporal": [r for r in session_meta if r["nearest_gm_lobe"] not in ("Temporal", "Mesial temporal")],
        "distant_from_hipp_gt25mm": [r for r in session_meta if float(r["hippocampus_distance_mm"]) > 25.0],
        "gr_gr_and_non_temporal": [
            r for r in session_meta
            if r["tissue_class"] == "gr_gr" and r["nearest_gm_lobe"] not in ("Temporal", "Mesial temporal")
        ],
    }

    with args.p7b_consensus_csv.open("r", encoding="utf-8", newline="") as f:
        p7b_consensus = list(csv.DictReader(f))
    all_thresholds: dict[tuple[str, str, str], float] = {}
    with args.p7b_patient_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            all_thresholds[(row["endpoint"], row["method"], row["patient"])] = float(row["threshold"])

    p7b_strat_rows: list[dict[str, object]] = []
    for sub_name, sub_list in subsets.items():
        stems = {str(r["stem"]) for r in sub_list}
        rows = _eval_p7b_subset(p7b_consensus, stems, all_thresholds, args.bootstrap_replicates, 20261220)
        for r in rows:
            p7b_strat_rows.append({"subset": sub_name, **r})
    _write_csv(args.output / "p7b_v2_stratified_by_tissue_and_region.csv", p7b_strat_rows)

    p6_strat_rows: list[dict[str, object]] = []
    if args.p6_session_csv.is_file():
        with args.p6_session_csv.open("r", encoding="utf-8", newline="") as f:
            p6_sessions = list(csv.DictReader(f))
        for sub_name, sub_list in subsets.items():
            keys = {(str(r["subject"]), str(r["run"])) for r in sub_list}
            rows = _eval_p6_subset(p6_sessions, keys, 0.10, args.bootstrap_replicates, 20261230)
            for r in rows:
                p6_strat_rows.append({"subset": sub_name, **r})
        _write_csv(args.output / "p6_stratified_by_tissue_and_region.csv", p6_strat_rows)

    subset_counts = {
        k: {
            "sessions": len(v),
            "patients": len({str(r["subject"]) for r in v}),
        }
        for k, v in subsets.items()
    }

    report = {
        "schema_version": 1,
        "protocol": "CCEP-ANATOMY-AND-TISSUE-STRATIFICATION-v1",
        "completed_utc": _now(),
        "ok": bool(len(session_meta) == 323 and sum(tissue_counts.values()) == 323),
        "total_sessions": len(session_meta),
        "total_patients": len({str(r["subject"]) for r in session_meta}),
        "tissue_counts": dict(tissue_counts),
        "hemisphere_counts": dict(hemi_counts),
        "lobe_counts": dict(lobe_counts),
        "lobe_by_tissue": lobe_by_tissue,
        "top_15_cortical_regions": region_counts.most_common(15),
        "hippocampus_distance_mm": {
            "min": float(np.min(hipp_dists)),
            "q1": float(np.quantile(hipp_dists, 0.25)),
            "median": float(np.median(hipp_dists)),
            "q3": float(np.quantile(hipp_dists, 0.75)),
            "max": float(np.max(hipp_dists)),
            "sessions_inside_hipp_mask": int(in_hipp_count),
            "sessions_within_15mm": int(near_hipp_15mm),
            "sessions_within_25mm": int(near_hipp_25mm),
        },
        "subset_counts": subset_counts,
        "p7b_integrated_pca3_highlights": {
            sub_name: {
                r["method"]: {
                    "fixed_thr_sens": round(float(r["fixed_thr_mean_sensitivity"]), 4),
                    "fixed_thr_spec": round(float(r["fixed_thr_mean_specificity"]), 4),
                    "recal_thr_spec": round(float(r["recal_thr_mean_specificity"]), 4),
                    "auc": round(float(r["mean_discrimination_auc"]), 4),
                    "auc_ci95": [round(float(r["mean_discrimination_auc_ci95_low"]), 4), round(float(r["mean_discrimination_auc_ci95_high"]), 4)],
                }
                for r in p7b_strat_rows
                if r["subset"] == sub_name and r["endpoint"] == "integrated_pca3"
            }
            for sub_name in ("all_323", "gr_gr_only", "gr_wh_only", "wh_wh_only", "non_temporal", "distant_from_hipp_gt25mm")
        },
        "p7b_n1_vs_n2_all323": {
            ep: {
                r["method"]: {
                    "fixed_thr_sens": round(float(r["fixed_thr_mean_sensitivity"]), 4),
                    "fixed_thr_spec": round(float(r["fixed_thr_mean_specificity"]), 4),
                    "auc": round(float(r["mean_discrimination_auc"]), 4),
                }
                for r in p7b_strat_rows
                if r["subset"] == "all_323" and r["endpoint"] == ep
            }
            for ep in ("n1_peak", "n2_peak", "integrated_pca3")
        },
    }
    (args.output / "ccep_stratification_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"stage": "ccep_stratification_done", "ok": report["ok"], "tissue_counts": dict(tissue_counts), "lobe_counts": dict(lobe_counts)}, indent=2), flush=True)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
