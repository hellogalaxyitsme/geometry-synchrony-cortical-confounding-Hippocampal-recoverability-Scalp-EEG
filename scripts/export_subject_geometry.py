#!/usr/bin/env python3
"""Export subject-specific hippocampal sheet and registered scalp montage arrays.

Builds the compact ``.npz`` geometry bundle consumed by ``scripts/plot_figures.py``
for Figs. 1a and 2 directly from a user's local HippUnfold, BEM and forward-model
derivatives, without redistributing any restricted or open-access subject anatomy
in the code repository.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mne
from mne.io.constants import FIFF
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from anatomical.hcp_forward import _load_gifti_surface
from anatomical.hippunfold import _entity_match, _load_metric
from anatomical.hippunfold_ensembles import (
    build_source_supports,
    oriented_intrinsic_coordinates,
    support_identifier,
)


def _read_registered_montage(path: Path) -> tuple[list[str], np.ndarray]:
    names: list[str] = []
    coords: list[list[float]] = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        names.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return names, np.asarray(coords, dtype=np.float64)


def export_geometry(
    subject: str,
    hippunfold_root: Path,
    bem_root: Path,
    forward_root: Path,
    legacy_root: Path,
    output_npz: Path,
    density: str = "8k",
) -> Path:
    bem_surfaces_path = bem_root / subject / "bem" / f"{subject}-ico4-bem.fif"
    hipp_meta_path = forward_root / subject / "hippunfold-hippocampal-source-metadata.npz"
    montage_tsv_path = legacy_root / subject / "registered-montage.tsv"

    for required in (bem_surfaces_path, hipp_meta_path, montage_tsv_path):
        if not required.is_file():
            raise FileNotFoundError(f"Required input not found: {required}")

    surfaces = mne.read_bem_surfaces(bem_surfaces_path, verbose=False)
    by_id = {int(surface["id"]): surface for surface in surfaces}
    outer_skin = by_id[int(FIFF.FIFFV_BEM_SURF_ID_HEAD)]

    ch_names, ch_xyz_m = _read_registered_montage(montage_tsv_path)
    meta = np.load(hipp_meta_path, allow_pickle=False)
    hipp_positions_m = np.asarray(meta["positions_m"], dtype=np.float64)
    hipp_areas_m2 = np.asarray(meta["area_weights_m2"], dtype=np.float64)
    hipp_hemi = np.asarray(meta["hemisphere_code"], dtype=np.int8)

    anterior, pd_coord, _ = oriented_intrinsic_coordinates(
        hipp_positions_m,
        meta["longitudinal_coordinate"],
        meta["proximal_distal_coordinate"],
        hipp_hemi,
        hipp_areas_m2,
        endpoint_decile=0.1,
        minimum_endpoint_separation_m=0.015,
    )
    supports, _ = build_source_supports(
        anterior,
        pd_coord,
        hipp_hemi,
        hipp_areas_m2,
        hemisphere_families=("left", "right", "bilateral"),
        focal_locations=("anterior", "middle", "posterior"),
        focal_extents=(0.05, 0.10, 0.25, 0.50),
        include_whole_extent=True,
    )

    arrays: dict[str, np.ndarray] = {
        "ch_names": np.asarray(ch_names, dtype="<U16"),
        "ch_xyz_m": ch_xyz_m,
        "scalp_rr_m": np.asarray(outer_skin["rr"], dtype=np.float64),
        "scalp_tris": np.asarray(outer_skin["tris"], dtype=np.int64),
        "hipp_positions_m": hipp_positions_m,
        "hipp_areas_m2": hipp_areas_m2,
        "hipp_anterior": anterior,
        "hipp_pd": pd_coord,
        "hipp_hemi": hipp_hemi,
    }
    if "directions" in meta.files:
        arrays["hipp_directions"] = np.asarray(meta["directions"], dtype=np.float64)

    n_sources = len(hipp_positions_m)
    for loc in ("anterior", "middle", "posterior"):
        for ext_pct in (5, 10, 25, 50):
            sid = support_identifier("bilateral", loc, ext_pct / 100.0)
            mask = np.zeros(n_sources, dtype=bool)
            mask[supports[sid].indices] = True
            arrays[f"mask_{loc}_{ext_pct}"] = mask

    surf_dir = hippunfold_root / f"sub-{subject}" / "surf"
    if not surf_dir.is_dir():
        surf_dir = hippunfold_root / subject / "surf"
    if not surf_dir.is_dir():
        raise FileNotFoundError(f"HippUnfold surf directory not found under {hippunfold_root}")

    for hemi in ("L", "R"):
        common = (f"hemi-{hemi}", f"den-{density}", "label-hipp")
        mid_path = _entity_match(surf_dir, "midthickness.surf.gii", common)
        inner_path = _entity_match(surf_dir, "inner.surf.gii", common)
        outer_path = _entity_match(surf_dir, "outer.surf.gii", common)
        verts, faces = _load_gifti_surface(mid_path)
        inner_verts, _ = _load_gifti_surface(inner_path)
        outer_verts, _ = _load_gifti_surface(outer_path)
        laminar_vec = outer_verts - inner_verts
        laminar_norm = np.linalg.norm(laminar_vec, axis=1, keepdims=True)
        laminar_dirs = laminar_vec / np.maximum(laminar_norm, 1e-12)
        ap_path = _entity_match(surf_dir, "coords.shape.gii", (*common, "desc-AP"))
        pd_path = _entity_match(surf_dir, "coords.shape.gii", (*common, "desc-PD"))
        raw_ap = _load_metric(ap_path, len(verts))
        raw_pd = _load_metric(pd_path, len(verts))
        ap_span = float(np.max(raw_ap) - np.min(raw_ap))
        pd_span = float(np.max(raw_pd) - np.min(raw_pd))
        ap01 = (raw_ap - float(np.min(raw_ap))) / max(ap_span, 1e-12)
        pd01 = (raw_pd - float(np.min(raw_pd))) / max(pd_span, 1e-12)
        if np.corrcoef(verts[:, 1], ap01)[0, 1] < 0.0:
            ap01 = 1.0 - ap01
        arrays[f"mesh_{hemi}_verts"] = np.asarray(verts, dtype=np.float64)
        arrays[f"mesh_{hemi}_faces"] = np.asarray(faces, dtype=np.int64)
        arrays[f"mesh_{hemi}_ap"] = np.asarray(ap01, dtype=np.float64)
        arrays[f"mesh_{hemi}_pd"] = np.asarray(pd01, dtype=np.float64)
        arrays[f"mesh_{hemi}_laminar_dirs"] = np.asarray(laminar_dirs, dtype=np.float64)

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_npz, **arrays)
    return output_npz


def build_parser() -> argparse.ArgumentParser:
    deriv = Path(os.environ.get("HIPP_DERIVATIVES_ROOT", "."))
    parser = argparse.ArgumentParser(
        description="Export subject-specific geometry bundle (.npz) for Figs. 1a and 2."
    )
    parser.add_argument("--subject", default="100610", help="HCP-YA 6-digit subject ID.")
    parser.add_argument(
        "--hippunfold-root",
        type=Path,
        default=deriv / "hippunfold_v2",
        help="Root directory of HippUnfold v2.0.0 subject outputs.",
    )
    parser.add_argument(
        "--bem-root",
        type=Path,
        default=deriv / "hcp_bem_v3_1",
        help="Root directory of subject BEM surfaces.",
    )
    parser.add_argument(
        "--forward-root",
        type=Path,
        default=deriv / "hcp_hippunfold_forward_v1_1",
        help="Root directory of HippUnfold laminar forward outputs.",
    )
    parser.add_argument(
        "--legacy-root",
        type=Path,
        default=deriv / "hcp_forward_population_v3_1_r2",
        help="Root directory of cortical forward and registered-montage outputs.",
    )
    parser.add_argument("--density", default="8k", help="HippUnfold surface density label.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .npz path (e.g., $HIPP_DERIVATIVES_ROOT/figures/geometry_100610.npz).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = export_geometry(
        subject=args.subject,
        hippunfold_root=args.hippunfold_root,
        bem_root=args.bem_root,
        forward_root=args.forward_root,
        legacy_root=args.legacy_root,
        output_npz=args.output,
        density=args.density,
    )
    print(f"Exported subject geometry bundle to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
