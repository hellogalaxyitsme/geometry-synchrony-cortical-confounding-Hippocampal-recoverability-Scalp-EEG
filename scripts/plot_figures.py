#!/usr/bin/env python3
"""Regenerate manuscript and Online Resource figures (Fig1-Fig6, FigS1-FigS5)
from pipeline outputs produced by REPRODUCIBILITY.md Stages 1-12.

All input and output paths are supplied via CLI flags (or $HIPP_DERIVATIVES_ROOT).
If --geometry-npz is omitted, all quantitative figures (Fig3-Fig6, FigS1-FigS5)
are generated and subject-anatomy mesh figures (Fig1, Fig2) are skipped cleanly.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]

COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "navy": "#1B365D",
    "black": "#222222",
    "grey": "#666666",
    "lightgrey": "#B8B8B8",
}

FULL_W = 6.85


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 9.4,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "lines.linewidth": 1.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.pad_inches": 0.04,
        }
    )


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(f"{letter}   {title}", loc="left", pad=6, fontweight="bold")


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=dpi)
    plt.close(fig)


def resolve_input(root: Path, *relative_candidates: str) -> Path:
    for rel in relative_candidates:
        candidate = root / rel
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(root / rel) for rel in relative_candidates)
    raise FileNotFoundError(f"Required pipeline output not found. Checked: {tried}")


def auc_binary(y: np.ndarray, score: np.ndarray) -> float:
    pos = score[y == 1]
    neg = score[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
        / (len(pos) * len(neg))
    )


def build_fig1_framework(geometry_npz: Path, out_dir: Path, dpi: int) -> None:
    geom = np.load(geometry_npz, allow_pickle=False)
    fig = plt.figure(figsize=(FULL_W, 4.05), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.28, 1.12, 1.10])

    ax3 = fig.add_subplot(gs[0, 0])
    cmap = mpl.colormaps["viridis"]
    used_laminar_dirs = True
    for hemi, xshift in [("L", -25.0), ("R", 25.0)]:
        v = np.asarray(geom[f"mesh_{hemi}_verts"], float)
        f = np.asarray(geom[f"mesh_{hemi}_faces"], int)
        ap = np.asarray(geom[f"mesh_{hemi}_ap"], float)
        centered = v - v.mean(axis=0, keepdims=True)
        _, _, basis = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ basis[:2].T
        proj[:, 0] += xshift
        face_values = np.nanmean(ap[f], axis=1)
        polys = PolyCollection(
            proj[f], array=face_values, cmap=cmap, edgecolors="none", linewidths=0
        )
        polys.set_clim(0, 1)
        ax3.add_collection(polys)
        laminar_key = f"mesh_{hemi}_laminar_dirs"
        if laminar_key in geom.files:
            vn = np.asarray(geom[laminar_key], float)
            vn = vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        else:
            used_laminar_dirs = False
            tris = v[f]
            fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            vn = np.zeros_like(v)
            for corner in range(3):
                np.add.at(vn, f[:, corner], fn)
            vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        ids = np.linspace(0, len(v) - 1, 20, dtype=int)
        n2 = vn[ids] @ basis[:2].T
        ax3.quiver(
            proj[ids, 0],
            proj[ids, 1],
            n2[:, 0],
            n2[:, 1],
            angles="xy",
            scale_units="xy",
            scale=0.082,
            color="#222222",
            width=0.0052,
            alpha=0.86,
        )
        ax3.text(
            xshift,
            float(np.max(proj[:, 1])) + 2.4,
            "Left" if hemi == "L" else "Right",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold",
            color="#222222",
        )
    ax3.autoscale_view()
    ax3.set_aspect("equal", adjustable="datalim")
    ax3.set_axis_off()
    ax3.set_title("a  Laminar source sheet", loc="left", fontweight="bold", pad=0)
    arrow_desc = (
        "arrows: inner-to-outer laminar direction"
        if used_laminar_dirs
        else "arrows: illustrative surface normals"
    )
    ax3.text(
        0.02,
        0.01,
        f"Reconstructed HCP-100610 CA/subiculum\ncolor: anterior\u2013posterior coordinate\n{arrow_desc}",
        transform=ax3.transAxes,
        fontsize=7.6,
    )

    ax = fig.add_subplot(gs[0, 1])
    ax.axis("off")
    ax.set_title("b  Inference targets", loc="left", fontweight="bold")
    boxes = [
        ("Expression", "Does a source create\na nonzero scalp field?", COLORS["blue"]),
        ("Detection", "Can hippocampal-associated\nactivity be detected?", COLORS["green"]),
        ("Attribution", "Can scalp data distinguish\nhippocampus from cortex?", COLORS["red"]),
    ]
    for y, (title, body, color) in zip([0.80, 0.51, 0.22], boxes):
        ax.add_patch(
            mpl.patches.FancyBboxPatch(
                (0.025, y - 0.115),
                0.95,
                0.225,
                boxstyle="round,pad=0.016",
                facecolor="white",
                edgecolor=color,
                linewidth=1.4,
            )
        )
        ax.text(0.065, y + 0.042, title, color=color, fontweight="bold", va="center", fontsize=8.5)
        ax.text(0.065, y - 0.038, body, va="center", fontsize=7.2)
    for y1, y2 in [(0.69, 0.62), (0.40, 0.33)]:
        ax.annotate(
            "",
            xy=(0.50, y2),
            xytext=(0.50, y1),
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.0),
        )

    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    ax.set_title("c  Evidence sets", loc="left", fontweight="bold")
    rows = [
        ("50 anatomies", "geometry, phase, montage, uncertainty"),
        ("14 patients", "working-memory EEG\u2013iEEG (8 ch)"),
        ("7 patients", "independent mesial-event EEG\u2013SEEG"),
        (
            "36 patients",
            "intracerebral stimulation comparison\n(323 sessions; 112 extra-mesial gray\u2013gray)",
        ),
    ]
    yy = 0.85
    for i, (head, body) in enumerate(rows):
        color = [COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["red"]][i]
        ax.scatter([0.07], [yy], s=50, color=color, clip_on=False)
        ax.text(0.15, yy + 0.028, head, fontweight="bold", va="center")
        ax.text(0.15, yy - 0.042, body, fontsize=7.2, va="center")
        if i < len(rows) - 1:
            ax.plot([0.07, 0.07], [yy - 0.075, yy - 0.185], color="#BBBBBB", lw=1.0)
        yy -= 0.22
    ax.text(
        0.02,
        0.01,
        "Inference is strongest where simulation,\nheld-out target data and controls agree.",
        fontsize=7.1,
        fontstyle="italic",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save_figure(fig, out_dir, "Fig1", dpi)


def build_fig2_geometry_setup(
    geometry_npz: Path, montage_config: Path, out_dir: Path, dpi: int
) -> None:
    geom = np.load(geometry_npz, allow_pickle=False)
    mcfg = json.loads(montage_config.read_text(encoding="utf-8"))
    montages = mcfg["montages"]
    ch_names = [str(x) for x in geom["ch_names"]]
    xyz_mm = np.asarray(geom["ch_xyz_m"], float) * 1000.0
    scalp_mm = np.asarray(geom["scalp_rr_m"], float) * 1000.0
    hipp_pos = np.asarray(geom["hipp_positions_m"], float) * 1000.0
    hipp_hemi = np.asarray(geom["hipp_hemi"], int)

    c64 = set(montages["conventional64_channels"])
    cinf = set(montages["inferior_addition_channels"])
    is_64 = np.array([name in c64 for name in ch_names])
    is_inf = np.array([name in cinf for name in ch_names])
    is_other = ~(is_64 | is_inf)

    fig = plt.figure(figsize=(FULL_W, 5.45), constrained_layout=True)
    outer = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.32], hspace=0.14)

    top = outer[0].subgridspec(1, 2, wspace=0.18)
    for idx, (view_title, x_ax, y_ax, xlabel, ylabel) in enumerate(
        [
            (
                "a   Right lateral (339 electrodes)",
                1,
                2,
                "Anterior\u2013posterior (mm)",
                "Inferior\u2013superior (mm)",
            ),
            (
                "b   Superior (339 electrodes)",
                0,
                1,
                "Left\u2013right (mm)",
                "Anterior\u2013posterior (mm)",
            ),
        ]
    ):
        ax = fig.add_subplot(top[0, idx])
        ax.scatter(
            scalp_mm[:, x_ax],
            scalp_mm[:, y_ax],
            s=1.4,
            color="#C6C6C6",
            alpha=0.65,
            rasterized=True,
        )
        ax.scatter(
            hipp_pos[:, x_ax],
            hipp_pos[:, y_ax],
            s=2.6,
            color=COLORS["purple"],
            alpha=0.45,
        )
        ax.scatter(
            xyz_mm[is_other, x_ax],
            xyz_mm[is_other, y_ax],
            s=9,
            color="#555555",
            alpha=0.80,
            marker=".",
        )
        ax.scatter(
            xyz_mm[is_64, x_ax],
            xyz_mm[is_64, y_ax],
            s=15,
            color=COLORS["blue"],
            marker="o",
            edgecolors="white",
            linewidths=0.35,
        )
        ax.scatter(
            xyz_mm[is_inf, x_ax],
            xyz_mm[is_inf, y_ax],
            s=26,
            color=COLORS["red"],
            marker="D",
            edgecolors="white",
            linewidths=0.45,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(view_title, loc="left", pad=5, fontweight="bold")
        if idx == 0:
            ax.set_xlim(-120, 125)
            ax.set_ylim(-102, 88)
            ax.text(0.03, 0.93, "S", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color="#333333")
            ax.text(0.03, 0.04, "I", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color="#333333")
            ax.text(0.92, 0.04, "A", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color="#333333")
            ax.text(0.14, 0.04, "P", transform=ax.transAxes, fontsize=8.0, fontweight="bold", color="#333333")
        else:
            ax.set_xlim(-110, 110)
            ax.set_ylim(-122, 125)
            ax.text(0.03, 0.50, "L", transform=ax.transAxes, ha="left", va="center", fontsize=8.0, fontweight="bold", color="#333333")
            ax.text(0.97, 0.50, "R", transform=ax.transAxes, ha="right", va="center", fontsize=8.0, fontweight="bold", color="#333333")
            ax.text(0.50, 0.96, "A", transform=ax.transAxes, ha="center", va="top", fontsize=8.0, fontweight="bold", color="#333333")
            ax.text(0.50, 0.03, "P", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#333333")

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                ls="none",
                ms=5.0,
                mfc=COLORS["purple"],
                mec="none",
                alpha=0.65,
                label="Hippocampus (CA/subiculum)",
            ),
            Line2D(
                [0],
                [0],
                marker=".",
                ls="none",
                ms=6.0,
                mfc="#888888",
                mec="#888888",
                label="Remaining 10\u201305 (259)",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                ls="none",
                ms=5.0,
                mfc=COLORS["blue"],
                mec="white",
                label="Conventional 64",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                ls="none",
                ms=5.2,
                mfc=COLORS["red"],
                mec="white",
                label="+16 inferior/basal & mastoid",
            ),
        ],
        loc="outside upper center",
        ncol=2,
        frameon=False,
        fontsize=7.6,
        columnspacing=1.4,
        handletextpad=0.4,
    )

    bot = outer[1].subgridspec(3, 4, wspace=0.06, hspace=0.14)
    lh_idx = np.flatnonzero(hipp_hemi == -1)
    lh_xyz = hipp_pos[lh_idx]
    px = lh_xyz[:, 1]
    py = lh_xyz[:, 2]
    locs = [("anterior", "Anterior"), ("middle", "Mid-body"), ("posterior", "Posterior")]
    exts = [5, 10, 25, 50]
    loc_colors = {
        "anterior": COLORS["blue"],
        "middle": COLORS["green"],
        "posterior": COLORS["red"],
    }

    for r_i, (loc_key, loc_label) in enumerate(locs):
        for c_i, ext in enumerate(exts):
            ax = fig.add_subplot(bot[r_i, c_i])
            mask = np.asarray(geom[f"mask_{loc_key}_{ext}"], bool)[lh_idx]
            ax.scatter(
                px[~mask], py[~mask], s=4.5, color="#DCDCDC", edgecolors="none", rasterized=True
            )
            ax.scatter(
                px[mask],
                py[mask],
                s=6.5,
                color=loc_colors[loc_key],
                edgecolors="none",
                rasterized=True,
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r_i == 0:
                title_prefix = "c   " if c_i == 0 else ""
                ax.set_title(
                    f"{title_prefix}{ext}% active area",
                    fontsize=8.2,
                    fontweight="bold",
                    loc="left" if c_i == 0 else "center",
                    pad=4,
                )
            if c_i == 0:
                ax.set_ylabel(
                    loc_label, fontsize=8.0, fontweight="bold", rotation=90, labelpad=4
                )
            if r_i == 2 and c_i == 1:
                ax.set_xlabel(
                    "Posterior \u2192 Anterior (left CA/subiculum sheet, Sagittal Y\u2013Z)",
                    fontsize=7.6,
                    labelpad=3,
                )

    save_figure(fig, out_dir, "Fig2", dpi)


def build_fig3_geometry_decomposition(root: Path, out_dir: Path, dpi: int) -> None:
    det = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/eq2_decomposition/eq2_decomposition_deterministic_population.csv",
            "eq2_decomposition_deterministic_population.csv",
        )
    )
    patch = pd.read_csv(
        resolve_input(
            root,
            "hcp_hippunfold_ensembles_v1_1/summary/source_ensembles_patch_coherence_population_v1_1.csv",
            "priority2_patch_coherence_population_v1_1.csv",
        )
    )
    rand = pd.read_csv(
        resolve_input(
            root,
            "hcp_hippunfold_ensembles_v1_1/summary/source_ensembles_random_phase_population_v1_1.csv",
            "priority2_random_phase_population_v1_1.csv",
        )
    )
    fig = plt.figure(figsize=(FULL_W, 5.25), constrained_layout=True)
    outer = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.0, 1.0])

    gs_a = outer[0, 0].subgridspec(2, 1, height_ratios=[1.0, 2.0], hspace=0.10)
    ax_top = fig.add_subplot(gs_a[0, 0])
    ax_bot = fig.add_subplot(gs_a[1, 0], sharex=ax_top)

    q = (
        det[
            (det.location == "whole")
            & (det.target_extent == 1.0)
            & (det.regime == "zero_phase")
        ]
        .set_index("hemisphere")
        .loc[["left", "right", "bilateral"]]
    )
    x = np.arange(3)
    w = 0.25
    for offset, col_prefix, label, color, hatch in [
        (-w, "R_E", "Retained $R_E$", COLORS["blue"], ""),
        (0.0, "C_E", "Directional ret. $C_E$", COLORS["sky"], "//"),
        (w, "H_E", "Gain-het. ret. $H_E$", COLORS["orange"], ""),
    ]:
        med = 100.0 * q[f"{col_prefix}__median"].to_numpy(float)
        lo = 100.0 * q[f"{col_prefix}__ci95_low"].to_numpy(float)
        hi = 100.0 * q[f"{col_prefix}__ci95_high"].to_numpy(float)
        for ax_sub in (ax_top, ax_bot):
            ax_sub.bar(
                x + offset,
                med,
                width=w,
                color=color,
                hatch=hatch,
                edgecolor="#333333",
                linewidth=0.4,
                label=label if ax_sub is ax_top else None,
            )
            ax_sub.errorbar(
                x + offset,
                med,
                yerr=[med - lo, hi - med],
                fmt="none",
                color="black",
                capsize=2,
                lw=0.8,
            )

    ax_top.set_ylim(95.0, 101.8)
    ax_top.set_yticks([96, 100])
    ax_bot.set_ylim(0.0, 9.2)
    ax_bot.set_yticks([0, 2, 4, 6, 8])
    ax_top.spines["bottom"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_bot.set_xticks(x, ["Left", "Right", "Bilateral"])
    ax_bot.set_ylabel("Ratio (%)", y=0.72)

    d = 0.015
    kwargs = dict(transform=ax_top.transAxes, color="black", clip_on=False, lw=0.8)
    ax_top.plot((-d, +d), (-d * 2.2, +d * 2.2), **kwargs)
    kwargs.update(transform=ax_bot.transAxes)
    ax_bot.plot((-d, +d), (1 - d * 1.1, 1 + d * 1.1), **kwargs)

    ax_bot.text(
        2 - w, 4.5, "4.0%", ha="center", va="bottom", fontsize=7.0, color=COLORS["blue"], fontweight="bold"
    )
    ax_bot.text(0 - w, 7.9, "6.6%", ha="center", va="bottom", fontsize=7.0, color=COLORS["blue"])
    ax_top.text(
        2 + w, 98.7, "98.1%", ha="center", va="bottom", fontsize=7.0, color="#9A6700", fontweight="bold"
    )
    ax_top.legend(
        frameon=False,
        loc="upper left",
        ncol=3,
        bbox_to_anchor=(-0.02, 1.38),
        fontsize=6.9,
        columnspacing=0.6,
        handlelength=1.1,
        handletextpad=0.3,
    )
    ax_top.set_title("a   Cancellation vs. gain heterogeneity", loc="left", pad=18, fontweight="bold")

    ax = fig.add_subplot(outer[0, 1])
    q = det[
        (det.location == "whole")
        & (det.target_extent == 1.0)
        & (det.hemisphere == "bilateral")
    ].sort_values("wave_cycles")
    xv = q.wave_cycles.to_numpy(float)
    for col_prefix, label, color, marker, ls in [
        ("R_E", "Retained power $R_E$", COLORS["blue"], "o", "-"),
        ("C_E", "Directional/phase ret. $C_E$", COLORS["red"], "s", "--"),
    ]:
        y = 100.0 * q[f"{col_prefix}__median"].to_numpy(float)
        lo = 100.0 * q[f"{col_prefix}__ci95_low"].to_numpy(float)
        hi = 100.0 * q[f"{col_prefix}__ci95_high"].to_numpy(float)
        ax.plot(xv, y, marker=marker, ls=ls, color=color, label=label, ms=4.2)
        ax.fill_between(xv, lo, hi, color=color, alpha=0.14, linewidth=0)
    ax.set_xlabel("Longitudinal phase cycles")
    ax.set_ylabel("Ratio (%)")
    ax.set_xticks(xv)
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)
    panel_title(ax, "b", "Synchrony is non-monotonic")

    ax = fig.add_subplot(outer[1, 0])
    q = det[
        (det.hemisphere == "bilateral")
        & (det.regime == "zero_phase")
        & (det.location.isin(["anterior", "middle", "posterior"]))
    ]
    piv = q.pivot(index="location", columns="target_extent", values="R_E__median").loc[
        ["anterior", "middle", "posterior"], [0.05, 0.10, 0.25, 0.50]
    ]
    im = ax.imshow(100.0 * piv.to_numpy(), cmap="viridis", aspect="auto", vmin=0, vmax=70)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = 100.0 * piv.iloc[i, j]
            ax.text(
                j,
                i,
                f"{val:.1f}",
                ha="center",
                va="center",
                color="white" if val < 45 else "black",
                fontsize=7.2,
            )
    ax.set_xticks(range(4), ["5", "10", "25", "50"])
    ax.set_yticks(range(3), ["Anterior", "Mid-body", "Posterior"])
    ax.set_xlabel("Active extent (%)")
    ax.set_ylabel("Location")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Within-support $R_E$ (%)")
    panel_title(ax, "c", "Focal extent and location")

    ax = fig.add_subplot(outer[1, 1])
    p = patch[
        (patch.hemisphere == "bilateral")
        & (patch.location == "whole")
        & (patch.target_extent == 1.0)
    ].sort_values("intrinsic_bin_width")
    r = rand[
        (rand.hemisphere == "bilateral")
        & (rand.location == "whole")
        & (rand.target_extent == 1.0)
    ].sort_values("intrinsic_correlation_length")
    for frame, key, color, marker, ls, label in [
        (p, "intrinsic_bin_width", COLORS["green"], "o", "-", "Coherent patches"),
        (r, "intrinsic_correlation_length", COLORS["orange"], "s", "--", "Correlated random phase"),
    ]:
        xv = frame[key].to_numpy(float)
        y = 100.0 * frame["support_normalized_retained_power_ratio__median"].to_numpy(float)
        lo = 100.0 * frame[
            "support_normalized_retained_power_ratio__bootstrap_median_ci95_low"
        ].to_numpy(float)
        hi = 100.0 * frame[
            "support_normalized_retained_power_ratio__bootstrap_median_ci95_high"
        ].to_numpy(float)
        ax.plot(xv, y, marker=marker, ls=ls, color=color, label=label, ms=4.2)
        ax.fill_between(xv, lo, hi, color=color, alpha=0.16, linewidth=0)
    ax.set_xscale("log")
    ax.set_xlabel("Intrinsic coherence scale")
    ax.set_ylabel("Retained power $R_E$ (%)")
    ax.legend(frameon=False, fontsize=7.0, loc="upper left")
    panel_title(ax, "d", "Coherence length")
    save_figure(fig, out_dir, "Fig3", dpi)


def build_fig4_confounding(root: Path, out_dir: Path, dpi: int) -> None:
    sens = pd.read_csv(
        resolve_input(
            root,
            "priority5_cortical_restriction_v1_2/summary/population_sensitivity_overview.csv",
            "priority5_full_population_sensitivity_overview_v1_2.csv",
        )
    )
    false = pd.read_csv(
        resolve_input(
            root,
            "priority5_cortical_restriction_v1_2/summary/population_false_attribution.csv",
            "priority5_full_population_false_attribution_v1_2.csv",
        )
    )
    ctrl = pd.read_csv(
        resolve_input(
            root,
            "priority6_ccepcoreg_v1_1/full/summary/population_summary.csv",
            "priority6_full_population_summary_v1_1.csv",
        )
    )
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 3.45), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.10)

    restrictions = ["unrestricted", "covariance", "smooth", "support", "sparse_k4", "spatiotemporal"]
    labels = ["Unrestricted", "Covariance", "Smooth", "Support", "Sparse (k=4)", "Spatiotemp."]
    colors = ["#AAAAAA", COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["red"], COLORS["purple"]]

    ax = axs[0]
    for montage, marker, ls, color, label in [
        ("clinical8", "o", "--", COLORS["orange"], "8 sensors"),
        ("full339", "s", "-", COLORS["blue"], "339 sensors"),
    ]:
        q = sens[sens.montage == montage].set_index("restriction").reindex(restrictions)
        ax.plot(range(len(q)), 100.0 * q["median"], marker=marker, ls=ls, color=color, label=label, ms=4.5)
    ax.plot([0], [0], marker="o", ms=5.5, mfc="white", mec="#444444", ls="none", zorder=6)
    ax.set_yscale("symlog", linthresh=1e-5)
    ax.set_xticks(range(6), labels, rotation=48, ha="right")
    ax.set_ylabel("Residual hippocampal power $S_R$ (%)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.99), borderaxespad=0.0)
    panel_title(ax, "a", "Restriction residual")

    ax = axs[1]
    static_q = false[
        (false.montage == "full339") & (false.probe_family == "dense_covariance")
    ].set_index("restriction")
    st_val = float(
        false[
            (false.montage == "full339")
            & (false.restriction == "spatiotemporal")
            & (false.probe_family == "empirical_temporal")
        ]["subject_median_false_attribution"].iloc[0]
    )
    y_vals = [
        0.0,
        100.0 * float(static_q.loc["covariance", "subject_median_false_attribution"]),
        100.0 * float(static_q.loc["smooth", "subject_median_false_attribution"]),
        100.0 * float(static_q.loc["support", "subject_median_false_attribution"]),
        100.0 * float(static_q.loc["sparse_k4", "subject_median_false_attribution"]),
        100.0 * st_val,
    ]
    bars = ax.bar(range(6), y_vals, color=colors, edgecolor="#333333", linewidth=0.4)
    bars[5].set_hatch("//")
    ax.set_xticks(range(6), labels, rotation=48, ha="right")
    ax.set_ylabel("Median false attribution $F_R$ (%)")
    ax.text(
        5, y_vals[5] + 0.018, "ST", ha="center", va="bottom", fontsize=7.0, color=COLORS["purple"], fontweight="bold"
    )
    panel_title(ax, "b", "Synthetic false attr.")

    ax = axs[2]
    q = (
        ctrl[ctrl.endpoint == "integrated_pca3"]
        .set_index("restriction")
        .reindex(["unrestricted", "empirical_covariance", "smooth", "support", "sparse_k4"])
    )
    lab = ["Unrestricted", "Covariance", "Smooth", "Support", "Sparse (k=4)", "Spatiotemp."]
    x5 = np.arange(5)
    x6 = np.arange(6)
    ax.bar(
        x5,
        100.0 * q.patient_equal_response_minus_baseline_conditional,
        width=0.58,
        color=COLORS["blue"],
        edgecolor="#333333",
        linewidth=0.4,
    )
    ax.text(5, 0.8, "N/A", ha="center", va="bottom", fontsize=7.0, color="#555555", fontstyle="italic")
    ax.set_xticks(x6, lab, rotation=48, ha="right")
    ax.set_xlim(-0.6, 5.6)
    ax.set_ylabel("Response \u2212 baseline\n(percentage points)", fontsize=8.2, color=COLORS["blue"])
    ax.tick_params(axis="y", colors=COLORS["blue"])
    ax.axhline(0, color="#888888", lw=0.8)
    ax2 = ax.twinx()
    ax2.plot(
        x5,
        100.0 * q.patient_equal_false_fire_fraction_median,
        marker="s",
        ls="--",
        color=COLORS["red"],
        ms=4.5,
    )
    ax2.set_ylim(-3, 106)
    ax2.set_ylabel(
        "Control-positive fraction at\n0.10 threshold (%)", fontsize=8.2, color=COLORS["red"]
    )
    ax2.tick_params(axis="y", colors=COLORS["red"])
    ax2.spines["right"].set_visible(True)
    panel_title(ax, "c", "Stimulation control")
    save_figure(fig, out_dir, "Fig4", dpi)


def build_fig5_empirical(root: Path, out_dir: Path, dpi: int) -> None:
    p7 = pd.read_csv(
        resolve_input(
            root,
            "priority7_method_benchmark_v1/full/patient_metrics.csv",
            "priority7_full_patient_metrics_v1.csv",
        )
    )
    ias_ds = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/ias_benchmark/ias_ds004752_patient_aucs.csv",
            "ias_ds004752_patient_aucs.csv",
        )
    )
    p4 = pd.read_csv(
        resolve_input(
            root,
            "ds004752_priority4_v1/full/prospective_late_heldout_scores.csv",
            "priority4_prospective_late_heldout_scores.csv",
        )
    )
    network = pd.read_csv(
        resolve_input(
            root,
            "priority10_external_validation_v1/full/results/network_metrics.csv",
            "priority10_external_validation_v1/results/network_metrics.csv",
            "priority10_network_metrics.csv",
        )
    )
    geom = pd.read_csv(
        resolve_input(
            root,
            "manuscript_closure_v1/empirical_geometry_association_intervals_v1.csv",
            "empirical_geometry_association_intervals_v1.csv",
        )
    )

    fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 5.15), constrained_layout=True)

    ax = axs[0, 0]
    p7_merged = p7.merge(ias_ds[["patient", "ias_depth_balanced_auc"]], on="patient")
    specs = [
        ("best_channel_auc", "Theta-power ch.", COLORS["grey"]),
        ("fastica_bss_auc", "FastICA", COLORS["blue"]),
        ("minimum_norm_auc", "MNE", COLORS["orange"]),
        ("eloreta_type_auc", "eLORETA-type", COLORS["purple"]),
        ("lcmv_auc", "LCMV", COLORS["green"]),
        ("sparse_l1_auc", "Sparse L1", COLORS["red"]),
        ("hierarchical_sparse_group_auc", "Hier. sparse", COLORS["sky"]),
        ("ias_depth_balanced_auc", "IAS (depth-bal.)", COLORS["navy"]),
    ]
    rng = np.random.default_rng(7)
    for i, (col, _, color) in enumerate(specs):
        vals = p7_merged[col].to_numpy(float)
        ax.scatter(
            i + rng.normal(0, 0.05, len(vals)), vals, s=11, alpha=0.5, color=color, edgecolors="none"
        )
        ax.plot([i - 0.24, i + 0.24], [np.mean(vals)] * 2, color=color, lw=2.2)
    ax.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(range(len(specs)), [s[1] for s in specs], rotation=48, ha="right")
    ax.set_ylim(0.0, 0.90)
    ax.set_ylabel("Held-out patient AUC")
    panel_title(ax, "a", "ds004752 method comparison (8 ch)")

    ax = axs[0, 1]
    vals = []
    for patient, g in p4.groupby("patient"):
        vals.append(
            (
                patient,
                auc_binary(g.label.to_numpy(int), g.heldout_lda_score.to_numpy(float)),
                auc_binary(g.label.to_numpy(int), g.heldout_best_channel_score.to_numpy(float)),
            )
        )
    x = np.arange(len(vals))
    lda = np.array([v[1] for v in vals])
    best = np.array([v[2] for v in vals])
    ax.plot(x, best, "o", ms=3.8, color=COLORS["grey"], label="Nested theta/broadband ch.")
    ax.plot(x, lda, "s", ms=3.8, color=COLORS["blue"], label="Shrinkage LDA")
    for i in x:
        ax.plot([i, i], [best[i], lda[i]], color="#CCCCCC", lw=0.75, zorder=0)
    ax.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(x, [f"P{i+1}" for i in x], rotation=45, ha="right", fontsize=7.0)
    ax.set_xlabel("Held-out patient")
    ax.set_ylabel("Early/middle-to-late AUC")
    ax.set_ylim(0.20, 0.90)
    ax.legend(frameon=False, loc="lower left", fontsize=7.2)
    panel_title(ax, "b", "Temporal block transfer")

    ax = axs[1, 0]
    patient_df = network.groupby("patient", as_index=True)[
        ["matched_filter_auc", "best_channel_auc", "fastica_bss_auc"]
    ].mean()
    for (key, lab, color, marker, ls, lw), xoff in zip(
        [
            ("matched_filter_auc", "Matched filter", COLORS["green"], "o", "-", 1.6),
            ("best_channel_auc", "Best scalp ch.", COLORS["grey"], "s", "--", 1.4),
            ("fastica_bss_auc", "FastICA", COLORS["blue"], "^", "-.", 1.4),
        ],
        [-0.14, 0.0, 0.14],
    ):
        pvals = patient_df[key].to_numpy(float)
        xs = np.arange(len(patient_df)) + xoff
        ax.plot(xs, pvals, marker=marker, ls="none", ms=4.6, color=color, markeredgecolor="white", markeredgewidth=0.4, label=lab)
        ax.hlines(float(np.mean(pvals)), -0.4, len(patient_df) - 0.6, color=color, lw=lw, ls=ls)
    ax.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(np.arange(len(patient_df)), [f"P{i+1}" for i in range(len(patient_df))])
    ax.set_xlim(-0.6, len(patient_df) - 0.4)
    ax.set_ylim(0.45, 0.88)
    ax.set_xlabel("Patient (within-network split)")
    ax.set_ylabel("Held-out AUC")
    ax.legend(frameon=False, fontsize=7.0, ncol=2, loc="upper left", columnspacing=0.8, handletextpad=0.3)
    panel_title(ax, "c", "Independent mesial events")

    ax = axs[1, 1]
    labels = ["ds004752 5%", "ds004752 10%", "ds004752 25%*", "ds004752 50%", "Mesial coherent*", "Mesial wave"]
    y = np.arange(len(geom))[::-1]
    rho = geom.spearman_rho.to_numpy(float)
    lo = geom.patient_bootstrap_ci95_low.to_numpy(float)
    hi = geom.patient_bootstrap_ci95_high.to_numpy(float)
    ax.errorbar(
        rho, y, xerr=[rho - lo, hi - rho], fmt="o", color=COLORS["blue"], ecolor="#777777", capsize=2.2, ms=4.5
    )
    ax.axvline(0, color="#888888", ls=":", lw=1.0)
    ax.set_yticks(y, labels)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Patient-level Spearman $\\rho$ (95% CI)")
    panel_title(ax, "d", "Template-based associations")
    save_figure(fig, out_dir, "Fig5", dpi)


def build_fig6_benchmark(root: Path, out_dir: Path, dpi: int) -> None:
    c_fastica = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/fastica_ablation/fastica_tradeoff_curves.csv",
            "fastica_tradeoff_curves.csv",
        )
    )
    c_ias = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/ias_benchmark/ias_extended_tradeoff_curves.csv",
            "ias_extended_tradeoff_curves.csv",
        )
    )
    curves = pd.concat([c_fastica, c_ias], ignore_index=True)

    sub_df = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/ias_benchmark/all_methods_extra_mesial_subsets.csv",
            "all_methods_extra_mesial_subsets.csv",
        )
    )
    all323 = sub_df[(sub_df.subset == "all_323") & (sub_df.endpoint == "integrated_pca3")].set_index("method")
    gr112 = sub_df[
        (sub_df.subset == "gr_gr_extra_mesial_112") & (sub_df.endpoint == "integrated_pca3")
    ].set_index("method")
    contr_ias = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/ias_benchmark/ias_paired_contrasts.csv",
            "ias_paired_contrasts.csv",
        )
    )
    contr_ica = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/fastica_ablation/fastica_paired_contrasts.csv",
            "fastica_paired_contrasts.csv",
        )
    )

    method_specs = [
        ("sparse_l1", "Sparse L1", COLORS["red"], "-", "o"),
        ("ias_depth_balanced_iso", "IAS (depth-bal.)", COLORS["navy"], "--", "D"),
        ("lcmv", "LCMV", COLORS["green"], "-.", "s"),
        ("hierarchical_sparse_group", "Hier. sparse", COLORS["sky"], "-", "^"),
        ("fastica_baseline_k7_blind_contrast", "FastICA base. K=7 (blind)", COLORS["blue"], "--", "v"),
        ("eloreta_type", "eLORETA-type", COLORS["purple"], ":", "P"),
        ("minimum_norm", "MNE", COLORS["orange"], "-.", "X"),
        ("best_channel_phys_blind", "Blind physical ch.", COLORS["grey"], ":", "*"),
        ("fastica_bss", "FastICA (inj.-informed)", "#333333", (0, (2, 1.5)), "h"),
    ]
    curve_key_map = {"fastica_bss": "fastica_oracle_repro"}

    fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 5.45), constrained_layout=True)

    ax = axs[0, 0]
    for m, _, col, ls, mk in method_specs:
        ck = curve_key_map.get(m, m)
        q = curves[(curves.endpoint == "integrated_pca3") & (curves.method == ck)].sort_values(
            "heldout_patient_equal_sensitivity"
        )
        lw = 1.2 if m == "fastica_bss" else 1.55
        ax.plot(
            q.heldout_patient_equal_sensitivity,
            q.heldout_patient_equal_cortical_specificity,
            color=col,
            ls=ls,
            lw=lw,
            marker=mk,
            markevery=10,
            ms=3.6,
            alpha=0.85 if m == "fastica_bss" else 0.96,
        )
    ax.set_xlabel("Hippocampal injection sensitivity")
    ax.set_ylabel("Stimulation-control specificity")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    panel_title(ax, "a", "Held-out sensitivity\u2013specificity curves")

    ax = axs[0, 1]
    # Horizontal specificity dot-and-95%-CI plot at the 0.80 training sensitivity target (eliminates marker overlap)
    y_b = np.arange(len(method_specs))[::-1]
    b_labels = []
    for idx, (m, lab, col, _, mk) in enumerate(method_specs):
        row = all323.loc[m]
        sp = float(row["mean_specificity"])
        lo_sp = float(row["spec_ci95_low"])
        hi_sp = float(row["spec_ci95_high"])
        sens_v = float(row["mean_sensitivity"])
        is_inf_ref = m == "fastica_bss"
        ax.errorbar(
            sp,
            y_b[idx],
            xerr=[[max(0.0, sp - lo_sp)], [max(0.0, hi_sp - sp)]],
            fmt=mk,
            mfc="white" if is_inf_ref else col,
            mec=col,
            color=col,
            capsize=2.0,
            lw=1.1,
            ms=4.6,
            zorder=4,
        )
        short_lab = lab.replace("FastICA base. K=7 (blind)", "FastICA base. K=7").replace("FastICA (inj.-informed)", "FastICA (inj.-inf. ref.)")
        b_labels.append(f"{short_lab} ({sens_v:.3f})")
    ax.axhline(0.5, color="#888888", ls="--", lw=0.8)
    ax.set_yticks(y_b, b_labels, fontsize=7.6)
    ax.set_xlim(0.0, 1.03)
    ax.set_xlabel("Stimulation specificity (95% CI)")
    panel_title(ax, "b", "Specificity at 0.80 target")

    ax = axs[1, 0]
    x = np.arange(len(method_specs))
    w = 0.38
    m_all = [float(all323.loc[m, "mean_auc"]) for m, *_ in method_specs]
    lo_all = [float(all323.loc[m, "auc_ci95_low"]) for m, *_ in method_specs]
    hi_all = [float(all323.loc[m, "auc_ci95_high"]) for m, *_ in method_specs]
    m_gr = [float(gr112.loc[m, "mean_auc"]) for m, *_ in method_specs]
    lo_gr = [float(gr112.loc[m, "auc_ci95_low"]) for m, *_ in method_specs]
    hi_gr = [float(gr112.loc[m, "auc_ci95_high"]) for m, *_ in method_specs]

    cols = [c for _, _, c, _, _ in method_specs]
    ax.bar(x - w / 2, m_all, width=w, color=cols, edgecolor="#333333", linewidth=0.4, label="All 323 sessions")
    ax.errorbar(
        x - w / 2,
        m_all,
        yerr=[np.array(m_all) - np.array(lo_all), np.array(hi_all) - np.array(m_all)],
        fmt="none",
        color="black",
        capsize=1.6,
        lw=0.7,
    )
    ax.bar(
        x + w / 2,
        m_gr,
        width=w,
        color=cols,
        alpha=0.55,
        hatch="///",
        edgecolor="#333333",
        linewidth=0.4,
        label="Extra-mesial gray\u2013gray (112)",
    )
    ax.errorbar(
        x + w / 2,
        m_gr,
        yerr=[np.array(m_gr) - np.array(lo_gr), np.array(hi_gr) - np.array(m_gr)],
        fmt="none",
        color="#333333",
        capsize=1.6,
        lw=0.7,
    )
    ax.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(x, [lab for _, lab, *_ in method_specs], rotation=48, ha="right", fontsize=7.6)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Discrimination AUC")
    ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=6.9, handlelength=1.1, handletextpad=0.35)
    panel_title(ax, "c", "Pooled vs. extra-mesial gray\u2013gray")

    ax = axs[1, 1]
    selected_contrasts = [
        (contr_ias, "sparse_l1", "fastica_baseline_k7_blind_contrast", "auc_advantage", "Sparse L1 vs. base. K=7 ICA (AUC)"),
        (contr_ias, "sparse_l1", "fastica_baseline_k7_blind_contrast", "specificity_advantage", "Sparse L1 vs. base. K=7 ICA (spec.)"),
        (contr_ias, "ias_depth_balanced_iso", "fastica_baseline_k7_blind_contrast", "auc_advantage", "IAS vs. base. K=7 ICA (AUC)"),
        (contr_ias, "ias_depth_balanced_iso", "eloreta_type", "auc_advantage", "IAS vs. eLORETA-type (AUC)"),
        (contr_ias, "ias_depth_balanced_iso", "sparse_l1", "auc_advantage", "IAS vs. Sparse L1 (AUC)"),
        (contr_ica, "fastica_oracle_repro", "fastica_session_blind_ratio", "auc_advantage", "Inj.-inf. vs. sess.-blind ICA (AUC)"),
    ]
    y_pos = np.arange(len(selected_contrasts))[::-1]
    ylabels = []
    for idx, (df_src, ma, mb, met, text_lab) in enumerate(selected_contrasts):
        row = df_src[(df_src.method_a == ma) & (df_src.method_b == mb) & (df_src.metric == met)].iloc[0]
        eff = float(row["mean_diff"])
        lo = float(row["ci95_low"])
        hi = float(row["ci95_high"])
        sig = bool(int(row["reject_0p05"]))
        ax.errorbar(
            eff,
            y_pos[idx],
            xerr=[[eff - lo], [hi - eff]],
            fmt="s" if sig else "o",
            mfc=COLORS["blue"] if sig else "white",
            mec=COLORS["blue"] if sig else "#777777",
            color=COLORS["blue"] if sig else "#777777",
            capsize=2.0,
            lw=1.1,
            ms=4.5,
        )
        ylabels.append(text_lab)
    ax.axvline(0, color="#888888", ls=":", lw=1.0)
    ax.set_yticks(y_pos, ylabels, fontsize=7.6)
    ax.set_ylim(-2.15, 5.55)
    ax.set_xlabel("Mean paired advantage (95% CI)")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="s", ls="none", mfc=COLORS["blue"], mec=COLORS["blue"], ms=4.5, label="Holm-adj. $p < 0.05$"),
            Line2D([0], [0], marker="o", ls="none", mfc="white", mec="#777777", ms=4.5, label="Holm-adj. $p \\geq 0.05$"),
        ],
        frameon=False,
        fontsize=7.3,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.01),
        ncol=1,
        handletextpad=0.3,
        labelspacing=0.25,
    )
    panel_title(ax, "d", "Patient-paired contrasts")

    shared_handles = [
        Line2D(
            [0],
            [0],
            color=col,
            lw=1.5,
            ls=ls,
            marker=mk,
            ms=4.0,
            mfc="white" if m == "fastica_bss" else col,
            label=lab,
        )
        for m, lab, col, ls, mk in method_specs
    ]
    fig.legend(
        handles=shared_handles,
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=7.0,
        title="Method (panels a\u2013c)",
        title_fontsize=7.2,
    )
    save_figure(fig, out_dir, "Fig6", dpi)


def build_figS1(root: Path, out_dir: Path, dpi: int) -> None:
    ori = pd.read_csv(
        resolve_input(
            root,
            "hcp_hippunfold_ensembles_v1_1/summary/source_ensembles_orientation_mismatch_population_v1_1.csv",
            "priority2_orientation_mismatch_population_v1_1.csv",
        )
    )
    inter = pd.read_csv(
        resolve_input(
            root,
            "hcp_hippunfold_ensembles_v1_1/summary/source_ensembles_bilateral_interference_population_v1_1.csv",
            "priority2_bilateral_interference_population_v1_1.csv",
        )
    )
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.0), constrained_layout=True)
    ax = axs[0]
    for sup, lab, col, mk, ls in [
        ("bilateral__anterior__p0250", "Anterior 25%", COLORS["blue"], "o", "-"),
        ("bilateral__whole__p1000", "Global bilateral", COLORS["red"], "s", "--"),
    ]:
        q = ori[(ori.support_id == sup) & (ori.regime == "zero_phase")].sort_values("mismatch_angle_degrees")
        x = np.concatenate(([0.0], q.mismatch_angle_degrees.to_numpy(float)))
        y = np.concatenate(([1.0], q["whitened_truth_projection_efficiency__median"].to_numpy(float)))
        lo = np.concatenate(([1.0], q["whitened_truth_projection_efficiency__bootstrap_median_ci95_low"].to_numpy(float)))
        hi = np.concatenate(([1.0], q["whitened_truth_projection_efficiency__bootstrap_median_ci95_high"].to_numpy(float)))
        ax.errorbar(x, y, yerr=[y - lo, hi - y], marker=mk, ls=ls, color=col, capsize=2.5, label=lab, ms=4.5)
    ax.set_xticks([0, 15, 30, 60, 90])
    ax.set_ylim(-0.02, 1.08)
    ax.set_xlabel("Orientation mismatch (degrees)")
    ax.set_ylabel("Whitened projection efficiency")
    ax.legend(frameon=False, loc="upper right", fontsize=7.4)
    panel_title(ax, "a", "Orientation mismatch (0\u00b0 ref. = 1.0)")

    ax = axs[1]
    q = inter[(inter.location == "whole") & (inter.target_extent == 1.0)].sort_values("wave_cycles")
    x = q.wave_cycles.to_numpy(float)
    y = q["bilateral_interference_gain__median"].to_numpy(float)
    lo = q["bilateral_interference_gain__bootstrap_median_ci95_low"].to_numpy(float)
    hi = q["bilateral_interference_gain__bootstrap_median_ci95_high"].to_numpy(float)
    ax.plot(x, y, marker="o", color=COLORS["purple"], ms=4.5)
    ax.fill_between(x, lo, hi, color=COLORS["purple"], alpha=0.18, linewidth=0)
    ax.axhline(1.0, color="#888888", ls=":", lw=1.0)
    ax.set_xlabel("Longitudinal phase cycles")
    ax.set_ylabel("Bilateral interference gain")
    panel_title(ax, "b", "Interhemispheric interference")
    save_figure(fig, out_dir, "FigS1", dpi)


def build_figS2(root: Path, out_dir: Path, dpi: int) -> None:
    p8 = pd.read_csv(
        resolve_input(
            root,
            "priority8_montage_value_v1/summary/population_metrics.csv",
            "priority8_population_metrics.csv",
        )
    )
    ladder = ["conventional32", "conventional64", "hd128", "hd185", "hd256", "full"]
    elec_counts = [32, 64, 128, 185, 256, 339]
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.15), constrained_layout=True)

    ax = axs[0]
    for cv, col, mk, ls, lab in [
        (0.1, COLORS["green"], "o", "-", "Cortical variance 0.1\u00d7"),
        (1.0, COLORS["blue"], "s", "--", "Cortical variance 1\u00d7"),
        (10.0, COLORS["red"], "^", "-.", "Cortical variance 10\u00d7"),
    ]:
        q = p8[
            (p8.ensemble == "bilateral_anterior25_zero")
            & (np.isclose(p8.cortical_variance_ratio, cv))
            & (np.isclose(p8.noise_variance_fraction, 0.1))
        ].set_index("montage")
        y = [float(q.loc[m, "subject_median"]) for m in ladder]
        ax.plot(elec_counts, y, marker=mk, ls=ls, color=col, label=lab, ms=4.2)
        yi = float(q.loc["conventional64_plus_inferior", "subject_median"])
        loi = float(q.loc["conventional64_plus_inferior", "bootstrap_ci_low"])
        hii = float(q.loc["conventional64_plus_inferior", "bootstrap_ci_high"])
        ax.errorbar([80], [yi], yerr=[[yi - loi], [hii - yi]], fmt="D", mfc="white", mec=col, color=col, capsize=2.5, ms=4.8)
        ax.text(89, yi + 0.02, "64+16", fontsize=7.0, color=col)
    ax.set_xlabel("Physical electrodes")
    ax.set_ylabel("Mutual-information index (bits)")
    ax.legend(frameon=False, fontsize=7.0, loc="center right")
    panel_title(ax, "a", "Cortical nuisance levels")

    ax = axs[1]
    for nv, col, mk, ls, lab in [
        (0.01, COLORS["green"], "o", "-", "Noise variance 0.01"),
        (0.1, COLORS["blue"], "s", "--", "Noise variance 0.1"),
        (1.0, COLORS["red"], "^", "-.", "Noise variance 1"),
    ]:
        q = p8[
            (p8.ensemble == "bilateral_anterior25_zero")
            & (np.isclose(p8.cortical_variance_ratio, 1.0))
            & (np.isclose(p8.noise_variance_fraction, nv))
        ].set_index("montage")
        y = [float(q.loc[m, "subject_median"]) for m in ladder]
        ax.plot(elec_counts, y, marker=mk, ls=ls, color=col, label=lab, ms=4.2)
        yi = float(q.loc["conventional64_plus_inferior", "subject_median"])
        loi = float(q.loc["conventional64_plus_inferior", "bootstrap_ci_low"])
        hii = float(q.loc["conventional64_plus_inferior", "bootstrap_ci_high"])
        ax.errorbar([80], [yi], yerr=[[yi - loi], [hii - yi]], fmt="D", mfc="white", mec=col, color=col, capsize=2.5, ms=4.8)
        ax.text(89, yi + 0.01, "64+16", fontsize=7.0, color=col)
    ax.set_xlabel("Physical electrodes")
    ax.set_ylabel("Mutual-information index (bits)")
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")
    panel_title(ax, "b", "Sensor-noise levels")
    save_figure(fig, out_dir, "FigS2", dpi)


def build_figS3(root: Path, out_dir: Path, dpi: int) -> None:
    dist = pd.read_csv(
        resolve_input(
            root,
            "distribution_coupling_robustness_v1/mi_detection_results.csv",
            "mi_detection_results.csv",
        )
    )
    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.05), constrained_layout=True)
    for ax, col_name, ylab, title_l, title_t in [
        (axs[0], "knn_empirical_mi_bits", "Empirical mutual information (bits)", "a", "Information is distribution-dependent"),
        (axs[1], "mean_fixed_tpr", "Sensitivity at ~5% FPR", "b", "Fixed operating-point sensitivity"),
    ]:
        for dname, lab, col, mk, ls in [
            ("bursty_mixture", "Bursty mixture", COLORS["green"], "o", "-"),
            ("gaussian", "Gaussian", COLORS["blue"], "s", "--"),
            ("student_t", "Student-t", COLORS["orange"], "^", "-."),
        ]:
            q = dist[dist.distribution == dname].sort_values("target_hippocampal_cortical_correlation")
            ax.plot(q.target_hippocampal_cortical_correlation, q[col_name], marker=mk, ls=ls, color=col, label=lab, ms=4.5)
        ax.set_xlabel("Target\u2013cortical coupling ($\\rho$)")
        ax.set_ylabel(ylab)
        if title_l == "a":
            ax.legend(frameon=False, loc="upper left")
        panel_title(ax, title_l, title_t)
    save_figure(fig, out_dir, "FigS3", dpi)


def build_figS4(root: Path, out_dir: Path, dpi: int) -> None:
    p8 = pd.read_csv(
        resolve_input(
            root,
            "priority8_montage_value_v1/summary/population_metrics.csv",
            "priority8_population_metrics.csv",
        )
    )
    p9 = pd.read_csv(
        resolve_input(
            root,
            "priority9_head_model_uncertainty_v1/summary/population_uncertainty.csv",
            "priority9_population_uncertainty.csv",
        )
    )
    dist = pd.read_csv(
        resolve_input(
            root,
            "distribution_coupling_robustness_v1/mi_detection_results.csv",
            "mi_detection_results.csv",
        )
    )
    ladder = ["conventional32", "conventional64", "hd128", "hd185", "hd256", "full"]
    fig, axs = plt.subplots(1, 3, figsize=(FULL_W, 3.1), constrained_layout=True)

    ax = axs[0]
    q = p8[
        (p8.ensemble == "bilateral_anterior25_zero")
        & (np.isclose(p8.cortical_variance_ratio, 1.0))
        & (np.isclose(p8.noise_variance_fraction, 0.1))
    ].set_index("montage")
    xs = np.arange(len(ladder))
    ym = np.array([float(q.loc[m, "subject_median"]) for m in ladder])
    ylo = np.array([float(q.loc[m, "bootstrap_ci_low"]) for m in ladder])
    yhi = np.array([float(q.loc[m, "bootstrap_ci_high"]) for m in ladder])
    ax.plot(xs, ym, marker="o", color=COLORS["blue"], label="Nested superior ladder")
    ax.fill_between(xs, ylo, yhi, color=COLORS["blue"], alpha=0.16, linewidth=0)
    yi = float(q.loc["conventional64_plus_inferior", "subject_median"])
    loi = float(q.loc["conventional64_plus_inferior", "bootstrap_ci_low"])
    hii = float(q.loc["conventional64_plus_inferior", "bootstrap_ci_high"])
    ax.errorbar(
        [1.5],
        [yi],
        yerr=[[yi - loi], [hii - yi]],
        fmt="D",
        mfc="white",
        mec=COLORS["orange"],
        color=COLORS["orange"],
        capsize=2.5,
        ms=5.0,
        label="64+16 (80 ch) inferior/basal",
    )
    ax.set_xticks(xs, ["32", "64", "128", "185", "256", "339"], rotation=40, ha="right")
    ax.set_xlabel("Physical electrodes")
    ax.set_ylabel("Mutual-information index (bits)")
    ax.legend(frameon=False, fontsize=7.0, loc="upper left")
    panel_title(ax, "a", "Montage")

    ax = axs[1]
    pert_specs = [
        ("conductivity_skull_0p003", "Skull 0.003 S/m"),
        ("conductivity_skull_0p012", "Skull 0.012 S/m"),
        ("conductivity_skull_0p018", "Skull 0.018 S/m"),
        ("bem_ico3", "Coarser ico-3 BEM"),
        ("electrode_10mm", "Electrode 10 mm"),
        ("analytical_sphere", "Analytic sphere"),
    ]
    p9_sub = p9[p9.metric == "hippocampal_amplitude_ratio"].set_index("condition")
    yp = np.arange(len(pert_specs))[::-1]
    for i, (k, _) in enumerate(pert_specs):
        med = float(p9_sub.loc[k, "subject_median"])
        lo = float(p9_sub.loc[k, "bootstrap_ci_low"])
        hi = float(p9_sub.loc[k, "bootstrap_ci_high"])
        ax.errorbar(med, yp[i], xerr=[[med - lo], [hi - med]], fmt="o", color=COLORS["orange"], ecolor="#555555", capsize=2.2, ms=4.5)
    ax.axvline(1.0, color="#888888", ls=":", lw=1.0)
    ax.set_yticks(yp, [a[1] for a in pert_specs], fontsize=7.0)
    ax.set_xlabel("Hippocampal amplitude ratio")
    panel_title(ax, "b", "Head model")

    ax = axs[2]
    for dname, lab, col, mk, ls in [
        ("bursty_mixture", "Bursty mixture", COLORS["green"], "o", "-"),
        ("gaussian", "Gaussian", COLORS["blue"], "s", "--"),
        ("student_t", "Student-t", COLORS["orange"], "^", "-."),
    ]:
        q = dist[dist.distribution == dname].sort_values("target_hippocampal_cortical_correlation")
        ax.plot(q.target_hippocampal_cortical_correlation, q["mean_fixed_auc"], marker=mk, ls=ls, color=col, label=lab, ms=4.2)
    ax.axhline(0.5, color="#888888", ls=":", lw=1.0)
    ax.set_xlabel("Target\u2013cortical coupling ($\\rho$)")
    ax.set_ylabel("Fixed-detector AUC")
    ax.legend(frameon=False, fontsize=7.0, loc="lower right")
    panel_title(ax, "c", "Coupling")
    save_figure(fig, out_dir, "FigS4", dpi)


def build_figS5(root: Path, out_dir: Path, dpi: int) -> None:
    fastica_sum = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/fastica_ablation/fastica_method_summary.csv",
            "fastica_method_summary.csv",
        )
    )
    ias_sub = pd.read_csv(
        resolve_input(
            root,
            "extended_analyses_outputs/ias_benchmark/all_methods_extra_mesial_subsets.csv",
            "all_methods_extra_mesial_subsets.csv",
        )
    )
    ccep_rep = json.loads(
        resolve_input(
            root,
            "extended_analyses_outputs/ccep_stratification/ccep_stratification_report.json",
            "ccep_stratification_report.json",
        ).read_text(encoding="utf-8")
    )

    fig, axs = plt.subplots(1, 2, figsize=(FULL_W, 3.45), constrained_layout=True)

    ax = axs[0]
    ab_specs = [
        ("fastica_oracle_repro", "Session 10-vec + inj.-inf. (ref.)", fastica_sum, COLORS["grey"], "//"),
        ("sparse_l1", "Sparse L1 (blind)", fastica_sum, COLORS["red"], ""),
        ("ias_depth_balanced_iso", "IAS depth-bal. (blind)", ias_sub, COLORS["navy"], ""),
        ("fastica_baseline_k7_blind_contrast", "Base. ICA K=7 + blind contrast", ias_sub, COLORS["blue"], ""),
        ("fastica_session_blind_ratio", "Session 10-vec + blind ratio", fastica_sum, COLORS["sky"], ""),
        ("fastica_session_blind_topo", "Session 10-vec + blind topo", fastica_sum, COLORS["purple"], ""),
        ("fastica_baseline_k7_blind_ratio", "Base. ICA K=7 + blind raw", fastica_sum, COLORS["orange"], ""),
        ("fastica_baseline_k7_oracle", "Base. ICA K=7 + inj.-inf. raw", fastica_sum, "#999999", ".."),
    ]
    yp = np.arange(len(ab_specs))[::-1]
    for i, (mkey, _, src_df, col, hatch) in enumerate(ab_specs):
        if "subset" in src_df.columns:
            row = src_df[
                (src_df.subset == "all_323")
                & (src_df.endpoint == "integrated_pca3")
                & (src_df.method == mkey)
            ].iloc[0]
            val = float(row["mean_auc"])
            lo, hi = float(row["auc_ci95_low"]), float(row["auc_ci95_high"])
        else:
            row = src_df[(src_df.endpoint == "integrated_pca3") & (src_df.method == mkey)].iloc[0]
            val = float(row["mean_discrimination_auc"])
            lo, hi = float(row["auc_ci95_low"]), float(row["auc_ci95_high"])
        ax.barh(yp[i], val, height=0.65, color=col, hatch=hatch, edgecolor="#333333", linewidth=0.4)
        ax.errorbar(val, yp[i], xerr=[[val - lo], [hi - val]], fmt="none", color="black", capsize=2.0, lw=0.8)
    ax.axvline(0.5, color="#888888", ls=":", lw=1.0)
    ax.set_yticks(yp, [s[1] for s in ab_specs], fontsize=7.0)
    ax.set_xlim(0, 1.03)
    ax.set_xlabel("Stimulation-control AUC (95% CI)")
    panel_title(ax, "a", "Structured FastICA ablation")

    ax = axs[1]
    lobes = ["Parietal", "Frontal", "Temporal", "Cingulate", "Insula", "Occipital", "Mesial temporal"]
    lobe_display = ["Parietal", "Frontal", "Lateral temporal", "Cingulate", "Insula", "Occipital", "Mesial temporal"]
    lbt = ccep_rep["lobe_by_tissue"]
    gr = np.array([lbt["gr_gr"].get(lobe, 0) for lobe in lobes], float)
    gw = np.array([lbt["gr_wh"].get(lobe, 0) for lobe in lobes], float)
    wh = np.array([lbt["wh_wh"].get(lobe, 0) for lobe in lobes], float)
    yb = np.arange(len(lobes))[::-1]
    ax.barh(yb, gr, height=0.66, color=COLORS["blue"], edgecolor="#333333", linewidth=0.4, label="Gray\u2013gray (n=115)")
    ax.barh(
        yb,
        gw,
        left=gr,
        height=0.66,
        color=COLORS["sky"],
        hatch="//",
        edgecolor="#333333",
        linewidth=0.4,
        label="Gray\u2013white (n=118)",
    )
    ax.barh(
        yb,
        wh,
        left=gr + gw,
        height=0.66,
        color=COLORS["lightgrey"],
        edgecolor="#333333",
        linewidth=0.4,
        label="White\u2013white (n=90)",
    )
    ax.set_yticks(yb, lobe_display, fontsize=7.5)
    ax.set_xlabel("Stimulation sessions (n = 323)")
    ax.legend(frameon=False, fontsize=7.0, loc="lower right")
    panel_title(ax, "b", "CCEP sites by lobe & tissue")
    save_figure(fig, out_dir, "FigS5", dpi)


ALL_FIGURES = (
    "Fig1",
    "Fig2",
    "Fig3",
    "Fig4",
    "Fig5",
    "Fig6",
    "FigS1",
    "FigS2",
    "FigS3",
    "FigS4",
    "FigS5",
)


def build_parser() -> argparse.ArgumentParser:
    default_root = os.environ.get("HIPP_DERIVATIVES_ROOT")
    parser = argparse.ArgumentParser(
        description="Regenerate main and Online Resource figures from pipeline outputs."
    )
    parser.add_argument(
        "--derivatives-root",
        type=Path,
        default=Path(default_root) if default_root else None,
        required=default_root is None,
        help="Root directory of pipeline outputs produced by REPRODUCIBILITY.md Stages 1-12.",
    )
    parser.add_argument(
        "--montage-config",
        type=Path,
        default=REPO_ROOT / "configs" / "priority8_montage_value_v1.json",
        help="Montage definition JSON used to highlight electrode subsets in Fig. 2.",
    )
    parser.add_argument(
        "--geometry-npz",
        type=Path,
        default=None,
        help="Optional subject geometry bundle produced by scripts/export_subject_geometry.py (for Fig1 and Fig2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where PDF and PNG figures will be written.",
    )
    parser.add_argument(
        "--figures",
        default="all",
        help="Comma-separated figure names (e.g., Fig3,Fig6,FigS5) or 'all'.",
    )
    parser.add_argument("--dpi", type=int, default=450, help="PNG export resolution in DPI.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_style()

    if args.figures.strip().lower() == "all":
        requested = list(ALL_FIGURES)
    else:
        requested = [item.strip() for item in args.figures.split(",") if item.strip()]
        unknown = [item for item in requested if item not in ALL_FIGURES]
        if unknown:
            raise ValueError(f"Unknown figure identifier(s): {unknown}. Valid: {ALL_FIGURES}")

    built: list[str] = []
    skipped: list[str] = []

    for name in requested:
        if name in ("Fig1", "Fig2"):
            if args.geometry_npz is None:
                skipped.append(name)
                continue
            if name == "Fig1":
                build_fig1_framework(args.geometry_npz, args.output_dir, args.dpi)
            else:
                build_fig2_geometry_setup(args.geometry_npz, args.montage_config, args.output_dir, args.dpi)
        elif name == "Fig3":
            build_fig3_geometry_decomposition(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "Fig4":
            build_fig4_confounding(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "Fig5":
            build_fig5_empirical(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "Fig6":
            build_fig6_benchmark(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "FigS1":
            build_figS1(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "FigS2":
            build_figS2(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "FigS3":
            build_figS3(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "FigS4":
            build_figS4(args.derivatives_root, args.output_dir, args.dpi)
        elif name == "FigS5":
            build_figS5(args.derivatives_root, args.output_dir, args.dpi)
        built.append(name)

    print(f"Generated {len(built)} figure(s) in {args.output_dir}: {', '.join(built)}")
    if skipped:
        print(
            f"Skipped {', '.join(skipped)} because --geometry-npz was not supplied "
            "(run scripts/export_subject_geometry.py on your local HCP derivatives to include them)."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
