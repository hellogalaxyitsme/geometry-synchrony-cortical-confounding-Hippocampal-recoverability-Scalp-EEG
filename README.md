# Recoverability of hippocampal activity from scalp EEG: analysis code

This repository contains the numerical analysis source code, versioned study
configuration files, code-level validation tests and step-by-step reproduction
instructions for:

> The role of geometry, synchrony, and cortical confounding in the recoverability of
> hippocampal activity from scalp EEG (*Brain Topography*, Springer Nature)

Source neuroimaging and intracranial EEG datasets are not redistributed here. Obtain
each dataset directly from its primary public archive under its original data-use terms
(see `DATA_ACCESS.md`).

## Analysis overview

The codebase separates three distinct inferential targets:

1. **Expression**: whether a specified hippocampal laminar source ensemble generates a
   nonzero scalp field, factoring retained power into directional/phase cancellation and
   lead-field gain-magnitude heterogeneity ($R_E = C_E H_E$).
2. **Detection**: whether a scalp quantity changes reliably when hippocampal activity
   changes in held-out physiological working memory (OpenNeuro ds004752) and curated
   mesial epileptic events (Koessler/Ternisien).
3. **Attribution**: whether a detected scalp field can be assigned specifically to the
   hippocampus rather than cortex, evaluated via cortical-span non-identifiability,
   area-weighted minimum-norm cortical mimic cost, cortical restriction ladders and
   injection-blind benchmarking against 323 recorded intracerebral stimulation (CCEP)
   sessions (including anatomical lobe, gray-matter-only and latency stratification,
   structured FastICA ablation, EEG covariance-based depth-balanced hierarchical
   Bayesian IAS inversion following Calvetti et al. 2019, and matched-background /
   multi-energy sensitivity checks).

## Repository layout

```text
anatomical/                 forward-model construction, ingestion and numerical operators
empirical/                  working-memory, temporal-transfer, mesial-event and control analyses
simulation/                 source ensembles, restriction models and montage information
theory/                     identifiability and information-theoretic calculations
workflows/                  core command-line analysis, aggregation and validation pipelines
scripts/                    standalone figure regeneration (plot_figures.py), subject
                            geometry export helper (export_subject_geometry.py) and
                            extended numerical analyses (scripts/extended_analyses/)
configs/                    versioned study configuration JSONs, 50-subject HCP-YA ID
                            list, and synthetic validation fixture (phase_ensembles_v1.json)
results/                    anonymized aggregate statistical contrast and sensitivity tables
environment/                recorded direct scientific Python dependencies
manifests/                  SHA-256 source-file integrity manifest
```

## Requirements

The recorded analysis environment used Python 3.10--3.12, NumPy 2.2.6, SciPy 1.15.3,
scikit-learn, h5py 3.16.0, nibabel 5.4.2, matplotlib and MNE-Python 1.10.2 (see
`environment/`). Structural hippocampal unfolding used HippUnfold v2.0.0. A GPU is not
required for the numerical analyses.

## Quick start

1. Run the dependency-light synthetic smoke tests and analytical stress checks without downloading any external data:
   ```bash
   python workflows/check_simulation_smoke.py
   python workflows/check_theorem_stress.py
   ```
2. To reproduce the numerical study tables and figures (`Fig1`--`Fig6`, `FigS1`--`FigS5`)
   from the raw public datasets, obtain the datasets listed in `DATA_ACCESS.md`, replace
   the `<DATA_ROOT>`, `<DERIVATIVES_ROOT>` and `<WORKSPACE_ROOT>` placeholders inside
   `configs/*.json` with your local paths, and follow the ordered workflow map in
   `REPRODUCIBILITY.md`.
