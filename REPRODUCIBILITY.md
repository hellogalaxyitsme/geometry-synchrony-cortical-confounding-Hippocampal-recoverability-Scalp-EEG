# End-to-End Reproducibility Guide

This guide maps every analytical stage in the study to its versioned configuration file
(`configs/`) and command-line entry point (`workflows/` or `scripts/extended_analyses/`).

## 1. Preparing local dataset paths

All study configuration files in `configs/` use three portable path placeholders:

- `<DATA_ROOT>`: root directory containing raw public datasets downloaded per
  `DATA_ACCESS.md` (HCP-YA 50 subjects listed in `configs/hcp_ya_50_subjects.txt`,
  OpenNeuro `ds004752`, Koessler/Ternisien simultaneous EEG--SEEG recordings, and OSF
  intracerebral stimulation archive `ccepcoreg`).
- `<DERIVATIVES_ROOT>`: directory storing FreeSurfer/HippUnfold v2.0.0 outputs, forward
  models and intermediate caches.
- `<WORKSPACE_ROOT>`: local clone root of this repository.

Before running a workflow, replace those three placeholders in the target `configs/*.json`
file with your local paths. Every CLI also accepts `--help` for explicit command-line
path overrides.

## 2. Step-by-step workflow map

| Stage | Study component | Configuration | Entry point(s) |
| --- | --- | --- | --- |
| 0. Smoke test | Synthetic limiting cases & identifiability checks | `configs/phase_ensembles_v1.json` | `workflows/check_simulation_smoke.py`, `workflows/check_theorem_stress.py` |
| 1. Forward models | 50-subject three-shell BEM & HippUnfold laminar forward models | `configs/hcp_ya_50_subjects.txt`, `configs/hcp_population_forward_v3_1_r2.json`, `configs/hcp_hippunfold_v1.json` | `workflows/build_hippocampal_forward.py`, `workflows/summarize_hippocampal_forward.py` |
| 2. Geometry & synchrony ensembles | Retained power across supports, phase patterns & orientation mismatch | `configs/hcp_hippunfold_ensembles_v1_1.json` | `workflows/build_source_ensembles.py`, `workflows/summarize_source_ensembles.py`, `workflows/audit_retained_power_normalization.py` |
| 3. Eq. (2) decomposition & mimic cost | Exact $R_E = C_E H_E$ factorization and minimum-norm cortical mimic cost | Uses Stage 1--2 outputs | `scripts/extended_analyses/eq2_cancellation_decomposition.py` |
| 4. Cortical restriction ladder | Six restriction classes ($S_R$, $F_R$, $F_R^{\mathrm{cond}}$) | `configs/priority5_cortical_restriction_v1_2.json` | `workflows/build_empirical_covariance_basis.py`, `workflows/build_cortical_restriction_subject.py`, `workflows/summarize_cortical_restriction.py` |
| 5. Working-memory ds004752 | Temporal transfer, held-out patient decoding & estimator benchmark | `configs/ds004752_priority3_v1.json`, `configs/ds004752_priority4_v1.json`, `configs/priority7_method_benchmark_v1.json` | `workflows/build_working_memory_epochs.py`, `workflows/build_temporal_transfer_scores.py`, `workflows/build_method_benchmark_epochs.py`, `workflows/run_method_benchmark.py` |
| 6. Mesial-event validation & calibration | Independent mesial-event analysis, calibration & template associations | `configs/priority10_external_validation_v1.json`, `configs/empirical_calibration_continuous_fp_v1.json`, `configs/manuscript_closure_v1.json` | `workflows/build_mesial_event_dataset.py`, `workflows/run_mesial_event_analysis.py`, `workflows/run_empirical_calibration.py`, `workflows/run_association_statistics.py` |
| 7. Intracerebral stimulation benchmark | Recorded CCEP conditional attribution & simulated-injection benchmark | `configs/priority6_ccepcoreg_v1_1.json`, `configs/priority7b_cortical_method_control_v2.json` | `workflows/build_stimulation_template_bundle.py`, `workflows/run_stimulation_template.py`, `workflows/run_injection_benchmark_pairs.py`, `workflows/summarize_injection_benchmark.py` |
| 8. CCEP anatomical stratification | Tissue-class (gray--gray/gray--white/white--white), lobe & distance mapping | Uses Stage 7 outputs + OSF CCEP metadata | `scripts/extended_analyses/ccep_anatomical_stratification.py` |
| 9. Structured FastICA ablation | Injection-blind versus injection-informed FastICA ablation | Uses Stage 7 outputs + CCEP baseline EEG | `scripts/extended_analyses/blind_fastica_ablation.py` |
| 10. Depth-balanced IAS & extra-mesial subsets | EEG-adapted Calvetti et al. (2019) IAS & extra-mesial gray--gray / N1 checks | Uses Stage 5, 7, 8, 9 outputs | `scripts/extended_analyses/ias_depth_balanced_benchmark.py` |
| 11. Matched-background & multi-energy sensitivity | Baseline+H vs. Baseline, Stimulation+H vs. Stimulation, and 0.25x/1x/4x energy sweeps | Uses Stage 7--10 outputs | `scripts/extended_analyses/matched_background_energy_sensitivity.py` |
| 12. Montage, head-model & coupling robustness | Electrode-placement value, conductivity/mesh/orientation & coupling sweeps | `configs/priority8_montage_value_v1.json`, `configs/priority9_head_model_uncertainty_v1.json`, `configs/distribution_coupling_robustness_v1.json` | `workflows/build_montage_subject.py`, `workflows/summarize_montage_information.py`, `workflows/build_head_model_subject.py`, `workflows/summarize_head_model_uncertainty.py`, `workflows/run_distribution_coupling.py` |

## 3. Data-use boundaries and determinism

- Restricted or credentialed datasets (HCP-YA structural scans and clinical intracranial
  recordings) are not redistributed in this archive. `configs/hcp_ya_50_subjects.txt`
  contains only the 50 public 6-digit HCP-YA subject identifiers with no demographic or
  restricted phenotypic fields.
- Random seeds are fixed inside each configuration JSON and analysis script. Last-digit
  floating-point values may vary slightly across BLAS/LAPACK or FreeSurfer/HippUnfold
  builds, while population medians, bootstrap intervals and Holm-corrected test decisions
  are deterministic given the derived forward bundles.
