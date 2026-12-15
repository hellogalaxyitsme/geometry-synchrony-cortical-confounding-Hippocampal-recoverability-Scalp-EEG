# End-to-End Reproducibility Guide

This guide documents the exact execution commands, configuration files (`configs/`),
intermediate-file dependencies and output tables for every numerical stage of the study.

## 1. Environment and local paths

Set two environment variables pointing to your local dataset and derivative roots (and
replace the `<DATA_ROOT>`, `<DERIVATIVES_ROOT>` and `<WORKSPACE_ROOT>` placeholders
inside `configs/*.json` accordingly):

```bash
export HIPP_DATA_ROOT=/path/to/source_data
export HIPP_DERIVATIVES_ROOT=/path/to/derivatives
export HIPP_WORKSPACE_ROOT=/path/to/this/repository
```

All extended analysis scripts accept explicit CLI flags (`--help`) and default to
`$HIPP_DATA_ROOT` and `$HIPP_DERIVATIVES_ROOT` so no Python source file needs to be
edited. Obtain raw public datasets directly from their primary archives per
`DATA_ACCESS.md`.

## 2. Verification without external data (Stage 0)

Run the self-contained unit and theorem-stress suites immediately after cloning:

```bash
python workflows/check_simulation_smoke.py
python workflows/check_theorem_stress.py
```

## 3. Ordered execution commands and intermediate-file chain

Each stage lists the primary output artifact(s) it writes and the downstream stage(s) or
manuscript/supplement tables that consume them.

### Stage 1: Individual BEM & HippUnfold laminar forward models (50 HCP-YA subjects)
- **Inputs:** `$HIPP_DATA_ROOT/hcp_ya` (50 IDs in `configs/hcp_ya_50_subjects.txt`),
  FreeSurfer and HippUnfold v2.0.0 surfaces.
- **Commands:**
  ```bash
  python workflows/build_hippocampal_forward.py --config configs/hcp_hippunfold_v1.json
  python workflows/summarize_hippocampal_forward.py --config configs/hcp_hippunfold_v1.json
  ```
- **Produces:** per-subject `hippunfold-hippocampal-fixed-leadfield.npy`,
  `hippunfold-hippocampal-source-metadata.npz`, `report.json` (used by Stages 2, 3, 4, 5, 7, 12).

### Stage 2: Source geometry and synchrony ensembles (Sec. 3.1--3.2; Table 2, Table S1--S2)
- **Commands:**
  ```bash
  python workflows/build_source_ensembles.py --config configs/hcp_hippunfold_ensembles_v1_1.json
  python workflows/summarize_source_ensembles.py --config configs/hcp_hippunfold_ensembles_v1_1.json
  python workflows/audit_retained_power_normalization.py --config configs/hcp_hippunfold_ensembles_v1_1.json
  ```
- **Produces:** subject-level and population ensemble summary CSVs under
  `$HIPP_DERIVATIVES_ROOT/hcp_hippunfold_ensembles_v1_1/`.

### Stage 3: Eq. (2) cancellation decomposition & minimum-norm cortical mimic cost (Table 2, Table S2)
- **Inputs:** Stage 1 forward models and Stage 2 ensemble summaries.
- **Command:**
  ```bash
  python scripts/extended_analyses/eq2_cancellation_decomposition.py \
    --config configs/hcp_hippunfold_ensembles_v1_1.json \
    --output "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/eq2_decomposition" \
    --workers 16
  ```
- **Produces:** `eq2_decomposition_deterministic_population.csv`,
  `cortical_mimic_plausibility_subjects.csv`, `eq2_decomposition_report.json`.

### Stage 4: Cortical restriction ladder (Sec. 2.5, 3.3; Table 2 Panel C, Table S3)
- **Commands:**
  ```bash
  python workflows/build_empirical_covariance_basis.py --config configs/priority5_cortical_restriction_v1_2.json
  python workflows/build_cortical_restriction_subject.py --config configs/priority5_cortical_restriction_v1_2.json
  python workflows/summarize_cortical_restriction.py --config configs/priority5_cortical_restriction_v1_2.json
  ```
- **Produces:** population residual-power ($S_R$) and synthetic false-attribution ($F_R$) CSVs.

### Stage 5: Working-memory ds004752 temporal transfer & eight-method benchmark (Sec. 3.4; Table 3, Table S4)
- **Inputs:** `$HIPP_DATA_ROOT/ds004752` and Stage 1 forward models.
- **Commands:**
  ```bash
  python workflows/build_working_memory_epochs.py --config configs/ds004752_priority3_v1.json
  python workflows/build_temporal_transfer_scores.py --config configs/ds004752_priority4_v1.json
  python workflows/build_method_benchmark_epochs.py --config configs/priority7_method_benchmark_v1.json
  python workflows/build_method_benchmark_template.py --config configs/priority7_method_benchmark_v1.json
  python workflows/run_method_benchmark.py --config configs/priority7_method_benchmark_v1.json
  ```
- **Produces:** `$HIPP_DERIVATIVES_ROOT/priority7_method_benchmark_v1/full/` (epochs, 50
  82-column templates, 7 baseline estimator AUCs; consumed by Stage 10 for IAS).

### Stage 6: Independent mesial-event validation, calibration & template associations (Sec. 3.4; Table S7)
- **Commands:**
  ```bash
  python workflows/build_mesial_event_dataset.py --config configs/priority10_external_validation_v1.json
  python workflows/run_mesial_event_analysis.py --config configs/priority10_external_validation_v1.json
  python workflows/run_empirical_calibration.py --config configs/empirical_calibration_continuous_fp_v1.json
  python workflows/run_association_statistics.py --config configs/manuscript_closure_v1.json
  ```
- **Produces:** mesial-event patient/network AUCs, calibration report (`total_energy_ratio = 1.4187`,
  excess `0.4187`, consumed by Stage 7), and template-association bootstrap intervals.

### Stage 7: Recorded intracerebral stimulation (CCEP) conditional attribution & simulated-injection benchmark (Sec. 3.3, 3.5; Table 3)
- **Inputs:** `$HIPP_DATA_ROOT/ccepcoreg`, Stage 1 forward models, Stage 6 calibration report.
- **Commands:**
  ```bash
  python workflows/build_stimulation_template_bundle.py --config configs/priority6_ccepcoreg_v1_1.json
  python workflows/run_stimulation_template.py --config configs/priority6_ccepcoreg_v1_1.json
  python workflows/summarize_stimulation_control.py --config configs/priority6_ccepcoreg_v1_1.json
  python workflows/run_injection_benchmark_pairs.py --config configs/priority7b_cortical_method_control_v2.json
  python workflows/summarize_injection_benchmark.py --config configs/priority7b_cortical_method_control_v2.json
  ```
- **Produces:** `$HIPP_DERIVATIVES_ROOT/priority6_ccepcoreg_v1_1/full/summary/session_consensus.csv`,
  `$HIPP_DERIVATIVES_ROOT/priority6_ccepcoreg_v1_1/cache/`, and template-consensus session scores
  (consumed by Stages 8, 9, 10, 11).

### Stage 8: CCEP anatomical lobe, tissue-class and distance stratification (Table 3, Table S10)
- **Command:**
  ```bash
  python scripts/extended_analyses/ccep_anatomical_stratification.py \
    --ccep-root "$HIPP_DATA_ROOT/ccepcoreg" \
    --audit "$HIPP_DERIVATIVES_ROOT/ccepcoreg_priority6_status_v1/input_audit_v3.json" \
    --hcp-root "$HIPP_DATA_ROOT/hcp_ya" \
    --p6-session-csv "$HIPP_DERIVATIVES_ROOT/priority6_ccepcoreg_v1_1/full/summary/session_consensus.csv" \
    --p7b-consensus-csv results/priority7b_v2_template_consensus_session_scores.csv \
    --p7b-patient-csv results/priority7b_v2_patient_metrics.csv \
    --output "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/ccep_stratification"
  ```
- **Produces:** `ccep_323_sessions_anatomy.csv` (consumed by Stages 9, 10, 11) and
  `p7b_v2_stratified_by_tissue_and_region.csv`.

### Stage 9: Structured FastICA ablation (Table 3, Tables S5--S6)
- **Command:**
  ```bash
  python scripts/extended_analyses/blind_fastica_ablation.py \
    --config configs/priority7b_cortical_method_control_v2.json \
    --ccep-root "$HIPP_DATA_ROOT/ccepcoreg" \
    --audit "$HIPP_DERIVATIVES_ROOT/ccepcoreg_priority6_status_v1/input_audit_v3.json" \
    --frozen-consensus results/priority7b_v2_template_consensus_session_scores.csv \
    --ccep-anatomy-csv "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv" \
    --output "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/fastica_ablation" \
    --workers 16
  ```
- **Produces:** `session_ica_cache/` (consumed by Stages 10, 11),
  `fastica_ablation_consensus_scores.csv`, `fastica_method_summary.csv`, `fastica_paired_contrasts.csv`.

### Stage 10: Depth-balanced IAS benchmark & extra-mesial subsets (Table 3, Tables S4--S6, S10)
- **Command:**
  ```bash
  python scripts/extended_analyses/ias_depth_balanced_benchmark.py \
    --config configs/priority7b_cortical_method_control_v2.json \
    --p7-root "$HIPP_DERIVATIVES_ROOT/priority7_method_benchmark_v1/full" \
    --ica-cache-dir "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/fastica_ablation/session_ica_cache" \
    --fastica-consensus-csv "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/fastica_ablation/fastica_ablation_consensus_scores.csv" \
    --ccep-anatomy-csv "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv" \
    --p6-session-csv "$HIPP_DERIVATIVES_ROOT/priority6_ccepcoreg_v1_1/full/summary/session_consensus.csv" \
    --output "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/ias_benchmark" \
    --workers 16
  ```
- **Produces:** `ias_ds004752_patient_aucs.csv`, `all_methods_extra_mesial_subsets.csv`,
  `ias_paired_contrasts.csv`, `ias_benchmark_report.json`.

### Stage 11: Matched-background and multi-energy sensitivity (Sec. 3.5; Online Resource 1 Table S11)
- **Command:**
  ```bash
  python scripts/extended_analyses/matched_background_energy_sensitivity.py \
    --config configs/priority7b_cortical_method_control_v2.json \
    --ica-cache-dir "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/fastica_ablation/session_ica_cache" \
    --ccep-anatomy-csv "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv" \
    --out-dir "$HIPP_DERIVATIVES_ROOT/extended_analyses_outputs/matched_bg_energy" \
    --workers 24
  ```
- **Produces:** `matched_bg_energy_summary.csv` (all 3 arms $\times$ 3 energy scales $\times$ 2 subsets with 95% patient-bootstrap intervals).

### Stage 12: Montage, head-model and coupling robustness (Sec. 3.6; Tables S8--S9)
- **Commands:**
  ```bash
  python workflows/build_montage_subject.py --config configs/priority8_montage_value_v1.json
  python workflows/summarize_montage_information.py --config configs/priority8_montage_value_v1.json
  python workflows/build_head_model_subject.py --config configs/priority9_head_model_uncertainty_v1.json
  python workflows/summarize_head_model_uncertainty.py --config configs/priority9_head_model_uncertainty_v1.json
  python workflows/run_distribution_coupling.py --config configs/distribution_coupling_robustness_v1.json
  ```

## 4. Data-use boundaries and determinism

- Restricted or credentialed neuroimaging and clinical intracranial datasets are not
  redistributed. `configs/hcp_ya_50_subjects.txt` contains only the 50 public 6-digit
  HCP-YA subject identifiers with no demographic or restricted phenotypic fields.
- Random seeds are fixed inside each configuration JSON and script. Exact last-digit
  floating-point outputs may vary slightly across BLAS/LAPACK or FreeSurfer/HippUnfold
  builds, while population medians, bootstrap intervals and Holm-corrected test decisions
  are deterministic given the derived forward bundles.
