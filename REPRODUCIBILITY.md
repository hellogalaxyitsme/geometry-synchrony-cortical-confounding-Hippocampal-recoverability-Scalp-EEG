# End-to-End Reproducibility Guide

This guide documents exact command-line invocations (matching each script's `argparse`
interface), versioned configuration files (`configs/`), prerequisite inputs,
intermediate-file dependencies and manuscript/supplement table and figure mappings.

## 1. Environment and portable local paths

Export local paths to your raw datasets (`HIPP_DATA_ROOT`), derivatives/intermediate
outputs (`HIPP_DERIVATIVES_ROOT`) and repository root (`HIPP_WORKSPACE_ROOT`), and
replace the `<DATA_ROOT>`, `<DERIVATIVES_ROOT>` and `<WORKSPACE_ROOT>` placeholders
inside `configs/*.json` with those local paths:

```bash
export HIPP_DATA_ROOT=/path/to/source_data
export HIPP_DERIVATIVES_ROOT=/path/to/derivatives
export HIPP_WORKSPACE_ROOT=/path/to/this/repository
```

Obtain raw neuroimaging and clinical datasets directly from their primary archives under
their applicable data-use agreements (see `DATA_ACCESS.md`). All extended analysis
scripts in `scripts/extended_analyses/` accept explicit CLI arguments (`--help`) and
default to `$HIPP_DATA_ROOT` and `$HIPP_DERIVATIVES_ROOT`.

## 2. Self-contained verification without external data (Stage 0)

Run the dependency-light unit tests and analytical stress checks immediately after
cloning (no neuroimaging or clinical datasets required):

```bash
python workflows/check_simulation_smoke.py
python workflows/check_theorem_stress.py
python workflows/check_hippunfold_geometry.py
python workflows/check_source_ensembles.py
python workflows/check_cortical_restriction.py
python workflows/check_montage_information.py --output tmp/check_montage.json
python workflows/check_head_model_uncertainty.py --output tmp/check_head_model.json
python workflows/check_injection_benchmark.py --config configs/priority7b_cortical_method_control_v2.json --output tmp/check_injection.json
python workflows/check_calibration.py --output tmp/check_calibration.json
```

## 3. Prerequisite upstream derivatives

Before executing Stages 1--13 on the original datasets, prepare the four upstream
derivative inputs under `$HIPP_DERIVATIVES_ROOT` (`D="$HIPP_DATA_ROOT"`,
`R="$HIPP_DERIVATIVES_ROOT"`):

1. **HCP-YA structural, BEM and cortical forward bundle** (`$R/hcp_bem_v3_1`,
   `$R/hcp_forward_population_v3_1_r2`, `$R/hippunfold_v2`): for the 50 subjects listed
   in `configs/hcp_ya_50_subjects.txt`, run FreeSurfer (`recon-all` / HCP structural
   surfaces) and HippUnfold v2.0.0 (`--modality T1w`). For each subject `<sub >`, build
   the three-shell ico-4 watershed BEM surfaces and BEM solution in MNE-Python 1.10.2
   (`mne.bem.make_watershed_bem`, `mne.make_bem_model(ico=4, conductivity=(0.3, 0.006, 0.3))`,
   `mne.make_bem_solution`) placed under `$R/hcp_bem_v3_1/<sub >/bem/` with filenames:
   - `brain.surf` (watershed brain surface carrying the scanner-RAS to BEM-surface-RAS header),
   - `<sub >-ico4-bem.fif` (three-shell BEM surfaces),
   - `<sub >-ico4-bem-sol.fif` (precomputed BEM solution).
   Then generate each subject's initial cortical forward bundle via
   `anatomical.hcp_forward.build_hcp_forward_smoke` using `configs/hcp_population_forward_v3_1_r2.json`:
   ```bash
   for sub in $(cat configs/hcp_ya_50_subjects.txt); do
     python -c "from pathlib import Path; import json; from anatomical.hcp_forward import build_hcp_forward_smoke; cfg=json.loads(Path('configs/hcp_population_forward_v3_1_r2.json').read_text()); build_hcp_forward_smoke(subject='$sub', hcp_root=Path('$D/hcp_ya'), bem_root=Path('$R/hcp_bem_v3_1'), output_root=Path('$R/hcp_forward_population_v3_1_r2'), config=cfg)"
   done
   ```
2. **OpenNeuro `ds004752` input audit JSON**
   (`$R/ds004752_priority3_status_v1/input_audit_hashed_v1.json`):
   ```bash
   python workflows/build_ds004752_input_audit.py \
     --dataset "$D/ds004752" \
     --hash-edf \
     --output "$R/ds004752_priority3_status_v1/input_audit_hashed_v1.json"
   ```
3. **Intracerebral stimulation (`ccepcoreg`) input audit and covariance cache**
   (`$R/ccepcoreg_priority6_status_v1/input_audit_v3.json` and
   `$R/priority6_ccepcoreg_v1_1/full/cache`):
   ```bash
   python workflows/build_ccep_input_audit.py \
     --dataset "$D/ccepcoreg" \
     --full-hashes \
     --output "$R/ccepcoreg_priority6_status_v1/input_audit_v3.json"

   python workflows/build_stimulation_covariance_cache.py \
     --config configs/priority6_ccepcoreg_v1_1.json \
     --audit "$R/ccepcoreg_priority6_status_v1/input_audit_v3.json" \
     --dataset "$D/ccepcoreg" \
     --output "$R/priority6_ccepcoreg_v1_1/full/cache"
   ```
4. **New York Head cortical-only FEM context report**
   (`$R/nyhead_cortical_resolution_benchmark.json`): obtain `sa_nyhead.mat` (see
   `DATA_ACCESS.md`), verify the adapter (`python workflows/check_nyhead_adapter.py`) and
   generate the benchmark report:
   ```bash
   python workflows/run_nyhead_cortical_benchmark.py \
     "$D/nyhead/sa_nyhead.mat" \
     "$R/nyhead_10k_artifact.npz" \
     --output "$R/nyhead_cortical_resolution_benchmark.json"
   ```

## 4. Ordered execution commands and intermediate-file chain

Set shorthand variables for readability across all commands below:

```bash
D="$HIPP_DATA_ROOT"
R="$HIPP_DERIVATIVES_ROOT"
SUBS="configs/hcp_ya_50_subjects.txt"
```

### Stage 1: HippUnfold laminar forward models (50 HCP-YA anatomies; Sec. 2.3, 3.1)
```bash
for sub in $(cat "$SUBS"); do
  python workflows/build_hippocampal_forward.py \
    --config configs/hcp_hippunfold_v1.json \
    --subject "$sub" \
    --hippunfold-root "$R/hippunfold_v2" \
    --bem-root "$R/hcp_bem_v3_1" \
    --old-forward-root "$R/hcp_forward_population_v3_1_r2" \
    --output "$R/hcp_hippunfold_forward_v1_1/$sub"
done

python workflows/summarize_hippocampal_forward.py \
  --config configs/hcp_hippunfold_v1.json \
  --full \
  --output "$R/hcp_hippunfold_forward_v1_1/summary"
```
- **Produces:** per-subject `hippunfold-hippocampal-fixed-leadfield.npy`,
  `hippunfold-hippocampal-source-metadata.npz`, `report.json` (used by Stages 2, 3, 4, 5, 6, 7, 12).

### Stage 2: Source geometry and synchrony ensembles (Sec. 3.1--3.2; Table 2, Tables S1--S2)
```bash
for sub in $(cat "$SUBS"); do
  python workflows/build_source_ensembles.py \
    --config configs/hcp_hippunfold_ensembles_v1_1.json \
    --subject "$sub" \
    --forward-root "$R/hcp_hippunfold_forward_v1_1" \
    --legacy-root "$R/hcp_forward_population_v3_1_r2" \
    --output "$R/hcp_hippunfold_ensembles_v1_1/$sub"
done

python workflows/summarize_source_ensembles.py \
  --config configs/hcp_hippunfold_ensembles_v1_1.json \
  --subject-root "$R/hcp_hippunfold_ensembles_v1_1" \
  --output "$R/hcp_hippunfold_ensembles_v1_1/summary"

python workflows/audit_retained_power_normalization.py \
  --config configs/hcp_hippunfold_ensembles_v1_1.json \
  --forward-root "$R/hcp_hippunfold_forward_v1_1" \
  --result-root "$R/hcp_hippunfold_ensembles_v1_1" \
  --subject-table "$R/hcp_hippunfold_ensembles_v1_1/summary/subject_metrics.csv" \
  --output "$R/hcp_hippunfold_ensembles_v1_1/audit"
```

### Stage 3: Eq. (2) cancellation decomposition & cortical mimic cost (Table 2, Table S2)
```bash
python scripts/extended_analyses/eq2_cancellation_decomposition.py \
  --config configs/hcp_hippunfold_ensembles_v1_1.json \
  --output "$R/extended_analyses_outputs/eq2_decomposition" \
  --workers 16
```
- **Produces:** `eq2_decomposition_deterministic_population.csv`,
  `cortical_mimic_plausibility_subjects.csv`, `eq2_decomposition_report.json`.

### Stage 4: Cortical restriction ladder (Sec. 2.5, 3.3; Table 2 Panel C, Table S3)
```bash
python workflows/build_empirical_covariance_basis.py \
  --config configs/priority5_cortical_restriction_v1_2.json \
  --dataset "$D/ds004752" \
  --audit "$R/ds004752_priority3_status_v1/input_audit_hashed_v1.json" \
  --mode full \
  --output "$R/priority5_cortical_restriction_v1_2/empirical_covariance"

for sub in $(cat "$SUBS"); do
  python workflows/build_cortical_restriction_subject.py \
    --subject "$sub" \
    --config configs/priority5_cortical_restriction_v1_2.json \
    --forward-root "$R/hcp_hippunfold_forward_v1_1" \
    --legacy-root "$R/hcp_forward_population_v3_1_r2" \
    --empirical-covariance "$R/priority5_cortical_restriction_v1_2/empirical_covariance/empirical_covariance_basis.npz" \
    --output "$R/priority5_cortical_restriction_v1_2/subjects/$sub"
done

python workflows/summarize_cortical_restriction.py \
  --config configs/priority5_cortical_restriction_v1_2.json \
  --input-root "$R/priority5_cortical_restriction_v1_2/subjects" \
  --subjects-file "$SUBS" \
  --output "$R/priority5_cortical_restriction_v1_2/summary"
```

### Stage 5: Working-memory `ds004752` temporal transfer & method benchmark (Sec. 3.4; Table 3, Table S4)
```bash
python workflows/build_working_memory_epochs.py \
  --config configs/ds004752_priority3_v1.json \
  --dataset "$D/ds004752" \
  --audit "$R/ds004752_priority3_status_v1/input_audit_hashed_v1.json" \
  --hcp-forward-root "$R/hcp_hippunfold_forward_v1_1" \
  --hcp-legacy-root "$R/hcp_forward_population_v3_1_r2" \
  --mode full \
  --output "$R/ds004752_priority3_v1/full"

python workflows/build_temporal_transfer_scores.py \
  --config configs/ds004752_priority4_v1.json \
  --dataset "$D/ds004752" \
  --audit "$R/ds004752_priority3_status_v1/input_audit_hashed_v1.json" \
  --working_memory-root "$R/ds004752_priority3_v1/full" \
  --working_memory-manifest "$R/ds004752_priority3_v1/full/manifest.json" \
  --mode full \
  --output "$R/ds004752_priority4_v1/full"

python workflows/build_method_benchmark_epochs.py \
  --config configs/priority7_method_benchmark_v1.json \
  --dataset-root "$D/ds004752" \
  --input-audit "$R/ds004752_priority3_status_v1/input_audit_hashed_v1.json" \
  --temporal_transfer-root "$R/ds004752_priority4_v1/full" \
  --output "$R/priority7_method_benchmark_v1/full/epochs"

for sub in $(cat "$SUBS"); do
  python workflows/build_method_benchmark_template.py \
    --subject "$sub" \
    --config configs/priority7_method_benchmark_v1.json \
    --hippocampal-root "$R/hcp_hippunfold_forward_v1_1" \
    --cortical-root "$R/hcp_forward_population_v3_1_r2" \
    --output "$R/priority7_method_benchmark_v1/full/templates/$sub"
done

python workflows/run_method_benchmark.py \
  --config configs/priority7_method_benchmark_v1.json \
  --epochs-root "$R/priority7_method_benchmark_v1/full/epochs" \
  --template-root "$R/priority7_method_benchmark_v1/full/templates" \
  --mode full \
  --output "$R/priority7_method_benchmark_v1/full"
```

### Stage 6: Independent mesial-event validation, calibration & template associations (Sec. 3.4; Table S7)
```bash
python workflows/build_mesial_event_dataset.py \
  --config configs/priority10_external_validation_v1.json \
  --dataset-root "$D/mesial_eeg_seeg" \
  --output "$R/priority10_external_validation_v1/full/epochs"

mapfile -t S < "$SUBS"

python workflows/build_mesial_event_predictions.py \
  --config configs/priority10_external_validation_v1.json \
  --epoch-root "$R/priority10_external_validation_v1/full/epochs" \
  --hippocampal-root "$R/hcp_hippunfold_forward_v1_1" \
  --cortical-root "$R/hcp_forward_population_v3_1_r2" \
  --subjects "${S[@]}" \
  --output "$R/priority10_external_validation_v1/full/predictions"

python workflows/run_mesial_event_analysis.py \
  --config configs/priority10_external_validation_v1.json \
  --epoch-root "$R/priority10_external_validation_v1/full/epochs" \
  --prediction-root "$R/priority10_external_validation_v1/full/predictions" \
  --output "$R/priority10_external_validation_v1/full/results"

python workflows/run_empirical_calibration.py \
  --config configs/empirical_calibration_continuous_fp_v1.json \
  --p10-epoch-root "$R/priority10_external_validation_v1/full/epochs" \
  --p4-root "$R/ds004752_priority4_v1/full" \
  --dataset-root "$D/ds004752" \
  --input-audit "$R/ds004752_priority3_status_v1/input_audit_hashed_v1.json" \
  --output "$R/empirical_calibration_continuous_fp_v1_1/full"

python workflows/run_association_statistics.py \
  --config configs/manuscript_closure_v1.json \
  --output "$R/manuscript_closure_v1"
```

### Stage 7: Intracerebral stimulation conditional attribution & simulated-injection benchmark (Sec. 3.3, 3.5; Table 3)
```bash
for sub in $(cat "$SUBS"); do
  python workflows/build_stimulation_template_bundle.py \
    --subject "$sub" \
    --config configs/priority6_ccepcoreg_v1_1.json \
    --hippunfold-root "$R/hcp_hippunfold_forward_v1_1" \
    --cortical-root "$R/hcp_forward_population_v3_1_r2" \
    --cortical_restriction-root "$R/priority5_cortical_restriction_v1_2" \
    --output "$R/priority6_ccepcoreg_v1_1/full/bundles/$sub"

  python workflows/run_stimulation_template.py \
    --config configs/priority6_ccepcoreg_v1_1.json \
    --cache-root "$R/priority6_ccepcoreg_v1_1/full/cache" \
    --bundle-root "$R/priority6_ccepcoreg_v1_1/full/bundles/$sub" \
    --output "$R/priority6_ccepcoreg_v1_1/full/results/$sub"
done

python workflows/summarize_stimulation_control.py \
  --config configs/priority6_ccepcoreg_v1_1.json \
  --results-root "$R/priority6_ccepcoreg_v1_1/full/results" \
  --expected-templates 50 \
  --expected-patients 36 \
  --expected-sessions 323 \
  --output "$R/priority6_ccepcoreg_v1_1/full/summary"

# Mismatched source-detector anatomy pairs (cyclic offset 17 across the 50 subjects)
mapfile -t S < "$SUBS"
for i in "${!S[@]}"; do
  det="${S[$i]}"
  src="${S[$(((i + 17) % ${#S[@]}))]}"
  python workflows/run_injection_benchmark_pairs.py \
    --config configs/priority7b_cortical_method_control_v2.json \
    --detector-bundle "$R/priority6_ccepcoreg_v1_1/full/bundles/$det/bundle.npz" \
    --source-bundle "$R/priority6_ccepcoreg_v1_1/full/bundles/$src/bundle.npz" \
    --source-forward-dir "$R/hcp_hippunfold_forward_v1_1/$src" \
    --cache-root "$R/priority6_ccepcoreg_v1_1/full/cache" \
    --calibration-report "$R/empirical_calibration_continuous_fp_v1_1/full/report.json" \
    --detector-subject "$det" \
    --source-subject "$src" \
    --output "$R/priority7b_cortical_method_control_v2/pairs/${det}__${src}"
done

python workflows/summarize_injection_benchmark.py \
  --config configs/priority7b_cortical_method_control_v2.json \
  --pair-root "$R/priority7b_cortical_method_control_v2/pairs" \
  --output "$R/priority7b_cortical_method_control_v2/summary"
```

### Stage 8: CCEP anatomical lobe, tissue-class and distance stratification (Table 3, Table S10)
```bash
python scripts/extended_analyses/ccep_anatomical_stratification.py \
  --ccep-root "$D/ccepcoreg" \
  --audit "$R/ccepcoreg_priority6_status_v1/input_audit_v3.json" \
  --hcp-root "$D/hcp_ya" \
  --p6-session-csv "$R/priority6_ccepcoreg_v1_1/full/summary/session_consensus.csv" \
  --p7b-consensus-csv "$R/priority7b_cortical_method_control_v2/summary/template_consensus_session_scores.csv" \
  --p7b-patient-csv "$R/priority7b_cortical_method_control_v2/summary/patient_metrics.csv" \
  --output "$R/extended_analyses_outputs/ccep_stratification"
```

### Stage 9: Structured FastICA ablation (Table 3, Tables S5--S6)
```bash
python scripts/extended_analyses/blind_fastica_ablation.py \
  --config configs/priority7b_cortical_method_control_v2.json \
  --ccep-root "$D/ccepcoreg" \
  --audit "$R/ccepcoreg_priority6_status_v1/input_audit_v3.json" \
  --frozen-consensus "$R/priority7b_cortical_method_control_v2/summary/template_consensus_session_scores.csv" \
  --ccep-anatomy-csv "$R/extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv" \
  --output "$R/extended_analyses_outputs/fastica_ablation" \
  --workers 16
```

### Stage 10: Depth-balanced IAS benchmark & extra-mesial subsets (Table 3, Tables S4--S6, S10)
```bash
python scripts/extended_analyses/ias_depth_balanced_benchmark.py \
  --config configs/priority7b_cortical_method_control_v2.json \
  --p7-root "$R/priority7_method_benchmark_v1/full" \
  --ica-cache-dir "$R/extended_analyses_outputs/fastica_ablation/session_ica_cache" \
  --fastica-consensus-csv "$R/extended_analyses_outputs/fastica_ablation/fastica_ablation_consensus_scores.csv" \
  --frozen-consensus "$R/priority7b_cortical_method_control_v2/summary/template_consensus_session_scores.csv" \
  --ccep-anatomy-csv "$R/extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv" \
  --p6-session-csv "$R/priority6_ccepcoreg_v1_1/full/summary/session_consensus.csv" \
  --output "$R/extended_analyses_outputs/ias_benchmark" \
  --workers 16
```

### Stage 11: Matched-background, rank/energy-matched cortical injection & pattern-overlap sensitivity (Sec. 3.5; Tables S11--S12)
```bash
python scripts/extended_analyses/matched_background_energy_sensitivity.py \
  --config configs/priority7b_cortical_method_control_v2.json \
  --ica-cache-dir "$R/extended_analyses_outputs/fastica_ablation/session_ica_cache" \
  --ccep-anatomy-csv "$R/extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv" \
  --out-dir "$R/extended_analyses_outputs/matched_bg_energy" \
  --workers 24

python scripts/extended_analyses/cortical_injection_and_overlap_control.py \
  --config configs/priority7b_cortical_method_control_v2.json \
  --cortical-forward-root "$R/hcp_forward_population_v3_1_r2" \
  --ica-cache-dir "$R/extended_analyses_outputs/fastica_ablation/session_ica_cache" \
  --ccep-anatomy-csv "$R/extended_analyses_outputs/ccep_stratification/ccep_323_sessions_anatomy.csv" \
  --p7b-consensus "$R/priority7b_cortical_method_control_v2/summary/template_consensus_session_scores.csv" \
  --ias-consensus "$R/extended_analyses_outputs/ias_benchmark/r1e_bonus_consensus_scores.csv" \
  --out-dir "$R/extended_analyses_outputs/cortical_injection_control" \
  --workers 24
```
Anonymized aggregate outputs for direct inspection are included in `results/cortical_injection_and_overlap_summary.csv`, `results/tissue_paired_specificity_contrasts.csv`, and `results/paired_contrasts_all_44.csv`.

> **Numerical note on MNE and eLORETA-type cross-class AUCs across Stage 8 and Stage 11:**
> Sparse $\ell_1$, depth-balanced IAS, LCMV, hierarchical sparse-group, and blind baseline FastICA ($K=7$) reproduce the primary Stage 8/10 cross-class AUCs to three decimal places (`0.847`, `0.835`, `0.811`, `0.808`, `0.712`). By contrast, MNE and eLORETA-type show small run-to-run numerical differences between the primary Stage 8 run (`results/tissue_paired_specificity_contrasts.csv`, Table 3, Table S10, Table S12 Panel B: e.g., pooled AUC `0.547` / `0.566`, $n=112$ `0.617` / `0.643`) and the independent Stage 11 recomputation (`results/cortical_injection_and_overlap_summary.csv`, Table S11, Table S12 Panel A: pooled AUC `0.560` / `0.543`, $n=112$ `0.605` / `0.588`). Direct pair-level diagnostics confirmed that this arises from whitening by the rank-3 three-PC baseline covariance (with $10^{-9}$ eigenvalue floor), which yields an ill-conditioned whitened sensor Gram matrix (singular-value ratio $\sim 10^{-19}$ crossing the $10^{-12}$ pseudoinverse cutoff) and makes only the baseline-score term sensitive to BLAS/LAPACK floating-point summation order. Both implementations use identical parameters and remain near chance across all runs and anatomical subsets.

### Stage 12: Montage, head-model and coupling robustness (Sec. 3.6; Tables S8--S9)
```bash
mapfile -t S < "$SUBS"

# Montage information across all 50 HCP-YA anatomies
for sub in "${S[@]}"; do
  python workflows/build_montage_subject.py \
    --subject "$sub" \
    --config configs/priority8_montage_value_v1.json \
    --hippocampal-root "$R/hcp_hippunfold_forward_v1_1" \
    --cortical-root "$R/hcp_forward_population_v3_1_r2" \
    --output "$R/priority8_montage_value_v1/subjects/$sub"
done

python workflows/summarize_montage_information.py \
  --config configs/priority8_montage_value_v1.json \
  --subject-root "$R/priority8_montage_value_v1/subjects" \
  --subjects "${S[@]}" \
  --output "$R/priority8_montage_value_v1/summary"

# Head-model perturbations across the 8 representative anatomies listed in
# configs/priority9_head_model_uncertainty_v1.json
HEAD_SUBS=(100610 110613 135730 175338 304727 567052 749058 987983)
for sub in "${HEAD_SUBS[@]}"; do
  python workflows/build_head_model_subject.py \
    --subject "$sub" \
    --config configs/priority9_head_model_uncertainty_v1.json \
    --hippocampal-root "$R/hcp_hippunfold_forward_v1_1" \
    --cortical-root "$R/hcp_forward_population_v3_1_r2" \
    --bem-root "$R/hcp_bem_v3_1" \
    --output "$R/priority9_head_model_uncertainty_v1/subjects/$sub"
done

python workflows/summarize_head_model_uncertainty.py \
  --config configs/priority9_head_model_uncertainty_v1.json \
  --subject-root "$R/priority9_head_model_uncertainty_v1/subjects" \
  --subjects "${HEAD_SUBS[@]}" \
  --fem-report "$R/nyhead_cortical_resolution_benchmark.json" \
  --output "$R/priority9_head_model_uncertainty_v1/summary"

python workflows/run_distribution_coupling.py \
  --config configs/distribution_coupling_robustness_v1.json \
  --output "$R/distribution_coupling_robustness_v1"
```

### Stage 13: Figure regeneration (Figs. 1--6 and Online Resource Figs. S1--S5)

Export the representative subject geometry bundle from your local HCP-YA derivatives
(subject `100610`; subject anatomical surfaces are not redistributed in the repository),
then render all main and supplementary figures as vector PDF and 450-DPI PNG:

```bash
python scripts/export_subject_geometry.py \
  --subject 100610 \
  --hippunfold-root "$R/hippunfold_v2" \
  --bem-root "$R/hcp_bem_v3_1" \
  --forward-root "$R/hcp_hippunfold_forward_v1_1" \
  --legacy-root "$R/hcp_forward_population_v3_1_r2" \
  --output "$R/figures/geometry_100610.npz"

python scripts/plot_figures.py \
  --derivatives-root "$R" \
  --montage-config configs/priority8_montage_value_v1.json \
  --geometry-npz "$R/figures/geometry_100610.npz" \
  --output-dir "$R/figures" \
  --dpi 450
```

- **Figure-to-stage mapping:** `Fig1` and `Fig2` (Stages 1, 12, 13); `Fig3` (Stages 2, 3);
  `Fig4` (Stages 4, 7); `Fig5` (Stages 5, 6, 10); `Fig6` (Stages 9, 10); `FigS1` (Stage 2);
  `FigS2`--`FigS4` (Stage 12); `FigS5` (Stages 8, 9, 10).
- Omitting `--geometry-npz` regenerates all nine quantitative figures (`Fig3`--`Fig6`,
  `FigS1`--`FigS5`) directly from Stages 2--12 outputs and skips `Fig1`--`Fig2`.

## 5. Data-use boundaries and determinism

- Original neuroimaging and clinical intracranial recordings are obtained under their
  applicable archive/investigator access conditions (`DATA_ACCESS.md`) and are not
  redistributed here. `configs/hcp_ya_50_subjects.txt` contains only the 50 public
  6-digit HCP-YA identifiers with no demographic or restricted phenotypic fields.
- Random seeds are fixed inside each configuration JSON and analysis script. Exact
  last-digit floating-point values may vary slightly across BLAS/LAPACK or
  FreeSurfer/HippUnfold builds, while population medians, 95% percentile bootstrap
  intervals and Holm-corrected test decisions are deterministic given the derived
  forward bundles.
