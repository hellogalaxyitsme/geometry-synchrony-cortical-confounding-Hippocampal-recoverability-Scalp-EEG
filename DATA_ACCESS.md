# Source data requirements

The workflows require five external resources. None is redistributed in this code repository.

1. **Human Connectome Project Young Adult structural data** (T1w/T2w and FreeSurfer
   derivatives), obtained under the HCP Open Access Data Use Terms
   (`https://www.humanconnectome.org/`).
2. **OpenNeuro ds004752**, simultaneous scalp EEG and intracranial EEG during a verbal
   working-memory task, DOI `10.18112/openneuro.ds004752.v1.0.1`.
3. **Koessler/Ternisien simultaneous scalp EEG and SEEG mesial-event recordings**
   (`DataBase_BrainTopo`), publicly released on Mendeley Data under DOI
   `10.17632/8wz3wvm9y5.2` (7 patients, 9 mesial temporal networks; extracting all
   512-sample event rows yields 1,945 events, of which 5 exceed the $150~\mu\text{V}$
   peak-amplitude artifact threshold, leaving 1,940 retained events and 780 held-out
   late-40\% test events).
4. **Intracerebral stimulation EEG and SEEG resource**, available through its OSF/EBRAINS
   record, DOI `10.17605/OSF.IO/WSGZP`, under the record's licence and access conditions.
5. **New York Head (`sa_nyhead.mat`)**, publicly available at
   `https://www.parralab.org/nyhead/`, used solely for the cortical-only FEM context
   report (`nyhead_cortical_resolution_benchmark.json`) referenced in Stage 12.

Source neuroimaging and clinical datasets are not redistributed in this repository.
Anonymized aggregate contrast tables (`results/paired_contrasts_all_44.csv`) are included
so reviewers can inspect all 44 Holm-corrected patient-paired statistical contrasts
directly without regenerating intermediate clinical files. Workflow entry points accept
explicit local paths (`--config`, `--output`, `--forward-root`, etc.) so authorized users
can work with data obtained under the applicable source terms. Missing controlled inputs
raise a clear `FileNotFoundError` identifying the required path.

## Example local layout

| Prefix | Contents |
| --- | --- |
| `source_data/hcp_ya/` | HCP Young Adult structural inputs |
| `source_data/ds004752/` | OpenNeuro ds004752 release |
| `source_data/mesial_eeg_seeg/DataBase_BrainTopo/` | Mendeley Data `10.17632/8wz3wvm9y5.2` MAT files |
| `source_data/ccepcoreg/` | OSF/EBRAINS `10.17605/OSF.IO/WSGZP` release |
| `source_data/nyhead/sa_nyhead.mat` | New York Head MATLAB forward archive |
| `derivatives/` | intermediate analysis products (`$HIPP_DERIVATIVES_ROOT`) |
| `results/` | compact anonymized aggregate outputs |
