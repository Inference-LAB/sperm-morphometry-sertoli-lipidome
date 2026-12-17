# Data Directory Overview & Variable Dictionary

## 1. Raw Source Cohorts (`data/raw/`, excluded from Git tracking)

Raw image archives and original clinical CSVs are hosted permanently at their primary repositories and are intentionally omitted from Git version control (~360 MB total). Running `python src/01_fetch_audit_data.py` followed by `python src/02_audit_datasets.py` automatically downloads and extracts all cohorts into `data/raw/`:

| Cohort | Modality & Content | Raw Sample Count | Upstream Identifier |
| :--- | :--- | :--- | :--- |
| **HuSHeM** | Brightfield 1000x oil-immersion RGB head crops (131 x 131 px), 4 WHO classes | 216 images | Mendeley Data DOI: `10.17632/tt3yj2pf38.3` |
| **MHSMA** | Unstained Hoffman modulation contrast grayscale crops (128 x 128 px), 4 decoupled compartment labels | 1,540 images | Mendeley Data DOI: `10.17632/hjygss6sw2.2` |
| **SMIDS** | Stained spermatozoan RGB patches (`Normal_Sperm`, `Abnormal_Sperm`, plus 974 `Non-Sperm` excluded by design) | 2,026 sperm (3,000 total) | Mendeley Data DOI: `10.17632/6xvdhc9fyb.1` |
| **VISEM** | Paired 23 sperm FA / 15 serum phospholipid FA gas chromatography tables, 8 hormones, WHO & SCSA metrics | 85 men (n = 84 with abstinence) | Zenodo DOI: `10.5281/zenodo.2640506` |
| **VISEM-Tracking** | Sample phase-contrast wet-prep frames audited for optical pixel resolution bounds | Sample frames (17-26 px heads) | Zenodo DOI: `10.5281/zenodo.7293726` |

## 2. Tracked Processed Datasets (`data/processed/`)

All derived quantitative tables required to reproduce statistical tests, regressions, publication figures, and manuscript tables without re-downloading raw images are included directly in `data/processed/`:

### `hushem_morphometry.csv` (216 rows x 100 columns), `mhsma_morphometry.csv` (1,540 rows x 105 columns), `smids_morphometry.csv` (2,026 rows x 100 columns)
- **Identifiers & Labels:** `cohort`, `sample_id`, `file_path` (HuSHeM/SMIDS), `label_class`, `split`/`split_idx` (MHSMA train/val/test), `y_acrosome`, `y_head`, `y_vacuole`, `y_tail`, `profile_code` (MHSMA 4-compartment profile).
- **Quality Control & Orientation:** `seg_ok`, `touches_border`, `other_cell`, `polarity_src` (`tail_vector` vs intensity fallback), `tail_vs_int_agree`, `qc_pass` (2,804 total retained: 181 HuSHeM, 1,215 MHSMA, 1,408 SMIDS), `qc_strict`, `qc_fail_reason`.
- **Global & Longitudinal AP Morphometry:** `area_px`, `perimeter_px`, `major_axis_px`, `minor_axis_px`, `equiv_diam_px`, `aspect_ratio`, `eccentricity`, `circularity`, `solidity`, `ap_length_px`, `max_width_px`, `s_at_max_width` (AP location in `[-1, +1]`), `ant_width_ratio` (`W(+0.6)/W_max`), `post_width_ratio` (`W(-0.6)/W_max`), `pyriform_tapering_idx` (`PTI`), `anterior_area_frac`, `anterior_centroid_shift`.
- **Bilateral Midline & Phase-Locked EFA Harmonics (`H = 20`, stored up to order 10):** `midline_dev_rms`, `basal_neck_offset_norm`, `anterior_lateral_skew`, `efa_recon_rmse`, `bai_total`, `bai_high`, `bai_low_n1_3`, `bai_mid_n4_12`, `sym_shape_energy_n2_6`, `asym_shape_energy_n2_6`, `efa_a1..d10`.
- **Internal Acrosome-Chromatin & White Top-Hat Vacuole Compartment Metrics:** `int_mean_raw`, `int_cv`, `int_iqr_z`, `int_entropy`, `int_lap_rms`, `vac_bright_frac`, `vac_dark_frac`, `vac_tophat_frac`, `vac_tophat_p95_z`, `bth_tophat_p95_z`, `ant_mean_z`, `eq_mean_z`, `post_mean_z`, `ant_p90_z`, `post_p10_z`, `ant_post_z_diff` (`Z_AP`), `ant_post_raw_contrast`, `ant_wth_p95_z`, `post_wth_p95_z`.

### `hushem_morphospace_pca.csv` (181 rows x 9 columns) & `smids_projected_pca.csv` (1,408 rows x 9 columns)
- Standardized EFA harmonic principal component coordinates (`PC1`..`PC4`) computed across `qc_pass = 1` HuSHeM cells (`06_analyze_morphospace.py`) with direct out-of-cohort projection for SMIDS cells.

### `visem_integrated_85.csv` (85 rows x 119 columns)
- Merged subject-level table (`ID = 1..85`) uniting baseline covariates (`Age`, `Body mass index`, `Abstinence time`), WHO structural outcomes (`Normal_Pct`, `Head_Defects_Pct`, `Midpiece_Neck_Defects_Pct`, `Tail_Defects_Pct`, `Cytoplasmic_Droplet_Pct`, `TZI`), SCSA chromatin indices (`HDS_Pct`, `DFI_Pct`), conventional semen quality (`Prog_Motility_Pct`, `Vitality_Pct`, `Total_Count_M`), 23 spermatozoal & 15 serum fatty acids, derived lipid biomagnification/fluidity indices (`Sperm_DHA_to_SFA`, `Sperm_n3_to_n6`, `Sperm_Serum_DHA_Ratio`, `Testicular_DHA_Enrich_Resid`), and Sertoli/Leydig endocrine ratios (`InhibinB_to_FSH`, `FAI_T_to_SHBG`, `T_to_LH`, `Log_Seminal_AMH`, `Log_Seminal_to_Serum_AMH`). Note `ID = 24` lacks reported abstinence duration (`n = 84` complete adjusted cases) and `ID = 22` has low total spermatozoal FA sum (57.40%, audited in exclusion sensitivity runs).
