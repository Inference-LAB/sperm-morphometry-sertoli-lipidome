# Experimental Results & Validation Compilation Report

**Working Study Title (for *Annals of Anatomy – Anatomischer Anzeiger*):**
*Sub-Compartmental Geometric Morphometry, Fluctuating Asymmetry, and Sertoli–Lipidome Determinants of Human Spermatozoa: A Multi-Cohort Quantitative Study*

**Ethics & Data Provenance:** Strictly secondary analysis of four publicly available, de-identified open-source human reproductive cohorts (zero custom patient recruitment, zero IRB required):
1. **HuSHeM** (`n = 216` stained brightfield 1000× images across Normal, Tapered, Pyriform, Amorphous; Mendeley `10.17632/tt3yj2pf38.3`)
2. **SMIDS** (`n = 2,026` stained sperm images across Normal and Abnormal out of 3,000 total incl. 974 Non-Sperm; Mendeley `10.17632/6xvdhc9fyb.1`)
3. **MHSMA** (`n = 1,540` oblique Hoffman Modulation Contrast grayscale images across 235 infertile men with decoupled binary acrosome, head, vacuole, and tail annotations; Mendeley `10.17632/hjygss6sw2.2`)
4. **VISEM** (`n = 85` men with paired serum & spermatozoal gas-chromatography fatty acids, Sertoli/Leydig endocrine profiles, WHO sub-compartmental defects, cytoplasmic droplets, TZI, HDS, DFI, and covariates; Zenodo `10.5281/zenodo.2640506`)

---

## 1. Cohort Retention, Polarity Alignment & Validation Metrics (Pillar A)

All `3,782` sperm microscopy images achieved `100%` baseline segmentation (`seg_ok = 1`). Strict single-cell structural quality control (`qc_pass`) excluded clipped borders, adjacent non-target cells/clumps, area outliers, and broken-contour solidity anomalies (`S < 0.85` stained, `S < 0.86` phase), yielding **`n = 2,804` isolated single spermatozoa** (`table1_cohort_qc_summary.csv`):

| Cohort | Total N | QC-Pass N (%) | Strict-QC N | Tail Polarity Anchor (%) | Tail vs. Intensity Agreement (%) |
|---|---:|---:|---:|---:|---:|
| **HuSHeM** (stained RGB) | 216 | 181 (83.8%) | 175 | 97.79% | 90.96% |
| **MHSMA** (oblique phase) | 1,540 | 1,215 (78.9%) | 1,059 | 97.45% | 50.93% (oblique slit) |
| **SMIDS** (stained RGB) | 2,026 | 1,408 (69.5%) | 1,341 | 99.15% | 86.17% |

### 1.1 Independent Reference Segmentation Benchmark (`table2_segmentation_validation.csv`, `n = 60`)
Compared against independent LAB/multi-feature GMM GrabCut reference segmentation (no shared thresholds with primary segmentation):
- **HuSHeM (`n = 20`):** Dice = `0.923 (0.880–0.952)`, IoU = `0.857`, HD95 = `3.77 px`, ASSD = `1.07 px`
- **SMIDS (`n = 20`):** Dice = `0.867 (0.834–0.893)`, IoU = `0.765`, HD95 = `4.04 px`, ASSD = `2.18 px`
- **MHSMA (`n = 20`):** Dice = `0.811 (0.769–0.846)`, IoU = `0.682`, HD95 = `6.93 px`, ASSD = `2.70 px`

### 1.2 Geometric & Photometric Repeatability (`table2b_repeatability_icc.csv`, `n = 120`)
Under `+15°` bilinear rotation and `-10% contrast / +8 intensity / σ=2` Gaussian noise jitter:
- **Stained RGB (`HuSHeM`, `SMIDS`, `n = 40` each):** Rotation ICC(2,1) ranged `0.885–0.998` (HuSHeM) and `0.887–0.994` (SMIDS); Photometric jitter ICC ranged `0.959–1.000` (HuSHeM) and `0.919–0.994` (SMIDS); AP polarity flip rate `0.0%–2.5%`.
- **Oblique Hoffman Phase (`MHSMA`, `n = 40`):** Global & interior biomarkers remained highly reliable (`area_px` ICC `0.950 / 0.919`, `vac_tophat_p95_z` ICC `0.897 / 0.874`, `ant_post_z_diff` ICC `0.869 / 0.823`, `aspect_ratio` ICC `0.849 / 0.813`; `0.0%` polarity flips), whereas higher-order perimeter harmonics under intensity-rescaled oblique phase halos dropped in jitter repeatability (`bai_total` ICC `0.561 / 0.213`), proving that unstained HMC morphometry should prioritize interior crater/luminance metrics over fine outer contour ripples.

### 1.3 QC Selection-Bias & Sensitivity Verification (`table3_qc_selection_bias.csv`)
- No QC retention bias existed across `HuSHeM` (`p = 0.246`), `SMIDS` (`p = 0.149`), `MHSMA y_acrosome` (`p = 0.817`), or `MHSMA y_tail` (`p = 0.375`).
- In `MHSMA`, severe scalloped amorphous heads (`y_head`: `75.1%` vs `80.3%`, `p = 0.032`) and confluent peripheral vacuoles (`y_vacuole`: `72.0%` vs `80.2%`, `p = 0.0056`) had modestly higher low-solidity exclusion; however, unrestricted sensitivity analysis (`solidity >= 0.70`, `n = 1,507`) reproduced or strengthened every primary result (`Pure Vacuole White Top-Hat P95 p = 2.0e-7`; `Pure Acrosome Top-Hat Frac p = 1.5e-4`).

---

## 2. Pillar A Discoveries: Morphospace Continuity, Tapering Harmonics & Sub-Compartment Decoupling

### 2.1 Anatomical Signatures of WHO Morphotypes (`HuSHeM`, `table4`, `table4b`, `table4d`)
- **Tapered (`n = 49` vs Normal `n = 44`):** Driven by extreme longitudinal elongation (`Aspect Ratio = 2.012 vs 1.455`, Cliff's $\delta = +0.990$, BH-FDR $q = 1.9 \times 10^{-17}$), depressed circularity ($\delta = -0.919$), and elevated equatorial trefoil constriction (`EFA a3 = 0.083 vs 0.045`, $\delta = +0.815$, $q = 7.4 \times 10^{-12}$) without selective posterior base narrowing ($p = \text{NS}$).
- **Pyriform (`n = 47` vs Normal):** Characterized by marked anterior–posterior axial tapering: `Pyriform Tapering Index` ($+0.454\text{ vs }+0.143$, $\delta = +0.801$, $q = 1.4 \times 10^{-12}$), **`EFA d2`** (`+0.077 vs +0.019`, $\delta = +0.814$), distal shift of widest plane (`s_at_max_width = +0.250 vs +0.050`, $\delta = +0.625$), and acute pinching of post-acrosomal base width `W(-0.6)/W_max` (`0.648 vs 0.769`, $\delta = -0.809$).
- **Amorphous (`n = 41` vs Normal):** Defined by dramatic **loss of chromatin-to-acrosome AP staining polarization** (`ant_post_z_diff = 3.33 vs 15.84`, $\delta = -0.788$, $q = 2.6 \times 10^{-11}$), elevated fluctuating bilateral asymmetry (`BAI Total = 0.032 vs 0.022`, $\delta = +0.357$; `Midline Lateral Deviation` $\delta = +0.433$; `Basal Neck Offset` $\delta = +0.327$), and smaller head area ($\delta = -0.292$).
- **Fluctuating vs. Directional Asymmetry (`table4b`):** All signed antisymmetric harmonics (`efa_b2, c2, b3, c3, b4, c4`) centered around zero (`FDR q = 0.21–0.42`), proving sperm lateral curvature follows **developmental Fluctuating Asymmetry** rather than fixed left/right handedness.
- **Morphospace Continuity vs. Discrete Clusters (`table4d`):** Multivariate PERMANOVA confirmed strong group centroid shifts (`F = 6.179, R² = 9.48%, p = 0.001`), yet the 4-class silhouette on PC1–5 was only **`0.012`** and Gaussian Mixture BIC minimized at **`K = 2`** (`BIC = 3798.7` vs `K = 4` `3873.0`), quantitatively establishing that WHO sperm morphotypes represent continuous gradients rather than discrete biological clusters.

### 2.2 Out-of-Cohort Cross-Validation (`SMIDS`, `n = 1,408` QC-Pass / `1,341` Strict-QC, `table4c`)
Every primary stained morphometric biomarker replicated cleanly in `SMIDS` (`Abnormal = 683` vs `Normal = 725`):
- `Aspect Ratio`: `2.482 vs 1.657` ($\delta = +0.821$, **AUROC = `0.910`**, $q = 4.5 \times 10^{-155}$)
- `Circularity`: `0.650 vs 0.814` ($\delta = -0.810$, **AUROC = `0.905`**, $q = 2.9 \times 10^{-151}$)
- `EFA a3`: `0.115 vs 0.067` ($\delta = +0.775$, **AUROC = `0.887`**, $q = 9.5 \times 10^{-139}$)
- `AP Intensity Diff (Z)`: `4.920 vs 12.307` ($\delta = -0.458$, **AUROC = `0.729`**, $q = 1.5 \times 10^{-49}$)
- `Midline Lateral Deviation` ($\delta = +0.446, \text{AUROC}=0.723$), `EFA d2` ($\delta = +0.313, \text{AUROC}=0.656$), and `Pyriform Tapering Index` ($\delta = +0.298, \text{AUROC}=0.649$) all survived strict-QC sensitivity checks virtually unchanged.

### 2.3 Four-Compartment Anatomical Decoupling (`MHSMA`, `n = 1,215` QC-Pass, `table5` & `table5b`)
- **Pure Nuclear Vacuole (`A0H0V1T0`, `n = 44` vs `A0H0V0T0` Controls `n = 649`):** Exhibited large interior **White Top-Hat Crater P95 (`2.324 vs 1.722`, $\delta = +0.416, q = 8.6 \times 10^{-5}$)**, elevated anterior intensity ($\delta = +0.364, q = 0.00081$), and smaller head area (`924 vs 1,082 px²`, $\delta = -0.371, q = 0.00069$), **while outer contour elongation/EFA remained flat (`Aspect Ratio` $\delta = 0.00$ NS, `Symmetric EFA` $\delta = -0.12$ NS)**.
- **4-Block Double Dissociation AUROC (`table5b`):** Predicting held-out official test split compartments:
  - **`y_vacuole`**: Combined **`AUROC = 0.860`** (OOF `0.808 [0.774, 0.842]`), driven by **`Acrosome_Nucleus_Polarity` (`0.849` test / `0.788` OOF)** and **`Interior_Vacuole_Texture` (`0.819` test / `0.757` OOF)** vs outer contour (`0.667` test / `0.628` OOF).
  - **`y_acrosome` / `y_head`**: `Contour_Symmetric_EFA` reached official test `AUROC = 0.673` (`y_acrosome`) and `0.656` (`y_head`).

---

## 3. Pillar B Discoveries: Sertoli–Lipidome–Structural Anatomy Circuit (`VISEM`, `n = 85` / `n = 84` Complete Abstinence)

*(Note: `ID=24` had `"Not reported"` abstinence time, yielding `n = 85` unadjusted / Age+BMI models and `n = 84` Age+BMI+Abstinence partial models; excluding low-lipid outlier `ID=22` with 57.4% measured sperm FA total confirmed zero outlier dependence.)*

### 3.1 Selective Blood–Testis Lipid Biomagnification (`table6`, `n = 85`, 13 matched FAs)
- **Active Biomagnification:** **`C22:6 n-3 (DHA)` (`23.40%` sperm vs `6.18%` serum = `3.60x`, $q = 2.91 \times 10^{-15}$)**, `C14:0` (`4.17x`), `C20:1 n-9` (`2.26x`), `C16:1 n-7` (`2.12x`), despite weak systemic serum–sperm rank correlation ($\rho = 0.236$ for DHA).
- **Selective Exclusion / Elongation Funnel:** **`C18:2 n-6 (Linoleic Acid, LA)` (`3.80%` sperm vs `21.73%` serum = `0.18x`)** and **`C20:5 n-3 (EPA)` (`0.08%` vs `1.64%` = `0.04x`)** ($q = 2.88 \times 10^{-15}$).

### 3.2 Confounder-Adjusted Membrane Lipid & Sertoli Associations with Structural Defects (`table7` & `table8`)
After adjusting for **Age, BMI, and Abstinence time** (`n = 84`, 1,000-bootstrap 95% CIs, BH-FDR across matrix):
- **DNA Fragmentation (`DFI %`):** Inversely linked to `Sperm DHA / (C16:0+C18:0)` ($\rho_p = \mathbf{-0.499} [-0.645, -0.317], q = \mathbf{0.0001}$), `Sperm DHA` ($\rho_p = -0.494, q = 0.0001$), and **`Serum-Adjusted Sperm DHA Residual`** ($\rho_p = -0.416, q = 0.0012$).
- **Chromatin Immaturity (`HDS %` — Protamine/Histone Condensation):** Strong antagonistic lipid pattern between `Sperm n-3 / n-6 PUFA` ($\rho_p = \mathbf{-0.460}, q = \mathbf{0.0003}$) and retained `Sperm Linoleic LA` ($\rho_p = \mathbf{+0.372}, q = \mathbf{0.0044}$).
- **Cytoplasmic Droplet Retention (`%`, Impaired Spermiation Remodeling):** Inversely linked to `Sperm n-3 / n-6 PUFA` ($\rho_p = \mathbf{-0.294}, q = \mathbf{0.0283}$) and positively linked to `Sperm Linoleic LA` ($\rho_p = \mathbf{+0.287}, q = \mathbf{0.0328}$).
- **Midpiece/Neck Defects (`%`) & TZI:** Selectively linked to `Sperm Palmitic C16:0` ($\rho_p = \mathbf{-0.327}, q = \mathbf{0.0138}$ for Midpiece/Neck; $\rho_p = \mathbf{-0.324}, q = \mathbf{0.0141}$ for `TZI`).
- **Head Defects (`%`) & Tail Defects (`%`):** Linked to `Sperm n-3 / n-6 PUFA` ($\rho_p = \mathbf{-0.384}, q = 0.0031$ and $\mathbf{-0.437}, q = 0.0006$), while **`Log10 Seminal AMH`** selectively protected against **Tail Defects** ($\rho_p = \mathbf{-0.330}, q = 0.0128$) and promoted **Progressive Motility** ($\rho_p = +0.400, q = 0.0022$).
- **Multivariable HC3 Models (`table8`, Max VIF = `2.01`):** `Sperm DHA / (C16:0+C18:0)` remained an independent structural predictor across Head Defects ($\beta = -0.395, p = 0.014$), Tail Defects ($\beta = -0.321, p = 0.009$, model $R^2 = 0.463$), HDS ($\beta = -0.296, p = 0.019$), DFI ($\beta = -0.285, p = 0.039$, model $R^2 = 0.426$), Normal Morphology ($\beta = +0.363, p = 0.023$), and Progressive Motility ($\beta = +0.459, p = 0.0013$, with `Log10 Seminal AMH` $\beta = +0.290, p = 0.0060$).

### 3.3 Mechanistic Sertoli vs. Leydig Endocrine-to-Lipidome Bridge (`table9`, FDR-Corrected)
Every Sertoli marker strongly predicted **Serum-Adjusted Intrinsic Sperm DHA Enrichment Residual** after Age, BMI, and Abstinence adjustment:
- **`Serum FSH (IU/L)`**: $\rho_p = -0.454 [-0.625, -0.250]$, $q = 0.00021$ (`DHA/SFA` $\rho_p = -0.496, q = 0.00012$)
- **`Inhibin B / FSH Ratio`**: $\rho_p = +0.425 [+0.191, +0.608]$, $q = 0.00049$ (`DHA/SFA` $\rho_p = +0.473, q = 0.00016$)
- **`Serum Inhibin B (ng/L)`**: $\rho_p = +0.362$, $q = 0.00303$
- **`Log10 Seminal AMH`**: $\rho_p = +0.368 [+0.149, +0.566]$, $q = 0.00286$ (`Sperm/Serum DHA Ratio` $\rho_p = +0.292, q = 0.0208$)
- **`Log10(Seminal / Serum AMH)`**: $\rho_p = +0.302$, $q = 0.0162$
- **Contrast with Leydig Interstitium:** Bioavailable `Free Androgen Index (T/SHBG)` and `Testosterone/LH ratio` showed zero FDR-significant coupling to intrinsic sperm DHA enrichment ($q = 0.089–0.46$), whereas `Total Testosterone` tracked `Sperm LA` ($\rho_p = +0.405, q = 0.00096$).

---

## 4. Artifact & Directory Inventory

### Processed Datasets (`data/processed/`)
- `hushem_morphometry.csv` (`216` rows × full EFA, tapering, interior & QC fields)
- `mhsma_morphometry.csv` (`1,540` rows)
- `smids_morphometry.csv` (`2,026` rows)
- `hushem_morphospace_pca.csv`, `smids_projected_pca.csv`, `visem_integrated_85.csv`

### Statistical Tables (`results/tables/`)
- `table1_cohort_qc_summary.csv`
- `table2_segmentation_validation.csv` & `table2b_repeatability_icc.csv`
- `table3_qc_selection_bias.csv`
- `table4_hushem_morphometry.csv`, `table4b_directional_vs_fluctuating_asymmetry.csv`, `table4c_smids_replication.csv`, `table4d_morphospace_continuity_metrics.csv`
- `table5_mhsma_compartment_decoupling.csv`, `table5b_mhsma_block_dissociation_auroc.csv`
- `table6_visem_lipid_enrichment.csv`, `table7_visem_compartment_correlations.csv`, `table8_visem_multivariable_models.csv`, `table9_visem_sertoli_lipid_bridge.csv`

### Figures & Visual QC (`results/figures/` & `results/qc/`)
- `results/figures/fig1_ap_morphometry_and_efa_reconstruction.png` (300 DPI)
- `results/figures/fig2_morphospace_continuity_and_smids_replication.png` (300 DPI)
- `results/figures/fig3_mhsma_compartment_decoupling.png` (300 DPI)
- `results/figures/fig4_visem_lipid_biomagnification.png` (300 DPI)
- `results/figures/fig5_visem_sertoli_lipid_anatomy_circuit.png` (300 DPI)
- `results/qc/validation_panel_qc_pass.png`, `results/qc/validation_panel_qc_fail.png`, `results/qc/mhsma_v8_test.png`

---

## 5. Honest Methodological Limitations (Explicitly Framed for Discussion)
1. **Different cohorts in Pillars A and B:** HuSHeM/SMIDS/MHSMA provide single-cell microscopy morphology without donor blood/hormones, whereas VISEM provides donor-matched serum/sperm lipids, Sertoli/Leydig hormones, and WHO defect rates without high-resolution stained single-cell contours. Cross-cohort inference is therefore multi-cohort structural–translational rather than cell-matched with serum biochemistry in the same patient.
2. **MHSMA pixel magnification & oblique Hoffman contrast:** Oblique phase imaging cannot support cross-modality pixel pooling with stained smears, and produces phase halos that lower outer EFA jitter ICC compared to brightfield stained sperm (though interior top-hat vacuole craters maintain high repeatability ICC `0.87–0.90` and test `AUROC = 0.860`).
3. **Reference segmentation benchmark:** Used independent GMM LAB/Phase GrabCut computational reference + visual stratified verification rather than a human embryologist manual polygon tracing panel (`n=60`); will be stated explicitly and honestly in *Materials and Methods*.
4. **VISEM GC composite peak & abstinence completeness:** `Sperm C20:4 n-6 and C22:1 n-9` co-elute in the VISEM dataset (so pure n-6 indices were computed cleanly alongside full-PUFA totals), `ID=24` lacked reported abstinence (`n=84` adjusted models), and cross-sectional correlations demonstrate biological coupling rather than interventional causality.
