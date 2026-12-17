# Sub-Compartmental Geometric Morphometry, Fluctuating Asymmetry, and Sertoli-Lipidome Determinants of Human Spermatozoa

**Target Journal:** *Annals of Anatomy - Anatomischer Anzeiger* (Elsevier)  
**Recommended GitHub Repository Slug:** `sperm-morphometry-sertoli-lipidome`

This repository contains the reproducible image-morphometry pipeline, derived feature tables, statistical audit outputs, publication figures, and verified bibliography database for our multi-cohort human spermatozoan anatomy study.

---

## Study Architecture

- **Pillar A (Polarity-Aligned Geometric Morphometry Across Modalities, `N = 3,782` images; `n = 2,804` QC-pass single spermatozoa):**
  - Anchors spermatozoan head orientation directly to pericellular flagellar tail vectors (`97.45%` to `99.15%` anchor rate), resolving 180-degree acrosome-base polarity ambiguity without relying on stain brightness.
  - Decomposes outlines via anterior-apex phase-locked Elliptic Fourier Analysis (`H = 20`), longitudinal chord-width tapering ratios (`PTI`), symmetric vs antisymmetric fluctuating asymmetry harmonics, and interior white top-hat vacuole craters across brightfield stained smears (`HuSHeM`, `SMIDS`) and oblique Hoffman modulation contrast (`MHSMA`).
  - Benchmarks automated masks against independent GrabCut segmentations (`n = 60`), tests `+15 deg` spatial rotation and photometric jitter repeatability (`ICC(2,1)`, `n = 120`), and audits QC attrition bias (`chi-square`).

- **Pillar B (Blood-Testis Lipid Remodeling & Sertoli-Leydig Endocrine Mapping in `VISEM`, `n = 85` men):**
  - Quantifies selective lipid partitioning across 13 matched spermatozoal and serum phospholipid fatty acids (e.g., `3.60x` DHA enrichment vs `0.18x` linoleic acid exclusion).
  - Tests age-, BMI-, and abstinence-adjusted partial Spearman associations (`n = 84`, Benjamini-Hochberg FDR across 170 pairs), HC3 multivariable models (`Max VIF = 2.01`), and low-yield sensitivity stability against WHO head, midpiece/neck, tail, cytoplasmic droplet, TZI, and SCSA chromatin/DNA fragmentation (`HDS`, `DFI`) endpoints.
  - Demonstrates selective endocrine coupling of Sertoli epithelial biomarkers (`Inhibin B`, `FSH`, `Inhibin B/FSH`, `log10 Seminal AMH`, `Seminal/Serum AMH`) versus null bioavailable Leydig androgenic coupling (`FAI`, `T/LH`) to intrinsic serum-adjusted sperm DHA incorporation.

---

## Repository Structure

```text
sperm-morphometry-sertoli-lipidome/
|-- README.md
|-- requirements.txt
|-- LICENSE
|-- CITATION.cff
|-- .gitignore
|-- .gitattributes
|-- docs/
|   |-- study_protocol.md                       # Pre-specified H1-H3 hypotheses & QC thresholds
|   |-- literature_review.md                    # Anatomical research gap analysis
|   |-- clean_references.json                   # 62 CrossRef/OpenAlex-verified Elsevier citations
|   |-- final_verified_references.json
|   `-- verified_references.json
|-- data/
|   |-- README.md                               # Cohort DOIs & processed CSV variable dictionary
|   |-- raw/                                    # [gitignored] Downloaded automatically via src/01_fetch_audit_data.py
|   `-- processed/                              # 6 derived morphometric, PCA, and VISEM integration CSVs
|       |-- hushem_morphometry.csv
|       |-- mhsma_morphometry.csv
|       |-- smids_morphometry.csv
|       |-- hushem_morphospace_pca.csv
|       |-- smids_projected_pca.csv
|       `-- visem_integrated_85.csv
|-- src/
|   |-- 01_fetch_audit_data.py                  # Downloads HuSHeM, MHSMA, SMIDS, VISEM, and VISEM-Tracking samples
|   |-- 01b_fetch_visem_tracking_coords.py      # Fetches optical resolution benchmark coordinates
|   |-- 02_audit_datasets.py                    # Archive extraction & raw dataset dimensionality audit
|   |-- 04_extract_sperm_morphometry.py         # Tail-anchored segmentation, EFA (H=20), PTI, BAI, top-hat extraction
|   |-- 05_validate_morphometry.py              # GrabCut benchmark (n=60), ICC perturbation test (n=120), QC bias audit
|   |-- 06_analyze_morphospace.py               # HuSHeM PERMANOVA/BIC/silhouette, SMIDS replication, MHSMA 4-block models
|   |-- 07_analyze_visem_lipid_endocrine.py     # VISEM biomagnification, partial Spearman FDR, and HC3 models
|   |-- 07b_analyze_endocrine_lipid_bridge.py   # Sertoli vs Leydig -> intrinsic DHA coupling analysis
|   |-- 08_generate_publication_figures.py      # Generates Figures 1-5 at 300 DPI
|   |-- 09_verify_references.py                 # CrossRef / OpenAlex DOI resolution
|   |-- 09b_verify_exact_titles.py              # Exact title & metadata verification
|   `-- 09c_clean_reference_db.py               # Disambiguated Harvard Author-Date formatter
`-- results/
    |-- EXPERIMENT_REPORT.md                    # Quantitative synthesis of validated experimental tables
    |-- tables/                                 # 14 publication statistical CSV tables (Tables 1-9/subtables)
    |-- figures/                                # 5 publication 300-DPI multi-panel figures (Figures 1-5)
    `-- qc/                                     # Representative visual audit & QC pass/fail panels
```

---

## Quickstart & Reproducibility

### 1. Environment Setup (Python 3.11+)
```bash
pip install -r requirements.txt
```

### 2. Reproducing Statistical Tables & Figures Directly from Included Processed Data
Because all derived morphometric tables and integrated VISEM CSVs are provided in `data/processed/`, you can reproduce downstream morphospace tests, endocrine-lipidome coupling analyses, and publication figures immediately without downloading the ~360 MB of raw microscopy images:

```bash
python src/06_analyze_morphospace.py
python src/07_analyze_visem_lipid_endocrine.py      # Requires data/raw/visem_meta/ CSVs if regenerating visem_integrated_85.csv
python src/07b_analyze_endocrine_lipid_bridge.py
python src/08_generate_publication_figures.py
```

*(Note: `07_analyze_visem_lipid_endocrine.py` reads the VISEM tabular CSVs fetched by `01_fetch_audit_data.py` to build `data/processed/visem_integrated_85.csv`, whereas `07b_analyze_endocrine_lipid_bridge.py` reads `data/processed/visem_integrated_85.csv` directly.)*

### 3. Full End-to-End Reproduction from Raw Public Datasets
```bash
python src/01_fetch_audit_data.py
python src/02_audit_datasets.py
python src/04_extract_sperm_morphometry.py
python src/05_validate_morphometry.py
python src/06_analyze_morphospace.py
python src/07_analyze_visem_lipid_endocrine.py
python src/07b_analyze_endocrine_lipid_bridge.py
python src/08_generate_publication_figures.py
```

---

## Source Datasets & DOIs
- **HuSHeM** (Shaker et al., 2017): [https://doi.org/10.17632/tt3yj2pf38.3](https://doi.org/10.17632/tt3yj2pf38.3)
- **MHSMA** (Javadi & Mirroshandel, 2019; derived from HSMA-DS): [https://doi.org/10.17632/hjygss6sw2.2](https://doi.org/10.17632/hjygss6sw2.2)
- **SMIDS** (Ilhan et al., 2020): [https://doi.org/10.17632/6xvdhc9fyb.1](https://doi.org/10.17632/6xvdhc9fyb.1)
- **VISEM** (Haugen et al., 2019): [https://doi.org/10.5281/zenodo.2640506](https://doi.org/10.5281/zenodo.2640506)
- **VISEM-Tracking** (Phase-contrast video sample coordinates): [https://doi.org/10.5281/zenodo.7293726](https://doi.org/10.5281/zenodo.7293726)

## License & Ethics
This secondary analysis used exclusively publicly archived, previously anonymized datasets without custom human recruitment or animal experimentation. Original analytical code is licensed under the MIT License ([LICENSE](LICENSE)); third-party source datasets retain their original upstream repository licenses.
