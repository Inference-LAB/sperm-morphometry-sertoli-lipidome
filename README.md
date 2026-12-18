# Cross-Species Veterinary Gamete Morphomechanics, Lipidome Remodeling, and Sorting Dissociation

This repository provides the reproducible computational pipeline, derived feature datasets, flow-cytometric/lipidomic/proteomic summary tables, QC validation montages, and CrossRef/DataCite/Zenodo-verified reference registry supporting our veterinary theriogenology multi-cohort study (`src/19` through `src/24`), alongside the original human-cohort image segmentation and VISEM pipeline (`src/01` through `src/09c`).

All analyses in the veterinary pipeline (`src/19` to `src/24`) are strictly restricted to domesticated farm livestock, companion mammals, farmed poultry, and hatchery salmonids (*Bos taurus*, *Sus scrofa*, *Canis lupus familiaris*, *Equus caballus*, *Equus asinus*, *Ovis aries*, *Oryctolagus cuniculus*, *Gallus gallus*, and *Salmo trutta*). Unpublished manuscript documents (`manuscript/`, `*.docx`, `.pdf`) are intentionally kept out of version control.

---

## Veterinary Pipeline Modules (`src/19` to `src/24`)

1. **Dual-Rig Domestic EFA Morphometry & Farmed Allometry (`src/20_extract_boar_bull_morphometry.py`, `src/13_extract_comparative_morphometry.py`)**
   - Extracts `n = 4,190` flagellum-anchored Elliptic Fourier (`H = 20`) sperm head contours across Rig A fixed brightfield (*Bos taurus* `n = 1,029`, *Canis lupus familiaris* `n = 592`) and Rig B 20x negative phase (*Bos taurus* `n = 1,354`, *Sus scrofa* `n = 1,215`).
   - Re-uses `04_extract_sperm_morphometry.py`, `05_validate_morphometry.py`, and `06_analyze_morphospace.py` for GrabCut benchmarking, 15-degree rotation repeatability (`ICC`), within-rig PERMANOVA/AUROC, and bilateral fluctuating asymmetry vs. chiral null audits (`0/6` chiral shifts; cross-rig bull midline invariance).
   - Evaluates `22` strictly domestic vertebrate taxa from SpermTree alongside `640` hatchery *Salmo trutta* cells (`16` paired males across `8 °C` vs. `13 °C` Stokes head drag).

2. **Bovine Microfluidic vs. Density-Gradient Sorting, SCSA Cytometry, Holstein X/Y & Rooster Cryopreservation (`src/21_analyze_veterinary_scsa_casa_ivf.py`)**
   - Decodes `36` raw binary FCS2.0 `.LMD` list-mode cytometry files (`346,770` gated bovine sperm nuclei), `3,800` lesion-scored morphology cells across `18` CSV matrices, normalized 30-min CASA kinetics, and `12` dye-swapped competitive IVF trials (`735` oocytes, `420` monospermic zygotes) comparing Frozen-Thawed, BoviPure gradient, and VetCount Harvester microfluidic sorting.
   - Evaluates `80` sex-sorted Holstein bull straws across two- vs. three-fraction BSA/egg-white albumin protocols and X- (`upper`) vs. Y-enriched (`lower`) layers.
   - Quantifies ethylene glycol (`1%–3%`) dose-response and malondialdehyde (MDA) to motility/VSL collapse (`rho = -0.875`) prior to DNA damage across `30` Gaga rooster (*Gallus gallus*) cryo-vials.

3. **Equine Alkyl-Ether Lipidomics, Livestock PUFA Partitioning & Multi-Proteomics (`src/22_analyze_veterinary_lipidome_proteome.py`)**
   - Analyzes `168` endogenous isotope-corrected equine sperm phospholipids (plus cholesterol/desmosterol and exogenous-standard filtering) across `6` paired high- vs. low-fluidity stallions using centered log-ratio (`CLR`) transforms, alongside Sumbawa vs. Warmblood stallion GC-MS breed metabolomics.
   - Collates domestic FAME plasticity (donkey sperm vs. erythrocyte reference, rabbit, ram, boar, broiler testis), livestock-only seminal fluid PLA2 hydrolysis and fLPC (`Sus scrofa`, *Equus caballus*, *Bos taurus*), and functional enrichment across `2,805` donkey sperm / `491` seminal plasma proteins and `1,373` bovine cryopreservation proteins (`84` DAPs).

4. **Figure Rendering & Bibliographic Verification (`src/23_generate_theriogenology_figures.py`, `src/24_verify_theriogenology_refs.py`)**
   - Generates 5 publication 300-DPI multipanel figures (`results/figures/fig1_therio_*.png` to `fig5_therio_*.png`).
   - Resolves verified metadata and DOIs via CrossRef, Zenodo, DataCite, and local JATS XML headers (`docs/therio_verified_references.json`).

---

## Reproducing Veterinary Analyses

```bash
pip install -r requirements.txt

# 1. Fetch open-access veterinary & aquaculture datasets into data/raw/veterinary/
python src/19_fetch_veterinary_datasets.py

# 2. Extract Rig A & Dual-Rig EFA morphometry (exports data/processed/ & results/tables/)
python src/13_extract_comparative_morphometry.py
python src/20_extract_boar_bull_morphometry.py

# 3. Run bovine SCSA/CASA/IVF, Holstein X/Y, Gaga rooster, trout, lipidomics & proteomics
python src/21_analyze_veterinary_scsa_casa_ivf.py
python src/22_analyze_veterinary_lipidome_proteome.py

# 4. Generate 300-DPI figures and verify references
python src/23_generate_theriogenology_figures.py
python src/24_verify_theriogenology_refs.py
```

---

## Veterinary Data Sources & DOIs
- **Dairy Bull & Canine Spermatozoa Micrographs (Rig A):** Zenodo `10.5281/zenodo.24164682` (`10.1016/j.theriogenology.2026.118309`)
- **Dairy Bull & Boar Negative-Phase Micrographs (Rig B):** Zenodo `10.5281/zenodo.15388185` and `10.5281/zenodo.15388155`
- **Bovine Microfluidic vs. BoviPure Sorting, SCSA & Competitive IVF:** Zenodo `10.5281/zenodo.8089418` (`10.1016/j.theriogenology.2023.06.019`)
- **Holstein X/Y Albumin-Sedimentation Cryosurvival:** Zenodo `10.5281/zenodo.21634301`
- **Gaga Rooster Cryopreservation & MDA Assay:** Zenodo `10.5281/zenodo.25179149`
- **Equine Membrane Fluidity Lipidomics & Sterols:** Figshare `10.3389/fcell.2021.772254.s003` (`10.3389/fcell.2021.772254`)
- **Sumbawa vs. Warmblood Stallion GC-MS Metabolomics:** Figshare `10.6084/m9.figshare.33656032.v1`
- **Donkey Sperm & Seminal Plasma Proteomics:** Zenodo `10.5281/zenodo.18849341`
- **Bovine Cryopreservation Proteomics:** `10.3389/fanim.2026.1781535` (Figshare 32032500 / 32032506 / 32032509)
- **Livestock Seminal PLA2 (`10.1371/journal.pone.0264675`), Donkey FAME (`10.3390/ani13010008`), Rabbit n-3 (`10.1155/2019/3279670`), Ram Fish Oil (`PMCID: PMC4204194`), Boar n-3/PSO/Zinc (`10.1186/s12944-016-0193-8`, `10.3390/vetsci13111252`, `10.5281/zenodo.15129722`), Broiler Flaxseed (`10.1016/j.psj.2026.107707`), SpermTree (`10.1038/s41597-022-01131-w`), and Brown Trout Thermal Drag (`10.1242/bio.039461`)**

## License & Ethics
Original analysis code is licensed under the MIT License ([LICENSE](LICENSE)). All primary analyses used exclusively publicly archived, open-access datasets without experimental animal handling by the authors.
