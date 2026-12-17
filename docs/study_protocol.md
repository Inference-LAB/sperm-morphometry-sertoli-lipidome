# Study Protocol: Sub-Compartmental Geometric Morphometry, Bilateral Asymmetry, and Lipid–Endocrine Determinants of Human Spermatozoa

## 1. Research Questions & Falsifiable Hypotheses
* **H1 (Continuous Morphospace vs. Discrete WHO Classes — HuSHeM & SMIDS):** Human sperm head phenotypes (*Normal, Tapered, Pyriform, Amorphous* in HuSHeM; *Normal vs. Abnormal* in SMIDS) span a continuous geometric morphospace dominated by two orthogonal anatomical axes—(i) **axial elongation/slenderness** and (ii) **anterior–posterior polar tapering (pyriformity) + bilateral asymmetry**—rather than disjoint clusters, with directional asymmetry and fluctuating asymmetry elevated in abnormal morphologies.
* **H2 (Sub-Compartmental Structural Decoupling — MHSMA):** Among 1,540 spermatozoa from 235 infertile men:
  * **H2a:** Isolated acrosomal defects (`A1 H0 V0 T0`) alter **anterior-zone contour tapering/curvature and acrosomal-to-nuclear intensity architecture** even in heads scored visually as morphologically normal (`H0`).
  * **H2b:** Isolated nuclear vacuoles (`A0 H0 V1 T0`) manifest primarily via **intra-nuclear bright-inclusion area fraction and texture heterogeneity** rather than severe outer-contour deformation.
  * **H2c:** Tail/neck defects (`T1`) co-occur with elevated **basal neck-insertion asymmetry and head–axis misalignment**.
* **H3 (Sperm Lipidome & Sertoli–Leydig Endocrinology vs. Sub-Compartmental Defects — VISEM, n = 85):**
  * **H3a:** Sperm membrane **DHA (C22:6 n-3)**, total n-3 PUFA, and the novel **Sperm-to-Serum DHA Enrichment Ratio** ($\text{Sperm DHA} / \text{Serum DHA}$) associate inversely with **cytoplasmic droplet retention, midpiece/neck defects, teratozoospermia index (TZI), and chromatin immaturity/damage (`HDS %`, `DFI %`)**, even after adjusting for age, BMI, and abstinence days.
  * **H3b:** Sertoli-cell markers (**Inhibin B**, **Seminal plasma AMH**, **FSH**) show stronger coupling to **spermiogenic structural maturation (`Normal %`, `Head defects %`, `Cytoplasmic droplet %`, `HDS %`)** than Leydig-cell testosterone/LH levels.

---

## 2. Datasets & Ethics Exemption
All datasets are de-identified, publicly archived open-science repositories requiring **no custom human specimen collection and no new IRB approval**:
1. **HuSHeM** (Shaker et al., 2017; Mendeley `10.17632/tt3yj2pf38.3`, CC BY 4.0): $N = 216$ RGB sperm heads (`131×131` px, 1000× oil immersion) across *Normal* (54), *Tapered* (53), *Pyriform* (57), *Amorphous* (52).
2. **MHSMA** (Javadi & Mirroshandel, 2019; Mendeley `10.17632/hjygss6sw2.2`, CC BY-NC-SA 4.0): $N = 1,540$ grayscale clinical sperm crops (`128×128` px) from 235 infertile men with 4 independent binary labels (*Acrosome, Head, Vacuole, Tail*).
3. **SMIDS** (Ilhan et al., 2020; Mendeley `10.17632/6xvdhc9fyb.1`): $N = 2,026$ stained sperm crops (*Normal* = 1,021; *Abnormal* = 1,005; *Non-sperm* = 974 excluded as non-cellular debris control).
4. **VISEM** (Haugen et al., 2019; Zenodo `10.5281/zenodo.2640506`): $N = 85$ adult men with complete paired records across WHO semen morphology/sub-compartment defects, DFI/HDS chromatin integrity, 23 spermatozoan fatty acids, 15 serum phospholipid fatty acids, 8 reproductive hormones, age, BMI, and abstinence duration.

---

## 3. Morphometric & Statistical Pipeline
1. **Head Segmentation, Tail Pruning & Anterior–Posterior Polarity Alignment:**
   * Extract sperm head mask isolated from thin midpiece/tail segments using scale-calibrated morphological filtering and distance-transform neck separation.
   * Detect the attached tail/midpiece centroid vector relative to the head centroid to orient **every contour reproducibly from basal/neck ($180^\circ$) to anterior/acrosome ($0^\circ$)** (eliminating $180^\circ$ PCA flip ambiguity).
   * Apply strict automated anatomical QC (single isolated head, non-border-clipped, area & solidity bounds) and log retention rates.
2. **Ground-Truth Morphological Validation (Required for *Annals of Anatomy*):**
   * Independently trace reference manual head masks on a stratified random QC sample ($n = 60$: 20 HuSHeM, 20 MHSMA, 20 SMIDS) and compute **Dice similarity coefficient, IoU, 95% Hausdorff distance (px), and Intraclass Correlation Coefficients (ICC(2,1))** for all derived linear, asymmetry, and EFA parameters, plus **split-session intra-observer repeatability**.
3. **Kuhl–Giardina Elliptic Fourier Decomposition & Symmetry Partitioning:**
   * Resample each closed boundary to $M = 128$ equidistant points starting at the anterior acrosomal pole; compute $H = 20$ harmonics normalized for size, rotation (true AP axis), and starting point.
   * Decompose harmonic energy into **Symmetric Power** ($\sum_{n=2}^H (a_n^2 + d_n^2)$) vs. **Antisymmetric / Bilateral Asymmetry Power** ($\sum_{n=1}^H (b_n^2 + c_n^2)$), plus signed **Anterior–Posterior Tapering Index** (anterior width at +30% length vs. posterior width at −30% length) and **Internal Sub-Compartment Metrics** (acrosomal-to-postacrosomal intensity ratio, intra-nuclear bright-inclusion fraction, and intensity CV).
4. **Statistical Rigor:**
   * Non-parametric Mann–Whitney $U$ / Kruskal–Wallis with rank-biserial $r$ and Cliff's $\delta$ effect sizes; **Benjamini–Hochberg FDR** ($q < 0.05$) across all multi-test families.
   * Multivariate **PERMANOVA / Procrustes MANOVA** on EFA PCA morphospace and **cross-validated logistic/linear diagnostics** (reporting AUROC/effect sizes strictly as biological separability indices, not ML benchmark claims).
   * Partial Spearman correlations and standardized multivariable regression (adjusted for **age, BMI, abstinence days**) with **1,000-bootstrap 95% CIs** in VISEM ($n = 85$).
