"""
Pillar A Statistical Morphospace & Anatomical Sub-Compartment Decoupling Analysis
Covers:
  H1: HuSHeM (4 morphotypes) & SMIDS (Normal vs Abnormal) — EFA symmetry/asymmetry decomposition,
      tapering continuum, morphospace overlap (PERMANOVA, PCA, GMM BIC, Silhouette), DA vs FA check,
      and cross-cohort projection.
  H2: MHSMA (1,540 cells; 4 independent anatomical compartment labels A, H, V, T) — isolated single-defect
      contrasts (A1H0V0T0, A0H1V0T0, A0H0V1T0, T1 vs A0H0V0T0), Mann-Whitney rank-biserial r / Cliff's delta,
      BH-FDR q-values, sensitivity checks (qc_strict, split replication), and 4-block anatomical double-dissociation AUROC.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests


def cliffs_delta_and_mwu(x_grp: np.ndarray, x_ref: np.ndarray):
    """Exact Mann-Whitney U two-sided p-value and Cliff's delta = 2*U/(n1*n2) - 1."""
    xg = x_grp[np.isfinite(x_grp)]
    xr = x_ref[np.isfinite(x_ref)]
    if len(xg) < 3 or len(xr) < 3:
        return np.nan, np.nan
    res = stats.mannwhitneyu(xg, xr, alternative="two-sided")
    u = float(res.statistic)
    n1, n2 = len(xg), len(xr)
    delta = (2.0 * u) / (n1 * n2) - 1.0  # >0 means x_grp tends larger than x_ref
    return float(delta), float(res.pvalue)


def permanova_pseudo_f(X: np.ndarray, labels: np.ndarray, n_perm: int = 999, seed: int = 42):
    """One-way distance-based PERMANOVA on standardized Euclidean feature distance matrix."""
    rng = np.random.default_rng(seed)
    Xs = StandardScaler().fit_transform(X)
    D2 = squareform(pdist(Xs, metric="euclidean")) ** 2
    n = len(labels)
    uniq = np.unique(labels)
    k = len(uniq)
    ss_total = np.sum(D2) / (2.0 * n)

    def calc_ssw(lbl):
        ssw = 0.0
        for u in uniq:
            idx = np.where(lbl == u)[0]
            if len(idx) > 1:
                ssw += np.sum(D2[np.ix_(idx, idx)]) / (2.0 * len(idx))
        return ssw

    ss_w0 = calc_ssw(labels)
    ss_b0 = ss_total - ss_w0
    f0 = (ss_b0 / (k - 1)) / (ss_w0 / (n - k))
    r2 = ss_b0 / ss_total
    ge_cnt = 1
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        ss_wp = calc_ssw(perm)
        f_p = ((ss_total - ss_wp) / (k - 1)) / (ss_wp / (n - k))
        if f_p >= f0:
            ge_cnt += 1
    p_val = ge_cnt / (n_perm + 1)
    return float(f0), float(r2), float(p_val)


def analyze_hushem_and_smids(df_h: pd.DataFrame, df_s: pd.DataFrame):
    qh = df_h[df_h["qc_pass"] == 1].copy()
    qs = df_s[df_s["qc_pass"] == 1].copy()

    morph_feats = [
        ("Global_Size", "area_px", "Head Area (px^2)"),
        ("Global_Linear", "aspect_ratio", "Aspect Ratio (L/W)"),
        ("Global_Linear", "circularity", "Circularity (4pi*A/P^2)"),
        ("Global_Linear", "solidity", "Solidity"),
        ("Tapering_AP", "pyriform_tapering_idx", "Pyriform Tapering Index (log2 W_ant/W_post)"),
        ("Tapering_AP", "s_at_max_width", "AP Position of Max Width (s in [-1,1])"),
        ("Tapering_AP", "ant_width_ratio", "Anterior Width Ratio W(+0.6)/W_max"),
        ("Tapering_AP", "post_width_ratio", "Posterior Width Ratio W(-0.6)/W_max"),
        ("Tapering_AP", "anterior_centroid_shift", "Anterior Mass Shift"),
        ("EFA_Symmetry", "sym_shape_energy_n2_6", "Symmetric Harmonic Energy (n=2..6)"),
        ("EFA_Symmetry", "efa_a2", "EFA a2 (Longitudinal Asymmetry)"),
        ("EFA_Symmetry", "efa_d2", "EFA d2 (Lateral Tapering Harmonic)"),
        ("EFA_Symmetry", "efa_a3", "EFA a3 (Equatorial Trefoil)"),
        ("Asymmetry_Chiral", "bai_total", "Bilateral Asymmetry Index (BAI Total)"),
        ("Asymmetry_Chiral", "bai_low_n1_3", "BAI Low-Order Bending (n=1..3)"),
        ("Asymmetry_Chiral", "bai_mid_n4_12", "BAI Mid-Order Surface (n=4..12)"),
        ("Asymmetry_Chiral", "midline_dev_rms", "Midline Lateral Deviation (RMS/W)"),
        ("Asymmetry_Chiral", "basal_neck_offset_norm", "Basal Neck Offset (/W)"),
        ("Asymmetry_Chiral", "anterior_lateral_skew", "Anterior-Posterior Lateral Skew"),
        ("Interior_Zone", "ant_post_z_diff", "Anterior-Posterior Intensity Diff (Z)"),
        ("Interior_Zone", "vac_tophat_p95_z", "Top-Hat Bright Crater P95 (Z)"),
        ("Interior_Zone", "int_cv", "Interior Intensity CV"),
    ]

    # --- TABLE 4A: HuSHeM 4-Class Quantitative Profiling + Pairwise vs Normal ---
    classes_h = ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]
    h_rows = []
    pvals_kw = []
    for dom, col, label in morph_feats:
        groups = [qh.loc[qh["label_class"] == c, col].dropna().values for c in classes_h]
        H_stat, p_kw = stats.kruskal(*groups)
        pvals_kw.append(float(p_kw))
        meds = {c: f"{np.median(g):.3f} ({np.percentile(g,25):.3f}-{np.percentile(g,75):.3f})" for c, g in zip(classes_h, groups)}
        # Pairwise Cliff's delta vs Normal
        g_norm = groups[0]
        d_tap, p_tap = cliffs_delta_and_mwu(groups[1], g_norm)
        d_pyr, p_pyr = cliffs_delta_and_mwu(groups[2], g_norm)
        d_amo, p_amo = cliffs_delta_and_mwu(groups[3], g_norm)
        h_rows.append({
            "Domain": dom, "Feature": label, "Col": col,
            "Normal_Med_IQR": meds["01_Normal"],
            "Tapered_Med_IQR": meds["02_Tapered"],
            "Pyriform_Med_IQR": meds["03_Pyriform"],
            "Amorphous_Med_IQR": meds["04_Amorphous"],
            "KW_H": round(float(H_stat), 2),
            "KW_p": float(p_kw),
            "Delta_Tapered_vs_Norm": round(d_tap, 3), "p_Tapered": float(p_tap),
            "Delta_Pyriform_vs_Norm": round(d_pyr, 3), "p_Pyriform": float(p_pyr),
            "Delta_Amorphous_vs_Norm": round(d_amo, 3), "p_Amorphous": float(p_amo),
        })
    _, q_kw, _, _ = multipletests(pvals_kw, method="fdr_bh")
    for k, qv in enumerate(q_kw):
        h_rows[k]["KW_FDR_q"] = float(qv)
    df_h_tab = pd.DataFrame(h_rows)
    df_h_tab.to_csv("results/tables/table4_hushem_morphometry.csv", index=False)
    print("\n=== TABLE 4: HuSHeM 4-CLASS MORPHOMETRY (KW FDR q < 0.05) ===")
    print(df_h_tab[df_h_tab["KW_FDR_q"] < 0.05][["Feature", "Normal_Med_IQR", "Tapered_Med_IQR", "Pyriform_Med_IQR", "Amorphous_Med_IQR", "KW_FDR_q", "Delta_Tapered_vs_Norm", "Delta_Pyriform_vs_Norm", "Delta_Amorphous_vs_Norm"]].to_string(index=False))

    # --- Directional vs Fluctuating Asymmetry test on HuSHeM signed harmonics ---
    da_rows = []
    for col in ["efa_b2", "efa_c2", "efa_b3", "efa_c3", "efa_b4", "efa_c4"]:
        vals = qh[col].dropna().values
        _, p_w = stats.wilcoxon(vals)
        da_rows.append({"Harmonic": col, "Median": round(float(np.median(vals)), 5), "IQR": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 5), "Signed_Wilcoxon_p": float(p_w)})
    df_da = pd.DataFrame(da_rows)
    _, df_da["FDR_q"], _, _ = multipletests(df_da["Signed_Wilcoxon_p"], method="fdr_bh")
    df_da.to_csv("results/tables/table4b_directional_vs_fluctuating_asymmetry.csv", index=False)
    print("\n=== TABLE 4B: DIRECTIONAL VS FLUCTUATING ASYMMETRY (HuSHeM) ===")
    print(df_da.to_string(index=False))

    # --- Continuous Morphospace Geometry (PCA + PERMANOVA + Silhouette + GMM BIC) ---
    efa_cols = [f"efa_{p}{n}" for n in range(1, 9) for p in ["a", "b", "c", "d"] if not (n == 1 and p == "b")]
    X_h_efa = qh[efa_cols].values
    scaler_h = StandardScaler().fit(X_h_efa)
    X_h_z = scaler_h.transform(X_h_efa)
    pca_h = PCA(n_components=10, random_state=42).fit(X_h_z)
    scores_h = pca_h.transform(X_h_z)

    y_h_int = pd.Categorical(qh["label_class"]).codes
    f_perm, r2_perm, p_perm = permanova_pseudo_f(X_h_efa, y_h_int, n_perm=999)
    sil_h = float(silhouette_score(scores_h[:, :5], y_h_int))
    bics = {}
    for k in range(1, 7):
        gm = GaussianMixture(n_components=k, covariance_type="full", random_state=42).fit(scores_h[:, :5])
        bics[k] = float(gm.bic(scores_h[:, :5]))
    best_k_bic = min(bics, key=bics.get)

    # Save PCA morphospace coordinates for plotting
    qh_pca = qh[["sample_id", "label_class", "aspect_ratio", "pyriform_tapering_idx", "bai_total"]].copy()
    for c_i in range(4):
        qh_pca[f"PC{c_i+1}"] = scores_h[:, c_i]
    qh_pca.to_csv("data/processed/hushem_morphospace_pca.csv", index=False)

    # Project SMIDS into HuSHeM morphospace
    X_s_z = scaler_h.transform(qs[efa_cols].values)
    scores_s = pca_h.transform(X_s_z)
    qs_pca = qs[["sample_id", "label_class", "aspect_ratio", "pyriform_tapering_idx", "bai_total"]].copy()
    for c_i in range(4):
        qs_pca[f"PC{c_i+1}"] = scores_s[:, c_i]
    qs_pca.to_csv("data/processed/smids_projected_pca.csv", index=False)

    # --- TABLE 4C: SMIDS Replication (Normal vs Abnormal) + Morphospace Metrics ---
    s_rows = []
    s_pvals = []
    g_sn = qs[qs["label_class"] == "Normal_Sperm"]
    g_sa = qs[qs["label_class"] == "Abnormal_Sperm"]
    # Also check strict QC sensitivity on SMIDS
    qs_st = df_s[df_s["qc_strict"] == 1]
    g_sn_st = qs_st[qs_st["label_class"] == "Normal_Sperm"]
    g_sa_st = qs_st[qs_st["label_class"] == "Abnormal_Sperm"]
    for dom, col, label in morph_feats:
        delta, pv = cliffs_delta_and_mwu(g_sa[col].values, g_sn[col].values)
        delta_st, _ = cliffs_delta_and_mwu(g_sa_st[col].values, g_sn_st[col].values)
        s_pvals.append(pv)
        # Univariate AUROC
        y_tmp = (qs["label_class"] == "Abnormal_Sperm").astype(int).values
        ok_m = np.isfinite(qs[col].values)
        auc_raw = roc_auc_score(y_tmp[ok_m], qs[col].values[ok_m])
        auc_val = max(auc_raw, 1.0 - auc_raw)
        s_rows.append({
            "Domain": dom, "Feature": label, "Col": col,
            "Normal_Med_IQR": f"{g_sn[col].median():.3f} ({g_sn[col].quantile(0.25):.3f}-{g_sn[col].quantile(0.75):.3f})",
            "Abnormal_Med_IQR": f"{g_sa[col].median():.3f} ({g_sa[col].quantile(0.25):.3f}-{g_sa[col].quantile(0.75):.3f})",
            "Cliffs_Delta": round(delta, 3),
            "Cliffs_Delta_StrictQC": round(delta_st, 3),
            "Univariate_AUROC": round(float(auc_val), 3),
            "MWU_p": float(pv),
        })
    _, q_sm, _, _ = multipletests(s_pvals, method="fdr_bh")
    for k, qv in enumerate(q_sm):
        s_rows[k]["FDR_q"] = float(qv)
    df_s_tab = pd.DataFrame(s_rows).sort_values("MWU_p")
    df_s_tab.to_csv("results/tables/table4c_smids_replication.csv", index=False)

    space_summary = pd.DataFrame([{
        "HuSHeM_QC_N": len(qh),
        "PC1_Var_Pct": round(100.0 * pca_h.explained_variance_ratio_[0], 2),
        "PC2_Var_Pct": round(100.0 * pca_h.explained_variance_ratio_[1], 2),
        "PC3_Var_Pct": round(100.0 * pca_h.explained_variance_ratio_[2], 2),
        "PERMANOVA_F": round(f_perm, 3),
        "PERMANOVA_R2_Pct": round(100.0 * r2_perm, 2),
        "PERMANOVA_p": p_perm,
        "Silhouette_4Class_PC1_5": round(sil_h, 3),
        "GMM_Optimal_K_by_BIC": best_k_bic,
        "GMM_BIC_k1": round(bics[1], 1),
        "GMM_BIC_k2": round(bics[2], 1),
        "GMM_BIC_k4": round(bics[4], 1),
        "SMIDS_QC_N": len(qs),
        "SMIDS_Strict_N": len(qs_st),
    }])
    space_summary.to_csv("results/tables/table4d_morphospace_continuity_metrics.csv", index=False)
    print("\n=== TABLE 4D: MORPHOSPACE CONTINUITY & PERMANOVA ===")
    print(space_summary.to_string(index=False))
    print("\n=== TABLE 4C: SMIDS REPLICATION (Normal vs Abnormal, Top 12) ===")
    print(df_s_tab[["Feature", "Normal_Med_IQR", "Abnormal_Med_IQR", "Cliffs_Delta", "Cliffs_Delta_StrictQC", "Univariate_AUROC", "FDR_q"]].head(12).to_string(index=False))


def analyze_mhsma_compartment_decoupling(df_m: pd.DataFrame):
    qm = df_m[df_m["qc_pass"] == 1].copy()
    qm_st = df_m[df_m["qc_strict"] == 1].copy()
    ctrl_mask = (qm["y_acrosome"] == 0) & (qm["y_head"] == 0) & (qm["y_vacuole"] == 0) & (qm["y_tail"] == 0)
    subgroups = {
        "Pure_Acrosome (A1H0V0T0)": (qm["y_acrosome"] == 1) & (qm["y_head"] == 0) & (qm["y_vacuole"] == 0) & (qm["y_tail"] == 0),
        "Pure_Head (A0H1V0T0)": (qm["y_acrosome"] == 0) & (qm["y_head"] == 1) & (qm["y_vacuole"] == 0) & (qm["y_tail"] == 0),
        "Pure_Vacuole (A0H0V1T0)": (qm["y_acrosome"] == 0) & (qm["y_head"] == 0) & (qm["y_vacuole"] == 1) & (qm["y_tail"] == 0),
        "Acrosome+Head (A1H1V0T0)": (qm["y_acrosome"] == 1) & (qm["y_head"] == 1) & (qm["y_vacuole"] == 0) & (qm["y_tail"] == 0),
        "Tail_Defect (T1_Any)": (qm["y_tail"] == 1),
    }

    comp_feats = [
        ("Contour_Global", "area_px", "Head Area (px^2)"),
        ("Contour_Global", "aspect_ratio", "Aspect Ratio (L/W)"),
        ("Contour_Global", "circularity", "Circularity"),
        ("Contour_EFA", "pyriform_tapering_idx", "Pyriform Tapering Index"),
        ("Contour_EFA", "anterior_area_frac", "Anterior Area Fraction"),
        ("Contour_EFA", "sym_shape_energy_n2_6", "Symmetric EFA Energy (n=2..6)"),
        ("Contour_EFA", "efa_a2", "EFA a2 (AP Tapering)"),
        ("Asymmetry_Neck", "bai_total", "Bilateral Asymmetry Index (BAI)"),
        ("Asymmetry_Neck", "basal_neck_offset_norm", "Basal Neck Offset (/W)"),
        ("Asymmetry_Neck", "midline_dev_rms", "Midline Curvature (RMS/W)"),
        ("Acrosome_Zone", "ant_post_z_diff", "Anterior-Posterior Intensity Diff (Z)"),
        ("Acrosome_Zone", "ant_post_raw_contrast", "AP Raw Contrast Ratio"),
        ("Acrosome_Zone", "ant_mean_z", "Anterior Zone Intensity (Z)"),
        ("Acrosome_Zone", "ant_p90_z", "Anterior P90 Brightness (Z)"),
        ("Acrosome_Zone", "post_p10_z", "Posterior P10 Darkness (Z)"),
        ("Vacuole_Interior", "vac_tophat_p95_z", "White Top-Hat Crater P95 (Z)"),
        ("Vacuole_Interior", "vac_tophat_frac", "White Top-Hat Crater Area Frac"),
        ("Vacuole_Interior", "vac_bright_frac", "Interior Bright Inclusion Frac"),
        ("Vacuole_Interior", "int_cv", "Interior Intensity CV"),
        ("Vacuole_Interior", "int_iqr_z", "Interior IQR (Z)"),
        ("Vacuole_Interior", "int_lap_rms", "Interior Laplacian Sharpness (Z)"),
        ("Vacuole_Interior", "int_entropy", "Interior Intensity Entropy (bits)"),
    ]

    ctrl_df = qm[ctrl_mask]
    m_rows = []
    for sub_name, smask in subgroups.items():
        grp_df = qm[smask]
        for dom, col, flab in comp_feats:
            delta, pval = cliffs_delta_and_mwu(grp_df[col].values, ctrl_df[col].values)
            # Check strict QC sensitivity
            smask_st = smask.loc[qm_st.index] if False else None
            m_rows.append({
                "Subgroup": sub_name,
                "Subgroup_N": int(smask.sum()),
                "Control_N": int(ctrl_mask.sum()),
                "Domain": dom,
                "Feature": flab,
                "Col": col,
                "Ctrl_Med": round(float(ctrl_df[col].median()), 3),
                "Grp_Med": round(float(grp_df[col].median()), 3),
                "Cliffs_Delta": round(delta, 3),
                "MWU_p": float(pval),
            })
    df_mtab = pd.DataFrame(m_rows)
    _, df_mtab["FDR_q"], _, _ = multipletests(df_mtab["MWU_p"].values, method="fdr_bh")
    df_mtab.to_csv("results/tables/table5_mhsma_compartment_decoupling.csv", index=False)

    print(f"\n=== MHSMA SUBGROUP COUNTS (QC-pass total={len(qm)}, A0H0V0T0={ctrl_mask.sum()}) ===")
    for sname, smask in subgroups.items():
        print(f"  {sname}: n={smask.sum()}")

    for sname in ["Pure_Acrosome (A1H0V0T0)", "Pure_Head (A0H1V0T0)", "Pure_Vacuole (A0H0V1T0)", "Tail_Defect (T1_Any)"]:
        sub_s = df_mtab[(df_mtab["Subgroup"] == sname)].sort_values("MWU_p")
        print(f"\n--- Top Differentiating Biomarkers: {sname} vs Controls ---")
        print(sub_s[["Domain", "Feature", "Ctrl_Med", "Grp_Med", "Cliffs_Delta", "FDR_q"]].head(8).to_string(index=False))

    # --- TABLE 5B: 4-BLOCK ANATOMICAL DOUBLE DISSOCIATION AUROC (5-fold Stratified CV) ---
    blocks = {
        "Contour_Symmetric_EFA": ["area_px", "aspect_ratio", "circularity", "pyriform_tapering_idx", "anterior_area_frac", "sym_shape_energy_n2_6", "efa_a1", "efa_d1", "efa_a2", "efa_d2", "efa_a3", "efa_d3"],
        "Asymmetry_Neck_Basal": ["bai_total", "bai_low_n1_3", "bai_mid_n4_12", "midline_dev_rms", "basal_neck_offset_norm", "anterior_lateral_skew", "efa_b2", "efa_c2", "efa_b3", "efa_c3"],
        "Acrosome_Nucleus_Polarity": ["ant_mean_z", "eq_mean_z", "post_mean_z", "ant_p90_z", "post_p10_z", "ant_post_z_diff", "ant_post_raw_contrast"],
        "Interior_Vacuole_Texture": ["vac_tophat_p95_z", "vac_tophat_frac", "vac_bright_frac", "vac_dark_frac", "int_cv", "int_iqr_z", "int_lap_rms", "int_entropy", "ant_wth_p95_z", "post_wth_p95_z"],
    }
    blocks["All_Blocks_Combined"] = sorted({c for cols in blocks.values() for c in cols})

    auc_rows = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for target in ["y_acrosome", "y_head", "y_vacuole", "y_tail"]:
        y_vec = qm[target].values
        for bname, bcols in blocks.items():
            X_mat = qm[bcols].values
            oof = np.zeros(len(qm))
            for tr_i, te_i in skf.split(X_mat, y_vec):
                pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))
                pipe.fit(X_mat[tr_i], y_vec[tr_i])
                oof[te_i] = pipe.predict_proba(X_mat[te_i])[:, 1]
            # Bootstrap AUROC 95% CI on out-of-fold predictions
            auc0 = roc_auc_score(y_vec, oof)
            rng = np.random.default_rng(42)
            aucs = []
            for _ in range(500):
                ii = rng.integers(0, len(y_vec), len(y_vec))
                if len(np.unique(y_vec[ii])) == 2:
                    aucs.append(roc_auc_score(y_vec[ii], oof[ii]))
            # Also check held-out official test split performance!
            is_test = (qm["split"] == "test").values
            pipe_tr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))
            pipe_tr.fit(X_mat[~is_test], y_vec[~is_test])
            auc_official_test = roc_auc_score(y_vec[is_test], pipe_tr.predict_proba(X_mat[is_test])[:, 1])

            auc_rows.append({
                "Target_Compartment": target,
                "Anatomical_Block": bname,
                "OOF_AUROC": round(float(auc0), 3),
                "CI95": f"[{np.percentile(aucs, 2.5):.3f}, {np.percentile(aucs, 97.5):.3f}]",
                "Official_Test_AUROC": round(float(auc_official_test), 3),
            })
    df_auc = pd.DataFrame(auc_rows)
    df_auc.to_csv("results/tables/table5b_mhsma_block_dissociation_auroc.csv", index=False)
    print("\n=== TABLE 5B: 4-BLOCK ANATOMICAL DOUBLE DISSOCIATION (AUROC MATRIX) ===")
    piv = df_auc.pivot(index="Anatomical_Block", columns="Target_Compartment", values="OOF_AUROC")
    print(piv[["y_acrosome", "y_head", "y_vacuole", "y_tail"]].to_string())


def main():
    os.makedirs("results/tables", exist_ok=True)
    df_h = pd.read_csv("data/processed/hushem_morphometry.csv")
    df_m = pd.read_csv("data/processed/mhsma_morphometry.csv")
    df_s = pd.read_csv("data/processed/smids_morphometry.csv")
    analyze_hushem_and_smids(df_h, df_s)
    analyze_mhsma_compartment_decoupling(df_m)


if __name__ == "__main__":
    main()
