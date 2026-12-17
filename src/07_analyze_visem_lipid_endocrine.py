"""
VISEM Multi-Modal Translational Lipidome-Endocrine-Morphometry Analysis (Pillar B, n=85)
Investigates:
  1. Selective Sperm-vs-Serum Fatty Acid Biomagnification / Exclusion Profiles (13 matched FA species)
  2. Compartmental Sperm Anatomical Defects (Head %, Midpiece/Neck %, Tail %, Cytoplasmic Droplet %, TZI, HDS %, DFI %)
     in relation to Sperm Lipidome Architecture (DHA, UFA/SFA, DHA/SFA, Sperm/Serum DHA ratio, Serum-adjusted DHA residual)
  3. Differential Sertoli (Inhibin B, FSH, InhibinB/FSH, Seminal AMH, Seminal/Serum AMH) vs
     Leydig (Testosterone, LH, SHBG, FAI, T/LH, T/E2) coupling to anatomical sperm compartments
  4. Age, BMI, and Abstinence-adjusted Partial Spearman correlations, 1,000-bootstrap 95% CIs, BH-FDR q-values,
     and sensitivity analyses (excluding low-lipid-sum ID=22 and using compositional FA proportions).
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def partial_spearman(x: np.ndarray, y: np.ndarray, covariates: np.ndarray):
    """Rank-based partial Spearman correlation with covariates using fast QR/LSTSQ residualization."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    ca = np.asarray(covariates, dtype=float)
    ok = np.isfinite(xa) & np.isfinite(ya) & np.all(np.isfinite(ca), axis=1)
    n = int(np.sum(ok))
    if n < 10:
        return np.nan, np.nan, 0
    rx = stats.rankdata(xa[ok])
    ry = stats.rankdata(ya[ok])
    rc = np.column_stack([stats.rankdata(ca[ok, j]) for j in range(ca.shape[1])])
    X = np.column_stack([np.ones(n), rc])
    q, _ = np.linalg.qr(X)
    res_x = rx - q @ (q.T @ rx)
    res_y = ry - q @ (q.T @ ry)
    denom = np.sqrt(np.sum(res_x ** 2) * np.sum(res_y ** 2))
    rho = float(np.sum(res_x * res_y) / denom) if denom > 1e-12 else 0.0
    # Exact partial correlation t-test with df = n - 2 - k
    df_dof = n - 2 - ca.shape[1]
    t_val = rho * np.sqrt(df_dof / max(1.0 - rho * rho, 1e-12))
    pval = float(2.0 * stats.t.sf(abs(t_val), df=df_dof))
    return rho, pval, n


def bootstrap_spearman_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xv, yv = xa[ok], ya[ok]
    n = len(xv)
    rho0, p0 = stats.spearmanr(xv, yv)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r_b, _ = stats.spearmanr(xv[idx], yv[idx])
        boots[b] = r_b
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(rho0), float(p0), float(lo), float(hi), int(n)


def bootstrap_partial_spearman_ci(x: np.ndarray, y: np.ndarray, cov: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    ca = np.asarray(cov, dtype=float)
    ok = np.isfinite(xa) & np.isfinite(ya) & np.all(np.isfinite(ca), axis=1)
    xv, yv, cv = xa[ok], ya[ok], ca[ok]
    rho0, p0, n = partial_spearman(xv, yv, cv)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r_b, _, _ = partial_spearman(xv[idx], yv[idx], cv[idx])
        boots[b] = r_b
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return rho0, p0, float(lo), float(hi), n


def main():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    p = "data/raw/visem_meta"

    part = pd.read_csv(f"{p}/participant_related_data.csv", sep=";", decimal=",")
    part["Abstinence time(days)"] = pd.to_numeric(
        part["Abstinence time(days)"].astype(str).str.replace(",", "."), errors="coerce"
    )  # ID=24 is 'Not reported' -> NaN (n=84 complete abstinence, n=85 total)
    sem = pd.read_csv(f"{p}/semen_analysis_data.csv", sep=";", decimal=",")
    sex = pd.read_csv(f"{p}/sex_hormones.csv", sep=";", decimal=",")
    fas = pd.read_csv(f"{p}/fatty_acids_spermatoza.csv", sep=";", decimal=",")
    fab = pd.read_csv(f"{p}/fatty_acids_serum.csv", sep=";", decimal=",")

    df = part.merge(sem, on="ID").merge(sex, on="ID").merge(fas, on="ID").merge(fab, on="ID")
    assert len(df) == 85

    # Exact FA totals & indices
    sperm_sfa_cols = [
        "Sperm C14:0 (myristic acid)", "Sperm C15:0 (pentadecanoic acid)",
        "Sperm C16:0 (palmitic acid)", "Sperm C17:0", "Sperm C18:0 (stearic acid)",
        "Sperm C20:0", "Sperm C22:0", "Sperm C24:0",
    ]
    sperm_mufa_cols = [
        "Sperm C16:1 n-7 (palmitoleic acid)", "Sperm C18:1 trans n-6 to n-11",
        "Sperm C18:1 n-9 (oleic acid)", "Sperm C18:1 n-7 to n-11",
        "Sperm C20:1 n-9", "Sperm C24:1 n-9",
    ]
    sperm_n3_cols = [
        "Sperm C18:3 n-3 (a-linoleic acid, ALA)",
        "Sperm C20:5 n-3 (eicosapentaenoic acid, EPA)",
        "Sperm C22:5 n-3 (docosapentaenoic acid, DPA)",
        "Sperm C22:6,n3 (docosahexaenoic acid, DHA)",
    ]
    sperm_n6_pure_cols = [
        "Sperm C18:2 n-6 (Linoleic acid, LA)",
        "Sperm C18:3 n-6 (gamma-linoleic acid, GLA)",
        "Sperm C20:2 n-6",
        "Sperm C20:3 n-6",
    ]
    df["Sperm_FA_Total"] = fas.iloc[:, 1:].sum(axis=1)
    df["Serum_FA_Total"] = fab.drop(columns=["ID", "Serum total C18:1"]).sum(axis=1)
    df["Sperm_SFA"] = df[sperm_sfa_cols].sum(axis=1)
    df["Sperm_MUFA"] = df[sperm_mufa_cols].sum(axis=1)
    df["Sperm_n3_PUFA"] = df[sperm_n3_cols].sum(axis=1)
    df["Sperm_n6_pure"] = df[sperm_n6_pure_cols].sum(axis=1)
    df["Sperm_n6_inclAA"] = df["Sperm_n6_pure"] + df["Sperm C20:4 n-6 and C22:1 n-9 combined"]

    df["Sperm_DHA"] = df["Sperm C22:6,n3 (docosahexaenoic acid, DHA)"]
    df["Sperm_DPA"] = df["Sperm C22:5 n-3 (docosapentaenoic acid, DPA)"]
    df["Sperm_EPA"] = df["Sperm C20:5 n-3 (eicosapentaenoic acid, EPA)"]
    df["Sperm_LA"] = df["Sperm C18:2 n-6 (Linoleic acid, LA)"]
    df["Sperm_Palmitic"] = df["Sperm C16:0 (palmitic acid)"]
    df["Sperm_Stearic"] = df["Sperm C18:0 (stearic acid)"]

    df["Serum_DHA"] = df["Serum C22:6 n-3 (docosahexaenoic acid, DHA)"]
    df["Serum_DPA"] = df["Serum C22:5 n-3 (docosahexaenoic acid, DPA)"] if "Serum C22:5 n-3 (docosahexaenoic acid, DPA)" in df else df["Serum C22:5 n-3 (docosapentaenoic acid, DPA)"]
    df["Serum_EPA"] = df["Serum C20:5 n-3  (eicosapentaenoic acid, EPA)"]
    df["Serum_LA"] = df["Serum C18:2 n-6 (linoleic acid, LA)"]
    df["Serum_n3_PUFA"] = df["Serum_EPA"] + df["Serum_DPA"] + df["Serum_DHA"]
    df["Serum_n6_PUFA"] = df["Serum_LA"] + df["Serum C18:3 n-6 (gamma-linoleic acid, GLA)"] + df["Serum C20:2 n-6"] + df["Serum C20:3 n-6"] + df["Serum C20:4 n-6"]
    df["Serum_SFA"] = df["Serum C14:0 (myristic acid)"] + df["Serum C16:0 (palmitic acid)"] + df["Serum C18:0 (stearic acid)"]

    # Compositional membrane fluidity & selective enrichment indices
    df["Sperm_DHA_to_SFA"] = df["Sperm_DHA"] / (df["Sperm_Palmitic"] + df["Sperm_Stearic"])
    df["Sperm_n3_to_n6"] = df["Sperm_n3_PUFA"] / df["Sperm_n6_pure"]
    df["Sperm_UFA_to_SFA"] = (df["Sperm_MUFA"] + df["Sperm_n3_PUFA"] + df["Sperm_n6_pure"]) / df["Sperm_SFA"]
    df["Sperm_Serum_DHA_Ratio"] = df["Sperm_DHA"] / df["Serum_DHA"]
    df["Sperm_Serum_EPA_Ratio"] = df["Sperm_EPA"] / np.maximum(df["Serum_EPA"], 1e-4)
    df["Sperm_Serum_DPA_Ratio"] = df["Sperm_DPA"] / np.maximum(df["Serum_DPA"], 1e-4)
    df["Sperm_Serum_LA_Ratio"] = df["Sperm_LA"] / df["Serum_LA"]
    df["Sperm_Serum_n3_Ratio"] = df["Sperm_n3_PUFA"] / df["Serum_n3_PUFA"]
    # Intrinsic testicular DHA incorporation residual (Sperm DHA independent of Serum DHA)
    ols_dha = sm.OLS(df["Sperm_DHA"], sm.add_constant(df["Serum_DHA"])).fit()
    df["Testicular_DHA_Enrich_Resid"] = ols_dha.resid

    # Sertoli vs Leydig Endocrine Ratios
    df["InhibinB"] = df["Serum inhibin B (ng/L)"]
    df["FSH"] = df["Serum follicle-stimulating hormone, FSH (IU/L)"]
    df["LH"] = df["Serum Luteinizing hormone, LH (IU/L)"]
    df["Testosterone"] = df["Serum total testosterone (nmol/L)"]
    df["SHBG"] = df["Serum sex hormone-binding globulin, SHBG (nmol/L)"]
    df["E2"] = df["Serum oestradiol (nmol/L)"]
    df["Serum_AMH"] = df["Serum anti-Müllerian hormone, AMH (pmol/L)"]
    df["Seminal_AMH"] = df["Seminal plasma anti-Müllerian hormone (AMH) (pmol/L)"]

    df["InhibinB_to_FSH"] = df["InhibinB"] / df["FSH"]
    df["FAI_T_to_SHBG"] = df["Testosterone"] / df["SHBG"]
    df["T_to_LH"] = df["Testosterone"] / df["LH"]
    df["T_to_E2"] = df["Testosterone"] / df["E2"]
    df["Log_Seminal_AMH"] = np.log10(df["Seminal_AMH"] + 0.5)
    df["Log_Seminal_to_Serum_AMH"] = np.log10((df["Seminal_AMH"] + 0.5) / df["Serum_AMH"])

    # Rename key anatomical outcomes cleanly for processing
    outcomes = {
        "Normal_Pct": "Normal spermatozoa (%)",
        "Head_Defects_Pct": "Head defects (%)",
        "Midpiece_Neck_Defects_Pct": "Midpiece and neck defects (%)",
        "Tail_Defects_Pct": "Tail defects (%)",
        "Cytoplasmic_Droplet_Pct": "Cytoplasmic droplet (%)",
        "TZI": "Teratozoospermia index",
        "HDS_Pct": "High DNA stainability, HDS (%)",
        "DFI_Pct": "DNA fragmentation index, DFI (%)",
        "Prog_Motility_Pct": "Progressive motility (%)",
        "Vitality_Pct": "Sperm vitality (%)",
        "Total_Count_M": "Total sperm count (x10⁶)",
    }
    for k, col in outcomes.items():
        df[k] = df[col]

    df.to_csv("data/processed/visem_integrated_85.csv", index=False)

    # --- TABLE 4: SPERM VS SERUM SELECTIVE LIPID ENRICHMENT PROFILE ---
    matched_pairs = [
        ("C14:0 (Myristic)", "Sperm C14:0 (myristic acid)", "Serum C14:0 (myristic acid)"),
        ("C16:0 (Palmitic)", "Sperm C16:0 (palmitic acid)", "Serum C16:0 (palmitic acid)"),
        ("C16:1 n-7 (Palmitoleic)", "Sperm C16:1 n-7 (palmitoleic acid)", "Serum C16:1 (palmitoleic acid)"),
        ("C18:0 (Stearic)", "Sperm C18:0 (stearic acid)", "Serum C18:0 (stearic acid)"),
        ("C18:1 n-9 (Oleic)", "Sperm C18:1 n-9 (oleic acid)", "Serum C18:1 n-9 (oleic acid)"),
        ("C18:2 n-6 (Linoleic, LA)", "Sperm C18:2 n-6 (Linoleic acid, LA)", "Serum C18:2 n-6 (linoleic acid, LA)"),
        ("C18:3 n-6 (GLA)", "Sperm C18:3 n-6 (gamma-linoleic acid, GLA)", "Serum C18:3 n-6 (gamma-linoleic acid, GLA)"),
        ("C20:1 n-9", "Sperm C20:1 n-9", "Serum C20:1 n-9"),
        ("C20:2 n-6", "Sperm C20:2 n-6", "Serum C20:2 n-6"),
        ("C20:3 n-6", "Sperm C20:3 n-6", "Serum C20:3 n-6"),
        ("C20:5 n-3 (EPA)", "Sperm C20:5 n-3 (eicosapentaenoic acid, EPA)", "Serum C20:5 n-3  (eicosapentaenoic acid, EPA)"),
        ("C22:5 n-3 (DPA)", "Sperm C22:5 n-3 (docosapentaenoic acid, DPA)", "Serum C22:5 n-3 (docosapentaenoic acid, DPA)"),
        ("C22:6 n-3 (DHA)", "Sperm C22:6,n3 (docosahexaenoic acid, DHA)", "Serum C22:6 n-3 (docosahexaenoic acid, DHA)"),
    ]
    enrich_rows = []
    pvals_enr = []
    for name, sp_c, sr_c in matched_pairs:
        sp = df[sp_c].values
        sr = df[sr_c].values
        ratio = np.where(sr > 0, sp / sr, np.nan)
        diff = sp - sr
        w_stat, w_p = stats.wilcoxon(diff)
        rho_sp, p_sp = stats.spearmanr(sp, sr)
        pvals_enr.append(float(w_p))
        enrich_rows.append({
            "Fatty_Acid": name,
            "Sperm_Median_Pct": round(float(np.median(sp)), 2),
            "Sperm_IQR": f"{np.percentile(sp,25):.2f}-{np.percentile(sp,75):.2f}",
            "Serum_Median_Pct": round(float(np.median(sr)), 2),
            "Serum_IQR": f"{np.percentile(sr,25):.2f}-{np.percentile(sr,75):.2f}",
            "Fold_Ratio_Median": round(float(np.nanmedian(ratio)), 2),
            "Fold_Ratio_IQR": f"{np.nanpercentile(ratio,25):.2f}-{np.nanpercentile(ratio,75):.2f}",
            "Wilcoxon_p": float(w_p),
            "Sperm_Serum_Spearman_rho": round(float(rho_sp), 3),
            "Sperm_Serum_Spearman_p": round(float(p_sp), 4),
        })
    _, q_enr, _, _ = multipletests(pvals_enr, method="fdr_bh")
    for k, qv in enumerate(q_enr):
        enrich_rows[k]["Wilcoxon_FDR_q"] = float(qv)
    df_enr = pd.DataFrame(enrich_rows)
    df_enr.to_csv("results/tables/table6_visem_lipid_enrichment.csv", index=False)
    print("\n=== TABLE 6: SPERM VS SERUM SELECTIVE FATTY ACID BIOMAGNIFICATION (n=85) ===")
    print(df_enr[["Fatty_Acid", "Sperm_Median_Pct", "Serum_Median_Pct", "Fold_Ratio_Median", "Wilcoxon_FDR_q", "Sperm_Serum_Spearman_rho"]].to_string(index=False))

    # --- TABLE 7: LIPIDOME & ENDOCRINE DETERMINANTS OF ANATOMICAL SPERM COMPARTMENTS ---
    cov_cols = ["Age (years)", "Body mass index (kg/m²)", "Abstinence time(days)"]
    cov_mat = df[cov_cols].astype(float).values

    predictors = [
        ("Lipid_Sperm", "Sperm_DHA", "Sperm DHA (%)"),
        ("Lipid_Sperm", "Sperm_DHA_to_SFA", "Sperm DHA / (C16:0+C18:0)"),
        ("Lipid_Sperm", "Sperm_n3_to_n6", "Sperm n-3 / n-6 PUFA"),
        ("Lipid_Sperm", "Sperm_Palmitic", "Sperm Palmitic C16:0 (%)"),
        ("Lipid_Sperm", "Sperm_LA", "Sperm Linoleic LA (%)"),
        ("Lipid_Enrich", "Sperm_Serum_DHA_Ratio", "Sperm/Serum DHA Ratio"),
        ("Lipid_Enrich", "Testicular_DHA_Enrich_Resid", "Serum-Adjusted Sperm DHA Resid"),
        ("Lipid_Serum", "Serum_DHA", "Serum DHA (%)"),
        ("Sertoli", "InhibinB", "Serum Inhibin B (ng/L)"),
        ("Sertoli", "FSH", "Serum FSH (IU/L)"),
        ("Sertoli", "InhibinB_to_FSH", "Inhibin B / FSH Ratio"),
        ("Sertoli", "Log_Seminal_AMH", "Log10 Seminal AMH"),
        ("Sertoli", "Log_Seminal_to_Serum_AMH", "Log10(Seminal/Serum AMH)"),
        ("Leydig", "Testosterone", "Total Testosterone (nmol/L)"),
        ("Leydig", "FAI_T_to_SHBG", "Free Androgen Index (T/SHBG)"),
        ("Leydig", "T_to_LH", "Testosterone / LH Ratio"),
        ("Leydig", "T_to_E2", "Testosterone / Oestradiol"),
    ]
    target_outcomes = [
        "Normal_Pct", "Head_Defects_Pct", "Midpiece_Neck_Defects_Pct",
        "Tail_Defects_Pct", "Cytoplasmic_Droplet_Pct", "TZI",
        "HDS_Pct", "DFI_Pct", "Prog_Motility_Pct", "Total_Count_M",
    ]

    # Sensitivity mask excluding ID=22 (57.4% measured sperm FA total)
    sens_ok = df["ID"] != 22

    corr_rows = []
    for dom, pred_col, pred_label in predictors:
        xv = df[pred_col].values
        for out_col in target_outcomes:
            yv = df[out_col].values
            rho_raw, p_raw, ci_lo, ci_hi, n_v = bootstrap_spearman_ci(xv, yv, n_boot=1000, seed=42)
            rho_adj, p_adj, adj_lo, adj_hi, _ = bootstrap_partial_spearman_ci(xv, yv, cov_mat, n_boot=1000, seed=42)
            # Sensitivity without ID=22
            rho_s, p_s, _ = partial_spearman(xv[sens_ok], yv[sens_ok], cov_mat[sens_ok])
            corr_rows.append({
                "Domain": dom,
                "Predictor": pred_label,
                "Predictor_Col": pred_col,
                "Outcome": out_col,
                "N": n_v,
                "Spearman_rho": rho_raw,
                "Spearman_CI95": f"[{ci_lo:+.3f}, {ci_hi:+.3f}]",
                "Spearman_p": p_raw,
                "Partial_rho_Adj": rho_adj,
                "Partial_CI95": f"[{adj_lo:+.3f}, {adj_hi:+.3f}]",
                "Partial_p": p_adj,
                "Partial_rho_Excl_ID22": round(rho_s, 3),
            })

    df_corr = pd.DataFrame(corr_rows)
    _, df_corr["Spearman_FDR_q"], _, _ = multipletests(df_corr["Spearman_p"].values, method="fdr_bh")
    _, df_corr["Partial_FDR_q"], _, _ = multipletests(df_corr["Partial_p"].values, method="fdr_bh")
    df_corr.to_csv("results/tables/table7_visem_compartment_correlations.csv", index=False)

    sig_corr = df_corr[(df_corr["Spearman_FDR_q"] < 0.10) | (df_corr["Partial_FDR_q"] < 0.10) | (df_corr["Partial_p"] < 0.01)].sort_values("Partial_p")
    print("\n=== TABLE 7 KEY CORRELATIONS (Unadjusted & Age/BMI/Abstinence-Adjusted, Partial p < 0.01 or FDR q < 0.10) ===")
    cols_show = ["Predictor", "Outcome", "Spearman_rho", "Spearman_FDR_q", "Partial_rho_Adj", "Partial_CI95", "Partial_p", "Partial_FDR_q", "Partial_rho_Excl_ID22"]
    print(sig_corr[cols_show].head(35).round(4).to_string(index=False))

    # --- TABLE 8: MULTIVARIABLE STANDARDIZED REGRESSIONS FOR EACH COMPARTMENT ---
    # Jointly test whether Lipid vs Sertoli vs Leydig axes independently predict anatomical defects after BMI/Age/Abstinence
    reg_preds = [
        "Age (years)", "Body mass index (kg/m²)", "Abstinence time(days)",
        "Sperm_DHA_to_SFA", "Sperm_Serum_DHA_Ratio", "InhibinB_to_FSH",
        "Log_Seminal_AMH", "FAI_T_to_SHBG",
    ]
    reg_rows = []
    for out_col in ["Cytoplasmic_Droplet_Pct", "Midpiece_Neck_Defects_Pct", "Head_Defects_Pct", "Tail_Defects_Pct", "TZI", "HDS_Pct", "DFI_Pct", "Normal_Pct", "Prog_Motility_Pct"]:
        sub = df[[out_col] + reg_preds].dropna().copy()
        # Standardize predictors & outcome for comparable standardized beta
        y_z = (sub[out_col] - sub[out_col].mean()) / sub[out_col].std()
        X_z = sub[reg_preds].apply(lambda c: (c - c.mean()) / c.std())
        X_des = sm.add_constant(X_z)
        fit = sm.OLS(y_z, X_des).fit(cov_type="HC3")
        vifs = [variance_inflation_factor(X_des.values, i) for i in range(1, X_des.shape[1])]
        max_vif = float(max(vifs))
        for j, p_name in enumerate(reg_preds):
            reg_rows.append({
                "Outcome": out_col,
                "Predictor": p_name,
                "Std_Beta": round(float(fit.params[p_name]), 3),
                "HC3_SE": round(float(fit.bse[p_name]), 3),
                "p_val": round(float(fit.pvalues[p_name]), 4),
                "Model_R2": round(float(fit.rsquared), 3),
                "Model_Adj_R2": round(float(fit.rsquared_adj), 3),
                "Model_F_p": round(float(fit.f_pvalue), 5),
                "Max_VIF": round(max_vif, 2),
            })
    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv("results/tables/table8_visem_multivariable_models.csv", index=False)
    print("\n=== TABLE 8: MULTIVARIABLE HC3 MODELS (Significant predictors p < 0.05) ===")
    print(df_reg[df_reg["p_val"] < 0.05].to_string(index=False))


if __name__ == "__main__":
    main()
