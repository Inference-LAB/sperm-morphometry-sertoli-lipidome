"""
VISEM Sertoli vs. Leydig Endocrine-to-Sperm-Lipidome Bridge Analysis (Table 9)
Tests whether Sertoli markers (Inhibin B, FSH, Inhibin B/FSH, Seminal AMH, Seminal/Serum AMH)
vs. Leydig markers (Testosterone, FAI, T/LH) differentially explain intrinsic testicular DHA
incorporation (Sperm DHA, Sperm/Serum DHA ratio, Serum-adjusted Sperm DHA residual, n-3/n-6 PUFA),
adjusted for Age, BMI, and Abstinence time with BH-FDR correction.
"""
import importlib.util
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

_spec = importlib.util.spec_from_file_location("vis07", "src/07_analyze_visem_lipid_endocrine.py")
vis07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vis07)


def main():
    df = pd.read_csv("data/processed/visem_integrated_85.csv")
    cov = df[["Age (years)", "Body mass index (kg/m²)", "Abstinence time(days)"]].astype(float).values

    hormones = [
        ("Sertoli", "InhibinB", "Serum Inhibin B (ng/L)"),
        ("Sertoli", "FSH", "Serum FSH (IU/L)"),
        ("Sertoli", "InhibinB_to_FSH", "Inhibin B / FSH Ratio"),
        ("Sertoli", "Log_Seminal_AMH", "Log10 Seminal AMH"),
        ("Sertoli", "Log_Seminal_to_Serum_AMH", "Log10(Seminal/Serum AMH)"),
        ("Leydig", "Testosterone", "Total Testosterone (nmol/L)"),
        ("Leydig", "FAI_T_to_SHBG", "Free Androgen Index (T/SHBG)"),
        ("Leydig", "T_to_LH", "Testosterone / LH Ratio"),
    ]
    lipids = [
        ("Sperm_DHA", "Sperm DHA (%)"),
        ("Sperm_n3_to_n6", "Sperm n-3 / n-6 PUFA"),
        ("Sperm_DHA_to_SFA", "Sperm DHA / (C16:0+C18:0)"),
        ("Sperm_Serum_DHA_Ratio", "Sperm/Serum DHA Ratio"),
        ("Testicular_DHA_Enrich_Resid", "Serum-Adjusted Sperm DHA Resid"),
        ("Sperm_LA", "Sperm Linoleic LA (%)"),
    ]

    rows = []
    for axis, h_col, h_lab in hormones:
        for l_col, l_lab in lipids:
            r_raw, p_raw, ci_lo, ci_hi, n_v = vis07.bootstrap_spearman_ci(df[h_col].values, df[l_col].values, n_boot=500, seed=42)
            r_adj, p_adj, adj_lo, adj_hi, n_adj = vis07.bootstrap_partial_spearman_ci(df[h_col].values, df[l_col].values, cov, n_boot=500, seed=42)
            rows.append({
                "Endocrine_Axis": axis,
                "Hormone": h_lab,
                "Lipid_Marker": l_lab,
                "N_Adj": n_adj,
                "Spearman_rho": round(r_raw, 3),
                "Spearman_p": p_raw,
                "Partial_rho_Adj": round(r_adj, 3),
                "Partial_CI95": f"[{adj_lo:+.3f}, {adj_hi:+.3f}]",
                "Partial_p": p_adj,
            })

    out = pd.DataFrame(rows)
    _, out["Spearman_FDR_q"], _, _ = multipletests(out["Spearman_p"].values, method="fdr_bh")
    _, out["Partial_FDR_q"], _, _ = multipletests(out["Partial_p"].values, method="fdr_bh")
    out.to_csv("results/tables/table9_visem_sertoli_lipid_bridge.csv", index=False)
    print("\n=== TABLE 9: SERTOLI VS LEYDIG ENDOCRINE-TO-LIPIDOME BRIDGE (Partial FDR q < 0.05) ===")
    sig = out[out["Partial_FDR_q"] < 0.05].sort_values("Partial_p")
    print(sig[["Endocrine_Axis", "Hormone", "Lipid_Marker", "Partial_rho_Adj", "Partial_CI95", "Partial_FDR_q"]].to_string(index=False))
    print("\n--- Leydig best FDR q across lipidome ---")
    print(out[out["Endocrine_Axis"] == "Leydig"].sort_values("Partial_p")[["Hormone", "Lipid_Marker", "Partial_rho_Adj", "Partial_p", "Partial_FDR_q"]].head(6).to_string(index=False))


if __name__ == "__main__":
    main()
