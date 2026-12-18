"""
Veterinary Molecular Lipidomics, Seminal PLA2 Remodeling, Cross-Species Domestic PUFA
Partitioning, and Livestock Cryo-/Motility-Proteomics Integration.

Strictly domestic/farmed livestock & poultry species ONLY:
  - Equus caballus (Stallion High vs Low membrane fluidity: 175 isotope-corrected lipids + sterols; Warmblood vs Sumbawa GC-MS)
  - Bos taurus (Fresh vs Cryopreserved sperm proteome: 1,373 proteins, 84 DAPs, GSEA; seminal PLA2 & fLPC; QPM dry mass)
  - Equus asinus (High vs Low motility jack sperm 2,805 proteins & seminal plasma 491 proteins; Martina Franca sperm vs RBC FAME)
  - Sus scrofa, Ovis aries, Oryctolagus cuniculus, Gallus gallus (Domestic fatty acid remodeling, UI/PI, MDA/TAC, Zn2+ dose response)

Author: Computational Andrology & Theriogenology Pipeline
"""

import glob
import os
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE_VET = os.path.join("data", "raw", "veterinary")
OUT_TABLES = os.path.join("results", "tables")
os.makedirs(OUT_TABLES, exist_ok=True)


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() > 0:
        _, q[ok], _, _ = multipletests(p[ok], method="fdr_bh")
    return q


def parse_plus_minus(s):
    txt = str(s).strip()
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:\+/-|\u00b1|\+)\s*(-?\d+(?:\.\d+)?)", txt)
    if m:
        return float(m.group(1)), float(m.group(2))
    m2 = re.search(r"(-?\d+(?:\.\d+)?)", txt)
    if m2:
        return float(m2.group(1)), np.nan
    return np.nan, np.nan


def parse_lipid_chain_info(name, lipid_class):
    s = str(name).strip()
    lc = str(lipid_class).strip()
    is_ether = bool(re.search(r"\bO-|\bP-|\bA\d+:", s))
    is_lyso = lc.lower().startswith("lyso") or s.lower().startswith("lyso")
    # Handle single chains (18:1), summed (38:6 or A32:0), and sphingolipid pair notation (d18:1/16:0)
    pairs = re.findall(r"(\d+)\s*:\s*(\d+)", s)
    if pairs:
        carbons = sum(int(c) for c, _ in pairs)
        db = sum(int(d) for _, d in pairs)
    else:
        carbons, db = np.nan, np.nan
    if np.isfinite(db):
        if db <= 1:
            sat_bin = "SFA_MUFA_0_1DB"
        elif db <= 3:
            sat_bin = "DiTriUnsat_2_3DB"
        elif db <= 5:
            sat_bin = "PUFA_4_5DB"
        else:
            sat_bin = "HUFAPoly_ge6DB"
    else:
        sat_bin = "Unknown"
    return pd.Series({"carbons": carbons, "double_bonds": db, "is_ether": is_ether, "is_lyso": is_lyso, "unsat_stratum": sat_bin})


# ---------------------------------------------------------------------------
# MODULE A: EQUINE LIPIDOME + STEROLS + BREED GC-MS METABOLOME
# ---------------------------------------------------------------------------
def analyze_equine_lipidome_and_gcms():
    xl_path = os.path.join(BASE_VET, "stallion_bicarb_membrane_figshare_17031101.xlsx")
    df_raw = pd.read_excel(xl_path, sheet_name="Phospholipids_isotope_corrected").copy()
    cut_mask = df_raw["Feature"].astype(str).str.lower().str.contains("internal standard", na=False)
    if cut_mask.any():
        cut_pos = int(np.where(cut_mask)[0][0])
        df_pl = df_raw.iloc[:cut_pos].copy()
    else:
        df_pl = df_raw.copy()
    df_pl = df_pl[df_pl["lipid class"].notna() & df_pl["Lipid name"].notna()].reset_index(drop=True)
    df_pl["lipid_class_clean"] = df_pl["lipid class"].astype(str).str.strip()
    hi_cols = [f"High_fluidity_0{i}" for i in range(1, 7)]
    lo_cols = [f"Low_fluidity_0{i}" for i in range(1, 7)]

    chain_info = df_pl.apply(lambda r: parse_lipid_chain_info(r["Lipid name"], r["lipid_class_clean"]), axis=1)
    df_pl = pd.concat([df_pl, chain_info], axis=1)

    # Relative composition (% total phospholipid ion current per stallion & fluidity state)
    # and paired log2FC = log2((High + eps) / (Low + eps)) across 6 paired stallions
    hi_mat = df_pl[hi_cols].apply(pd.to_numeric, errors="coerce").values  # (175, 6)
    lo_mat = df_pl[lo_cols].apply(pd.to_numeric, errors="coerce").values
    hi_tot = np.nansum(hi_mat, axis=0)  # (6,)
    lo_tot = np.nansum(lo_mat, axis=0)
    hi_pct = 100.0 * hi_mat / hi_tot[None, :]
    lo_pct = 100.0 * lo_mat / lo_tot[None, :]

    # CLR per stallion sample
    eps_pct = 1e-4
    hi_log = np.log(hi_pct + eps_pct)
    lo_log = np.log(lo_pct + eps_pct)
    hi_clr = hi_log - np.mean(hi_log, axis=0, keepdims=True)
    lo_clr = lo_log - np.mean(lo_log, axis=0, keepdims=True)

    species_rows = []
    for i, r in df_pl.iterrows():
        hp = hi_pct[i]
        lp = lo_pct[i]
        hc = hi_clr[i]
        lc = lo_clr[i]
        # Paired log2FC on relative compositional abundance AND raw corrected intensity
        l2_pct = np.log2((hp + 1e-5) / (lp + 1e-5))
        l2_raw = np.log2((hi_mat[i] + 1.0) / (lo_mat[i] + 1.0))
        _, p_pct_t = stats.ttest_rel(hp, lp)
        _, p_clr_t = stats.ttest_rel(hc, lc)
        try:
            _, p_pct_w = stats.wilcoxon(hp, lp)
        except Exception:
            p_pct_w = np.nan
        species_rows.append(
            {
                "Feature": r["Feature"],
                "Lipid_name": r["Lipid name"],
                "Lipid_class": str(r["lipid class"]).strip(),
                "Carbons": r["carbons"],
                "Double_bonds": r["double_bonds"],
                "Is_ether": bool(r["is_ether"]),
                "Is_lyso": bool(r["is_lyso"]),
                "Unsat_stratum": r["unsat_stratum"],
                "Low_mean_pct": float(np.mean(lp)),
                "High_mean_pct": float(np.mean(hp)),
                "Mean_pct_diff": float(np.mean(hp - lp)),
                "Mean_log2FC_pct": float(np.mean(l2_pct)),
                "Mean_log2FC_raw": float(np.mean(l2_raw)),
                "CLR_diff": float(np.mean(hc - lc)),
                "p_paired_t_clr": float(p_clr_t),
                "p_paired_t_pct": float(p_pct_t),
                "p_wilcoxon_pct": float(p_pct_w) if np.isfinite(p_pct_w) else np.nan,
            }
        )
    df_sp = pd.DataFrame(species_rows)
    df_sp["q_fdr_clr"] = bh_fdr(df_sp["p_paired_t_clr"].values)
    df_sp["q_fdr_pct"] = bh_fdr(df_sp["p_paired_t_pct"].values)
    df_sp.to_csv(os.path.join(OUT_TABLES, "stallion_175_lipid_species_stats.csv"), index=False)

    # Class-level & structural-stratum aggregation across paired stallions
    def summarize_group(mask, group_name, category_type):
        sub_hi = hi_pct[mask].sum(axis=0)
        sub_lo = lo_pct[mask].sum(axis=0)
        raw_hi = hi_mat[mask].sum(axis=0)
        raw_lo = lo_mat[mask].sum(axis=0)
        diff_pct = sub_hi - sub_lo
        l2_pct = np.log2((sub_hi + 1e-6) / (sub_lo + 1e-6))
        l2_raw = np.log2((raw_hi + 1.0) / (raw_lo + 1.0))
        _, p_t = stats.ttest_rel(sub_hi, sub_lo)
        _, p_t_raw = stats.ttest_rel(np.log2(raw_hi + 1.0), np.log2(raw_lo + 1.0))
        try:
            _, p_w = stats.wilcoxon(sub_hi, sub_lo)
        except Exception:
            p_w = np.nan
        dz = float(np.mean(diff_pct) / np.std(diff_pct, ddof=1)) if np.std(diff_pct, ddof=1) > 0 else np.nan
        return {
            "Category_Type": category_type,
            "Feature_Class": group_name,
            "N_species": int(np.sum(mask)),
            "Low_Fluidity_Mean_SD": f"{np.mean(sub_lo):.2f} +/- {np.std(sub_lo, ddof=1):.2f}",
            "High_Fluidity_Mean_SD": f"{np.mean(sub_hi):.2f} +/- {np.std(sub_hi, ddof=1):.2f}",
            "Mean_pct_diff": round(float(np.mean(diff_pct)), 3),
            "Mean_log2FC_pct": round(float(np.mean(l2_pct)), 3),
            "Mean_log2FC_raw": round(float(np.mean(l2_raw)), 3),
            "Paired_dz_pct": round(dz, 3) if np.isfinite(dz) else np.nan,
            "p_paired_t_pct": float(p_t),
            "p_paired_t_raw_log2": float(p_t_raw),
            "p_wilcoxon_pct": float(p_w) if np.isfinite(p_w) else np.nan,
        }

    group_rows = []
    for lc in sorted(df_pl["lipid_class_clean"].unique()):
        m = (df_pl["lipid_class_clean"] == lc).values
        if np.sum(m) >= 1:
            group_rows.append(summarize_group(m, f"Class_{lc}_pct", "Lipid_Class"))
    for stratum in ["SFA_MUFA_0_1DB", "DiTriUnsat_2_3DB", "PUFA_4_5DB", "HUFAPoly_ge6DB"]:
        m = (df_pl["unsat_stratum"] == stratum).values
        group_rows.append(summarize_group(m, f"Unsat_{stratum}_pct", "Unsaturation_Stratum"))
    group_rows.append(summarize_group(df_pl["is_ether"].values, "Alkyl_Ether_A_and_SemL_pct", "Bond_Stratum"))
    group_rows.append(summarize_group((df_pl["is_ether"] & (df_pl["lipid_class_clean"] != "SemL")).values, "Ether_Phospholipids_excl_SemL_pct", "Bond_Stratum"))
    group_rows.append(summarize_group((~df_pl["is_ether"] & ~df_pl["is_lyso"]).values, "Diacyl_non_lyso_pct", "Bond_Stratum"))
    group_rows.append(summarize_group(df_pl["is_lyso"].values, "Total_Lysophospholipids_pct", "Bond_Stratum"))

    # Per-stallion Weighted Double Bond Index (DBI)
    db_vec = df_pl["double_bonds"].fillna(0).values[:, None]
    dbi_hi = np.sum(hi_pct * db_vec, axis=0) / 100.0
    dbi_lo = np.sum(lo_pct * db_vec, axis=0) / 100.0
    _, p_dbi = stats.ttest_rel(dbi_hi, dbi_lo)
    _, p_dbi_w = stats.wilcoxon(dbi_hi, dbi_lo)
    group_rows.append(
        {
            "Category_Type": "Membrane_Index",
            "Feature_Class": "Weighted_Mean_Double_Bonds_per_PL",
            "N_species": int(len(df_pl)),
            "Low_Fluidity_Mean_SD": f"{np.mean(dbi_lo):.3f} +/- {np.std(dbi_lo, ddof=1):.3f}",
            "High_Fluidity_Mean_SD": f"{np.mean(dbi_hi):.3f} +/- {np.std(dbi_hi, ddof=1):.3f}",
            "Mean_pct_diff": round(float(np.mean(dbi_hi - dbi_lo)), 4),
            "Mean_log2FC_pct": round(float(np.mean(np.log2(dbi_hi / dbi_lo))), 4),
            "Mean_log2FC_raw": np.nan,
            "Paired_dz_pct": round(float(np.mean(dbi_hi - dbi_lo) / np.std(dbi_hi - dbi_lo, ddof=1)), 3),
            "p_paired_t_pct": float(p_dbi),
            "p_paired_t_raw_log2": np.nan,
            "p_wilcoxon_pct": float(p_dbi_w),
        }
    )

    # Sterols: Corrected Cholesterol & Desmosterol aligned to Stallion 1..6
    cd = pd.read_excel(xl_path, sheet_name="Cholesterol_desmosterol")
    # Row 6 = Corrected Cholesterol, Row 7 = Corrected Desmosterol; align High_Fluidity_1..6 and Low_Fluidity_1..6
    chol_hi = np.array([float(cd.loc[6, f"High_Fluidity_{i}"]) for i in range(1, 7)])
    chol_lo = np.array([float(cd.loc[6, f"Low_Fluidity_{i}"]) for i in range(1, 7)])
    des_hi = np.array([float(cd.loc[7, f"High_Fluidity_{i}"]) for i in range(1, 7)])
    des_lo = np.array([float(cd.loc[7, f"Low_Fluidity_{i}"]) for i in range(1, 7)])
    tot_st_hi = chol_hi + des_hi
    tot_st_lo = chol_lo + des_lo
    ratio_dc_hi = des_hi / chol_hi
    ratio_dc_lo = des_lo / chol_lo
    # Sterol to Total PL Ion Intensity Ratio (pmol per 1e6 PL intensity)
    st_pl_hi = tot_st_hi / (hi_tot / 1e6)
    st_pl_lo = tot_st_lo / (lo_tot / 1e6)

    for cname, v_hi, v_lo in [
        ("Cholesterol_corrected_pmol_500k", chol_hi, chol_lo),
        ("Desmosterol_corrected_pmol_500k", des_hi, des_lo),
        ("Total_Sterols_corrected_pmol_500k", tot_st_hi, tot_st_lo),
        ("Desmosterol_to_Cholesterol_Ratio", ratio_dc_hi, ratio_dc_lo),
        ("Sterol_to_TotalPL_Ratio_pmol_per_M_ion", st_pl_hi, st_pl_lo),
    ]:
        _, pt = stats.ttest_rel(v_hi, v_lo)
        try:
            _, pw = stats.wilcoxon(v_hi, v_lo)
        except Exception:
            pw = np.nan
        diff = v_hi - v_lo
        dz = float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else np.nan
        group_rows.append(
            {
                "Category_Type": "Sterol_Homeostasis",
                "Feature_Class": cname,
                "N_species": 1,
                "Low_Fluidity_Mean_SD": f"{np.mean(v_lo):.2f} +/- {np.std(v_lo, ddof=1):.2f}",
                "High_Fluidity_Mean_SD": f"{np.mean(v_hi):.2f} +/- {np.std(v_hi, ddof=1):.2f}",
                "Mean_pct_diff": round(float(np.mean(diff)), 3),
                "Mean_log2FC_pct": round(float(np.mean(np.log2(v_hi / v_lo))), 3),
                "Mean_log2FC_raw": np.nan,
                "Paired_dz_pct": round(dz, 3) if np.isfinite(dz) else np.nan,
                "p_paired_t_pct": float(pt),
                "p_paired_t_raw_log2": np.nan,
                "p_wilcoxon_pct": float(pw) if np.isfinite(pw) else np.nan,
            }
        )

    df_grp = pd.DataFrame(group_rows)
    df_grp["q_fdr_group"] = bh_fdr(df_grp["p_paired_t_pct"].values)
    df_grp.to_csv(os.path.join(OUT_TABLES, "table_vet4_stallion_lipidome_sterols.csv"), index=False)

    print(f"=== EQUINE LIPIDOME + STEROLS (n=6 paired stallions, {len(df_pl)} endogenous PL species) ===")
    print(f"Total PL ion current (High vs Low): {np.mean(hi_tot)/1e6:.2f}M vs {np.mean(lo_tot)/1e6:.2f}M, paired t p={stats.ttest_rel(hi_tot, lo_tot).pvalue:.4f}")
    print(df_grp[["Category_Type", "Feature_Class", "N_species", "Low_Fluidity_Mean_SD", "High_Fluidity_Mean_SD", "Mean_log2FC_pct", "p_paired_t_pct", "q_fdr_group"]].to_string(index=False))
    print("\nTop 10 differentially shifting lipid species (by |CLR_diff| & q < 0.25):")
    top_sp = df_sp.sort_values("p_paired_t_clr").head(12)
    print(top_sp[["Lipid_name", "Lipid_class", "Low_mean_pct", "High_mean_pct", "Mean_log2FC_pct", "CLR_diff", "p_paired_t_clr", "q_fdr_clr"]].to_string(index=False))

    # Also summarize Warmblood vs Sumbawa Stallion GC-MS Breed Metabolome + Quality
    xg_path = os.path.join(BASE_VET, "stallion_gcms_figshare_33656032.xlsx")
    sq_raw = pd.read_excel(xg_path, sheet_name="Sperm quality")
    sq = sq_raw.iloc[3:15, 2:].copy()
    sq.columns = [str(v).strip() for v in sq_raw.iloc[2, 2:].tolist()]
    for c in sq.columns[1:]:
        sq[c] = pd.to_numeric(sq[c], errors="coerce")
    mi_raw = pd.read_excel(xg_path, sheet_name="Metabolite identification")
    mi = mi_raw.iloc[2:18, 3:].copy()
    mi.columns = [str(v).strip() for v in mi_raw.iloc[1, 3:].tolist()]
    for c in mi.columns[2:]:
        mi[c] = pd.to_numeric(mi[c], errors="coerce")
    breed_rows = []
    for table_df, breed_col, skip_cols, tag in [(sq, "Horse", {"Horse"}, "Sperm_Quality"), (mi, "Label", {"Sample", "Label"}, "GCMS_Metabolite")]:
        g_sum = table_df[table_df[breed_col].astype(str).str.strip() == "Sumbawa"]
        g_wb = table_df[table_df[breed_col].astype(str).str.strip() == "Warmblood"]
        for c in table_df.columns:
            if c in skip_cols:
                continue
            vs = g_sum[c].dropna().values
            vw = g_wb[c].dropna().values
            if len(vs) >= 3 and len(vw) >= 3:
                _, pmwu = stats.mannwhitneyu(vs, vw, alternative="two-sided")
                breed_rows.append(
                    {
                        "Domain": tag,
                        "Feature": c,
                        "Sumbawa_Median": round(float(np.median(vs)), 3),
                        "Warmblood_Median": round(float(np.median(vw)), 3),
                        "Ratio_Sumbawa_to_Warmblood": round(float(np.median(vs) / np.median(vw)), 3) if np.median(vw) != 0 else np.nan,
                        "MWU_p": round(float(pmwu), 5),
                    }
                )
    df_br = pd.DataFrame(breed_rows)
    df_br["q_fdr"] = bh_fdr(df_br["MWU_p"].values)
    df_br.to_csv(os.path.join(OUT_TABLES, "stallion_breed_gcms_summary.csv"), index=False)
    print("\n=== STALLION BREED GC-MS + SPERM QUALITY (Sumbawa n=6/8 vs Warmblood n=6/8) ===")
    print(df_br[df_br["MWU_p"] < 0.15].to_string(index=False))


# ---------------------------------------------------------------------------
# MODULE B: STRICTLY DOMESTIC CROSS-SPECIES PUFA & PLA2 REMODELING
# ---------------------------------------------------------------------------
def parse_xml_rows(fn, table_idx_1based):
    root = ET.parse(os.path.join(BASE_VET, fn)).getroot()
    tw = root.findall(".//table-wrap")[table_idx_1based - 1]
    rows = []
    for tr in tw.findall(".//tr"):
        rows.append([" ".join("".join(c.itertext()).split()) for c in tr])
    return rows


def analyze_domestic_pufa_and_pla2():
    records = []

    # 1. Donkey Martina Franca sperm vs RBC membrane (n=26, PMC9817730, Table 3 & Table 4)
    for t_idx, compartment in [(3, "Equus asinus Sperm (n=26)"), (4, "Equus asinus Erythrocyte_Ref (n=26)")]:
        rlist = parse_xml_rows("donkey_pmc9817730.xml", t_idx)
        kv = {}
        for r in rlist:
            if len(r) >= 4:
                key = r[0].strip()
                mean_val = str(r[-2]).replace(",", ".")
                sd_val = str(r[-1]).replace(",", ".")
                try:
                    kv[key] = (float(re.sub(r"[^\d.\-]", "", mean_val)), float(re.sub(r"[^\d.\-]", "", sd_val)))
                except Exception:
                    pass
        records.append(
            {
                "Species_Group": compartment,
                "Diet_or_Condition": "Baseline healthy jacks",
                "Source_PMC": "PMC9817730",
                "C16_0_pct": kv.get("C16:0", (np.nan,))[0],
                "C18_0_pct": kv.get("C18:0", (np.nan,))[0],
                "C18_2n6_pct": kv.get("C18:2", (np.nan,))[0],
                "C20_4n6_pct": kv.get("C20:4", (np.nan,))[0],
                "C22_5n6_pct": kv.get("C22:5", (np.nan,))[0],
                "C22_6n3_pct": kv.get("C22:6", (np.nan,))[0],
                "SFA_pct": kv.get("SFA 1", (np.nan,))[0],
                "PUFA_pct": kv.get("PUFA 5", (np.nan,))[0],
                "Unsat_Index_UI": kv.get("UI 9", kv.get("(UI) 9", (np.nan,)))[0],
                "Peroxid_Index_PI": kv.get("PI 10", kv.get("(PI) 10", (np.nan,)))[0],
                "n6_to_n3_ratio": kv.get("Omega-6/Omega-3", kv.get("Omega-6/omega-3 7", (np.nan,)))[0],
            }
        )

    # 2. Rabbit bucks Control / Flax / Fish (Oryctolagus cuniculus, PMC7011472, Table 7)
    r_rab = parse_xml_rows("rabbit_pmc7011472.xml", 7)
    rab_map = {}
    for r in r_rab:
        joined = " | ".join(r)
        for label, pat in [
            ("C16:0", r"Palmitic.*C16"),
            ("C18:0", r"Stearic.*C18"),
            ("SFA", r"^SFA\b|SFA \|"),
            ("C18:2n-6", r"Linoleic.*C18"),
            ("C20:4n-6", r"Arachidonic.*C20"),
            ("C22:5n-6", r"docosapentaenoic.*22\s*:\s*5n"),
            ("C22:6n-3", r"Docosahexaenoic.*C22\s*:\s*6"),
            ("n-6_PUFA", r"n.6 PUFA$"),
            ("n-3_PUFA", r"n.3 PUFA$"),
            ("n-6/n-3", r"n.6/n.3"),
        ]:
            if any(re.search(pat, cell, re.I) for cell in r[:2]):
                # Find numeric cells corresponding to Control, FLAX, FISH
                nums = []
                for c in r[1:]:
                    if re.search(r"^\d+(?:\.\d+)?[a-c]*$", c.strip()):
                        nums.append(float(re.sub(r"[a-z]+$", "", c.strip())))
                if len(nums) >= 3:
                    rab_map[label] = nums[-4:-1] if len(nums) >= 4 else nums[:3]
    for cond_i, cond in enumerate(["Control_Diet", "Flaxseed_ALA_Diet", "FishOil_DHA_Diet"]):
        records.append(
            {
                "Species_Group": "Oryctolagus cuniculus Sperm",
                "Diet_or_Condition": cond,
                "Source_PMC": "PMC7011472",
                "C16_0_pct": rab_map["C16:0"][cond_i],
                "C18_0_pct": rab_map["C18:0"][cond_i],
                "C18_2n6_pct": rab_map["C18:2n-6"][cond_i],
                "C20_4n6_pct": rab_map["C20:4n-6"][cond_i],
                "C22_5n6_pct": rab_map["C22:5n-6"][cond_i],
                "C22_6n3_pct": rab_map["C22:6n-3"][cond_i],
                "SFA_pct": rab_map["SFA"][cond_i],
                "PUFA_pct": round(rab_map["n-6_PUFA"][cond_i] + rab_map["n-3_PUFA"][cond_i], 2),
                "Unsat_Index_UI": np.nan,
                "Peroxid_Index_PI": np.nan,
                "n6_to_n3_ratio": rab_map["n-6/n-3"][cond_i],
            }
        )

    # 3. Ram Zandi Fish oil vs Control (Ovis aries, PMC4204194, Table 4)
    r_ram = parse_xml_rows("ram_fishoil_pmc4204194.xml", 4)
    ram_kv = {}
    for r in r_ram:
        if len(r) >= 4:
            fa = r[0].strip()
            vals = [parse_plus_minus(c)[0] for c in r[1:4]]
            ram_kv[fa] = vals
    for cond_i, cond in enumerate(["Baseline_PreTrial (n=9)", "Control_After (n=5)", "FishOil_After (n=4)"]):
        c16 = ram_kv.get("C16:0", [np.nan]*3)[cond_i]
        c18 = ram_kv.get("C18:0", [np.nan]*3)[cond_i]
        c182 = ram_kv.get("C18:2", [np.nan]*3)[cond_i]
        c204 = ram_kv.get("C20:4", [np.nan]*3)[cond_i]
        c225 = ram_kv.get("C22:5", [np.nan]*3)[cond_i]
        c226 = ram_kv.get("C22:6", [np.nan]*3)[cond_i]
        records.append(
            {
                "Species_Group": "Ovis aries (Zandi Ram) Sperm",
                "Diet_or_Condition": cond,
                "Source_PMC": "PMC4204194",
                "C16_0_pct": c16,
                "C18_0_pct": c18,
                "C18_2n6_pct": c182,
                "C20_4n6_pct": c204,
                "C22_5n6_pct": c225,
                "C22_6n3_pct": c226,
                "SFA_pct": np.nan,
                "PUFA_pct": np.nan,
                "Unsat_Index_UI": np.nan,
                "Peroxid_Index_PI": np.nan,
                "n6_to_n3_ratio": np.nan,
            }
        )

    # 4. Boar long-chain n-3 FA (Sus scrofa, PMC4756391, Table 5)
    r_boar = parse_xml_rows("boar_omega_pmc4756391.xml", 5)
    boar_kv = {}
    for r in r_boar:
        if len(r) >= 5:
            boar_kv[r[0].strip()] = [parse_plus_minus(c)[0] for c in r[1:5]]
    for cond_i, cond in enumerate(["Control_Diet", "Low_n3_T1", "Mid_n3_T2", "High_n3_T3"]):
        n6 = boar_kv.get("n-6 PUFA", [np.nan]*4)[cond_i]
        n3 = boar_kv.get("n-3 PUFA", [np.nan]*4)[cond_i]
        records.append(
            {
                "Species_Group": "Sus scrofa (Boar) Sperm",
                "Diet_or_Condition": cond,
                "Source_PMC": "PMC4756391",
                "C16_0_pct": boar_kv.get("C16:0", [np.nan]*4)[cond_i],
                "C18_0_pct": boar_kv.get("C18:0", [np.nan]*4)[cond_i],
                "C18_2n6_pct": boar_kv.get("C18:2n-6", [np.nan]*4)[cond_i],
                "C20_4n6_pct": boar_kv.get("C20:4n-6", [np.nan]*4)[cond_i],
                "C22_5n6_pct": np.nan,
                "C22_6n3_pct": boar_kv.get("C22:6n-3", [np.nan]*4)[cond_i],
                "SFA_pct": np.nan,
                "PUFA_pct": round(n6 + n3, 2) if np.isfinite(n6) and np.isfinite(n3) else np.nan,
                "Unsat_Index_UI": np.nan,
                "Peroxid_Index_PI": np.nan,
                "n6_to_n3_ratio": boar_kv.get("Total n-6/n-3", [np.nan]*4)[cond_i],
            }
        )

    # 5. Aged Broiler Rooster Testis FA (Gallus gallus, PMC13634527, Table 5)
    r_chk = parse_xml_rows("broiler_flaxseed_pmc13634527.xml", 5)
    chk_kv = {}
    for r in r_chk:
        if len(r) >= 5:
            chk_kv[r[0].strip()] = [parse_plus_minus(c)[0] for c in r[1:5]]
    for cond_i, cond in enumerate(["Control_Diet", "Flax_P1.4", "Flax_P2.8", "Flax_P4.2"]):
        records.append(
            {
                "Species_Group": "Gallus gallus (Broiler Rooster) Testis",
                "Diet_or_Condition": cond,
                "Source_PMC": "PMC13634527",
                "C16_0_pct": chk_kv.get("Palmitic acid (C16:0)", [np.nan]*4)[cond_i],
                "C18_0_pct": chk_kv.get("Stearic acid (C18:0)", [np.nan]*4)[cond_i],
                "C18_2n6_pct": chk_kv.get("Linoleic acid (C18:2n-6)", [np.nan]*4)[cond_i],
                "C20_4n6_pct": chk_kv.get("Arachidonic acid (C20:4n-6)", [np.nan]*4)[cond_i],
                "C22_5n6_pct": np.nan,
                "C22_6n3_pct": chk_kv.get("Docosahexaenoic acid (DHA)", [np.nan]*4)[cond_i],
                "SFA_pct": np.nan,
                "PUFA_pct": np.nan,
                "Unsat_Index_UI": np.nan,
                "Peroxid_Index_PI": np.nan,
                "n6_to_n3_ratio": np.nan,
            }
        )

    df_pufa = pd.DataFrame(records)
    df_pufa.to_csv(os.path.join(OUT_TABLES, "table_vet4b_domestic_pufa_partitioning.csv"), index=False)

    # STRICTLY EXTRACT ONLY DOMESTIC LIVESTOCK ROWS FROM jakop_2022_pmc8903242.xml (Boar, Stallion, Bull; NEVER Man or Lion!)
    j1 = parse_xml_rows("jakop_2022_pmc8903242.xml", 1)
    j2 = parse_xml_rows("jakop_2022_pmc8903242.xml", 2)
    livestock_cols = {1: "Sus scrofa (Boar, n=10)", 2: "Equus caballus (Stallion, n=8)", 3: "Bos taurus (Bull, n=16)"}
    pla2_rows = []
    for tbl_rows, tbl_tag in [(j1, "Semen_Baseline"), (j2, "PLA2_and_Redox")]:
        for r in tbl_rows:
            if not r or r[0].strip() in ("", "N") and len(r) < 4:
                continue
            metric = r[0].strip()
            if metric == "":
                continue
            row_dict = {"Table": tbl_tag, "Metric": metric}
            for c_i, sp_label in livestock_cols.items():
                row_dict[sp_label] = r[c_i].strip() if c_i < len(r) else ""
            pla2_rows.append(row_dict)
    df_pla2 = pd.DataFrame(pla2_rows)
    df_pla2.to_csv(os.path.join(OUT_TABLES, "livestock_seminal_pla2_jakop_domestic_only.csv"), index=False)

    # Also summarize Boar Zinc Zn2+ bimodal CASA (boar_zinc_t2 & t3) and Boar Pumpkin Oil MDA/TAC (PMC13808570)
    r_pso = parse_xml_rows("boar_pumpkin_oil_pmc13808570.xml", 6)
    print("\n=== STRICTLY DOMESTIC CROSS-SPECIES PUFA PARTITIONING ===")
    print(df_pufa[["Species_Group", "Diet_or_Condition", "C18_2n6_pct", "C20_4n6_pct", "C22_5n6_pct", "C22_6n3_pct", "Source_PMC"]].to_string(index=False))
    print("\n=== STRICTLY LIVESTOCK SEMINAL PLA2 & fLPC (Jakop et al. 2022, Man/Lion EXCLUDED) ===")
    print(df_pla2.to_string(index=False))
    print("\n=== BOAR POST-THAW PUMPKIN SEED OIL MDA / TAC (PMC13808570, Table 6) ===")
    for r in r_pso:
        print(" ", " | ".join(r))


# ---------------------------------------------------------------------------
# MODULE C: DONKEY MOTILITY PROTEOMICS + BOVINE CRYOPROTEOMICS
# ---------------------------------------------------------------------------
def classify_protein_axis(text):
    t = str(text).lower()
    if any(k in t for k in ["dynein", "akap", "tekt", "axonem", "flagell", "outer dense", "spag", "cilium", "tubul", "cfap", "dnah", "dnai"]):
        return "Axoneme_Flagellar_Motility"
    if any(k in t for k in ["phospholip", "lipid", "fatty", "sterol", "cholesterol", "ceramide", "sphing", "membrane", "acrosom", "zona", "spermadhesin", "binder of sperm", "bsp", "pdc-109", "crisp", "izumo"]):
        return "Membrane_Lipid_Acrosome_Binder"
    if any(k in t for k in ["peroxiredoxin", "glutathione", "superoxide", "catalase", "thioredoxin", "heat shock", "hsp", "chaperon", "oxidoreductase", "antioxidant", "lactotransferrin"]):
        return "Redox_Chaperone_Antioxidant"
    if any(k in t for k in ["mitochond", "atp synthase", "cytochrome", "nadh", "citrate", "glycolys", "pyruvate", "lactate", "tufm", "slc25"]):
        return "Mitochondrial_Energy_Metabolism"
    if any(k in t for k in ["protamine", "prm", "histone", "chromatin", "spata", "dna repair"]):
        return "Chromatin_Nuclear_Packaging"
    return "Other_Cellular"


def analyze_livestock_proteomics():
    # 1. Donkey proteomics (Zenodo 18849341)
    d_sp = pd.read_csv(os.path.join(BASE_VET, "donkey_sperm_proteomics_zenodo_18849341.csv"))
    d_sem = pd.read_csv(os.path.join(BASE_VET, "donkey_seminal_proteomics_zenodo_18849341.csv"))

    d_sp["Axis"] = (d_sp["Description"].fillna("") + " " + d_sp["GO_Description"].fillna("")).apply(classify_protein_axis)
    d_sem["Axis"] = (d_sem["Description"].fillna("") + " " + d_sem["GO_Description"].fillna("")).apply(classify_protein_axis)

    d_sp["Sig_clean"] = d_sp["HSM123.vs.LSM123 UP.DOWN"].astype(str).str.strip().str.upper()
    d_sem["Sig_clean"] = d_sem["HSM.vs.LSM UP.DOWN"].astype(str).str.strip().str.upper()

    # Summarize Donkey sperm & seminal by Axis and Sig direction
    donkey_rows = []
    for cohort_name, dfp, fc_col, p_col in [
        ("Equus_asinus_Sperm_2805", d_sp, "HSM123.vs.LSM123 log2FC", "HSM123.vs.LSM123 Pvalue"),
        ("Equus_asinus_Seminal_491", d_sem, "HSM.vs.LSM log2FC", "HSM.vs.LSM Pvalue"),
    ]:
        sig = dfp[dfp[p_col] < 0.05]
        print(f"\n=== {cohort_name}: total={len(dfp)}, P<0.05={len(sig)} (UP_in_HSM={(sig[fc_col]>0).sum()}, DOWN_in_HSM={(sig[fc_col]<0).sum()}) ===")
        for ax, sub in dfp.groupby("Axis"):
            ss = sub[sub[p_col] < 0.05]
            donkey_rows.append(
                {
                    "Dataset": cohort_name,
                    "Functional_Axis": ax,
                    "Total_Quantified": int(len(sub)),
                    "Sig_P_lt_005": int(len(ss)),
                    "UP_HighMotility": int((ss[fc_col] > 0).sum()),
                    "DOWN_HighMotility": int((ss[fc_col] < 0).sum()),
                    "Mean_log2FC_HSM_vs_LSM_all": round(float(sub[fc_col].mean()), 3),
                    "Median_log2FC_sig": round(float(ss[fc_col].median()), 3) if len(ss) else np.nan,
                }
            )
        print("  Top 8 most significant differential proteins:")
        top_d = sig.sort_values(p_col).head(8)
        for _, r in top_d.iterrows():
            print(f"    {r['Description'][:65]} | log2FC={r[fc_col]:+.2f}, p={r[p_col]:.2e}, Axis={r['Axis']}")

    df_dk_ax = pd.DataFrame(donkey_rows)
    df_dk_ax.to_csv(os.path.join(OUT_TABLES, "donkey_proteome_domain_summary.csv"), index=False)

    # 2. Bovine cryopreservation proteomics (Figshare 32032500 / 32032506 / 32032509)
    bov_t1_p = os.path.join(BASE_VET, "bovine_cryo_proteomics_t1_figshare_32032500.xlsx")
    b_all = pd.read_excel(bov_t1_p, sheet_name="All Proteins", header=1)
    b_daps = pd.read_excel(bov_t1_p, sheet_name="All DAPs", header=1)
    b_all.columns = [str(c).strip() for c in b_all.columns]
    b_daps.columns = [str(c).strip() for c in b_daps.columns]

    b_daps["log2CF"] = pd.to_numeric(b_daps["C/F Ratio (log2)"], errors="coerce")
    b_daps["pval"] = pd.to_numeric(b_daps["Ratio P-Value (C/F)"], errors="coerce")
    b_daps["Axis"] = (b_daps["Gene Symbol"].fillna("").astype(str) + " " + b_daps["Protein name"].fillna("").astype(str)).apply(classify_protein_axis)

    bov_rows = []
    for grp, sub in b_daps.groupby("Group"):
        print(f"Bovine DAP Group '{grp}': n={len(sub)}, log2(C/F) median={sub['log2CF'].median():+.3f}")
    for ax, sub in b_daps.groupby("Axis"):
        n_fresh_enr = int((sub["log2CF"] < 0).sum())
        n_cryo_enr = int((sub["log2CF"] > 0).sum())
        bov_rows.append(
            {
                "Dataset": "Bos_taurus_Cryo_vs_Fresh_DAPs",
                "Functional_Axis": ax,
                "Total_DAPs": int(len(sub)),
                "Fresh_Enriched_LostInCryo": n_fresh_enr,
                "Cryo_Enriched_RetainedOrStress": n_cryo_enr,
                "Median_log2_Cryo_vs_Fresh": round(float(sub["log2CF"].median()), 3),
                "Top_Example_Genes": ", ".join(sub.sort_values("pval")["Gene Symbol"].dropna().astype(str).head(4).tolist()),
            }
        )
    df_bov_ax = pd.DataFrame(bov_rows)
    df_bov_ax.to_csv(os.path.join(OUT_TABLES, "bovine_cryoproteome_domain_summary.csv"), index=False)

    # Combine key veterinary PLA2 + Proteomics summary for manuscript Table 5
    t3_p = os.path.join(BASE_VET, "bovine_cryo_proteomics_t3_figshare_32032509.xlsx")
    gsea_top = pd.read_excel(t3_p, sheet_name="Top_Fresh", header=1)
    gsea_bot = pd.read_excel(t3_p, sheet_name="Bottom_Cryopreserved", header=1)
    print(f"\n=== BOVINE CRYOPROTEOME: All Proteins={len(b_all)}, All DAPs={len(b_daps)}, GSEA Top_Fresh terms={gsea_top['ID'].nunique()}, Bottom_Cryo terms={gsea_bot['ID'].nunique()} ===")
    print(df_bov_ax.to_string(index=False))
    print("\nTop 10 depleted vs enriched Bovine proteins (C/F log2):")
    for _, r in b_daps.sort_values("log2CF").head(6).iterrows():
        print(f"  LOST in Cryo: {r['Gene Symbol']} ({str(r['Protein name'])[:55]}) | log2(C/F)={r['log2CF']:+.3f}, p={r['pval']:.2e}")
    for _, r in b_daps.sort_values("log2CF", ascending=False).head(6).iterrows():
        print(f"  UP in Cryo:   {r['Gene Symbol']} ({str(r['Protein name'])[:55]}) | log2(C/F)={r['log2CF']:+.3f}, p={r['pval']:.2e}")

    # Unified integrated summary CSV table_vet5_livestock_pla2_cryo_proteome.csv
    comb = pd.concat(
        [
            df_dk_ax.assign(Layer="Donkey_HSM_vs_LSM_Proteome"),
            df_bov_ax.assign(Layer="Bovine_Cryo_vs_Fresh_Proteome"),
        ],
        ignore_index=True,
    )
    comb.to_csv(os.path.join(OUT_TABLES, "table_vet5_livestock_pla2_cryo_proteome.csv"), index=False)


if __name__ == "__main__":
    analyze_equine_lipidome_and_gcms()
    analyze_domestic_pufa_and_pla2()
    analyze_livestock_proteomics()
