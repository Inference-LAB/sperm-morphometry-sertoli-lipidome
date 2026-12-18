"""
Veterinary Single-Cell Flow Cytometry (SCSA), Defect Morphology, CASA Kinematics,
Competitive IVF, Sexed-Semen Cryosurvival, Avian MDA-DNA-Kinematics Coupling,
and Strictly Domestic Multi-Taxon Allometry / Hatchery Trout Thermal Drag.

Strictly domestic farm livestock, companion animals, poultry, and farmed fish:
  - Bos taurus (Microfluidic Harvester vs BoviPure vs Frozen-Thawed; Holstein X/Y)
  - Gallus gallus (Gaga rooster EG1%/EG2%/EG3% cryopreservation + MDA)
  - Salmo trutta (Hatchery brown trout thermal drag & head-flagellum scaling)
  - Domestic/farmed SpermTree subset (20 strictly domestic/farmed taxa)

Author: Computational Andrology & Theriogenology Pipeline
"""

import glob
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

BASE_VET = os.path.join("data", "raw", "veterinary")
OUT_TABLES = os.path.join("results", "tables")
os.makedirs(OUT_TABLES, exist_ok=True)


def parse_eu_float(val):
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if s in ("", "NA", "na", "nan", "-", "None"):
        return np.nan
    # Fix typo like "12,,94" or European "71,3" vs thousands "1,234.56"
    s = re.sub(r",+", ",", s)
    if "." in s and "," in s:
        s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) <= 2:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def med_iqr_str(vals, fmt=".2f"):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return "NA"
    q25, q50, q75 = np.percentile(v, [25, 50, 75])
    return f"{q50:{fmt}} [{q25:{fmt}}, {q75:{fmt}}]"


def mean_sd_str(vals, fmt=".2f"):
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return "NA"
    return f"{np.mean(v):{fmt}} +/- {np.std(v, ddof=1) if len(v) > 1 else 0.0:{fmt}}"


def paired_wilcoxon(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    diff = b - a
    if len(diff) < 3 or np.all(diff == 0):
        return np.nan, np.nan
    res = stats.wilcoxon(b, a, zero_method="wilcox")
    sd = np.std(diff, ddof=1)
    dz = float(np.mean(diff) / sd) if sd > 0 else np.nan
    return float(res.pvalue), dz


def map_defect_domain(label: str) -> str:
    s = label.strip().lower()
    if s.startswith("acrosom") or s.startswith("akrosom"):
        return "Acrosome"
    if any(k in s for k in ["vacuole", "crater", "diadem"]):
        return "Head_Nuclear_Vacuole"
    if s.startswith("head") or s.startswith("doubled") or s.startswith("multiple_heads"):
        return "Head_Shape_Folding"
    if s.startswith("neck") or s.startswith("midpiece") or s.startswith("cytoplasmic"):
        return "Neck_Midpiece_Droplet"
    if s.startswith("principal") or s.startswith("tail") or s.startswith("endpiece"):
        return "Tail_Endpiece"
    return "Other"


def parse_fcs2_lmd(path):
    raw = open(path, "rb").read()
    pos = raw.find(b"FCS")
    if pos < 0:
        raise ValueError(f"No FCS header in {path}")
    ts = int(raw[pos + 10 : pos + 18])
    te = int(raw[pos + 18 : pos + 26])
    ds = int(raw[pos + 26 : pos + 34])
    de = int(raw[pos + 34 : pos + 42])
    txt = raw[pos + ts : pos + te + 1].decode("latin1", errors="replace")
    sep = txt[0]
    parts = txt[1:].split(sep)
    kv = {parts[i]: parts[i + 1] for i in range(0, len(parts) - 1, 2)}
    par = int(kv["$PAR"])
    arr = np.frombuffer(raw[pos + ds : pos + de + 1], dtype="<u2")
    n_ev = len(arr) // par
    arr = arr[: n_ev * par].reshape(n_ev, par)
    pnames = [kv.get(f"$P{i}N", f"P{i}") for i in range(1, par + 1)]
    idx = {name: i for i, name in enumerate(pnames)}
    fs = arr[:, idx["FS INT LIN"]].astype(np.float64)
    ss = arr[:, idx["SS INT LIN"]].astype(np.float64)
    fl1_lin = arr[:, idx["FL1 INT LIN"]].astype(np.float64)
    fl3_lin = arr[:, idx["FL3 INT LIN"]].astype(np.float64)
    fl1_log = arr[:, idx["FL1 INT LOG"]].astype(np.float64)
    fl3_log = arr[:, idx["FL3 INT LOG"]].astype(np.float64)
    # Standard sperm scatter + chromatin fluorescence gate (exclude debris and double-saturated saturation floor)
    gate = (fs > 20) & (fs < 1023) & ((fl1_lin + fl3_lin) > 50)
    fl1_g = fl1_lin[gate]
    fl3_g = fl3_lin[gate]
    tot = fl1_g + fl3_g
    alpha_t = fl3_g / tot
    # Adaptive main-cluster mode + Evenson SCSA threshold (~alpha_T > 0.28 and > mode + 3*robustSD)
    med_at = np.median(alpha_t)
    mad_at = np.median(np.abs(alpha_t - med_at)) * 1.4826
    # High DNA stainability (HDS): excessive green fluorescence (> median + 2.5*IQR or > 99th norm threshold)
    fl1_log_g = fl1_log[gate]
    q75_g, q25_g = np.percentile(fl1_g, [75, 25])
    hds_thr = np.median(fl1_g) + 2.5 * (q75_g - q25_g)
    return {
        "n_raw": int(n_ev),
        "n_gated": int(gate.sum()),
        "alpha_t_median": float(med_at),
        "alpha_t_mean": float(np.mean(alpha_t)),
        "alpha_t_sd": float(np.std(alpha_t, ddof=1)),
        "alpha_t_robust_sd": float(mad_at),
        "dfi_028_pct": float(100.0 * np.mean(alpha_t > 0.28)),
        "dfi_030_pct": float(100.0 * np.mean(alpha_t > 0.30)),
        "dfi_robust4sd_pct": float(100.0 * np.mean(alpha_t > (med_at + 4.0 * mad_at))),
        "hds_pct": float(100.0 * np.mean(fl1_g > hds_thr)),
        "fl1_lin_median": float(np.median(fl1_g)),
        "fl3_lin_median": float(np.median(fl3_g)),
        "fs_median": float(np.median(fs[gate])),
        "ss_median": float(np.median(ss[gate])),
        "alpha_t_vals": alpha_t,
    }


def analyze_bovine_harvester():
    hdir = os.path.join(BASE_VET, "bull_harvester_zenodo_8089418")
    # 1A. Morphology (18 CSVs; handle ';' vs '\t', filter digit columns only, drop '0' blank rows)
    morph_rows = []
    total_morph_cells = 0
    for bull_i in range(1, 7):
        bull = f"Bull{bull_i}"
        for trt in ["Frozen-thawed", "BoviPure", "Harvester"]:
            fp = os.path.join(hdir, f"Morph_{bull}_{trt}.csv")
            df = pd.read_csv(fp, sep=None, engine="python", encoding="utf-8-sig")
            df = df[df.iloc[:, 0].astype(str).str.strip().isin(["0", "nan", ""]) == False].copy()
            defect_names = df.iloc[:, 0].astype(str).str.strip().tolist()
            cell_cols = [c for c in df.columns[1:] if str(c).strip().isdigit()]
            mat = df[cell_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
            mat = (mat > 0).astype(int)
            valid_cols = mat.shape[1]
            total_morph_cells += valid_cols
            cell_defects = mat.sum(axis=0)
            row = {
                "Bull": bull,
                "Treatment": trt,
                "N_cells": int(valid_cols),
                "Normal_pct": float(100.0 * np.mean(cell_defects == 0)),
                "AnyDefect_pct": float(100.0 * np.mean(cell_defects >= 1)),
                "MultiDefect_pct": float(100.0 * np.mean(cell_defects >= 2)),
                "Mean_Defects_Per_Cell": float(np.mean(cell_defects)),
            }
            for dom in ["Acrosome", "Head_Nuclear_Vacuole", "Head_Shape_Folding", "Neck_Midpiece_Droplet", "Tail_Endpiece"]:
                idx = [i for i, dname in enumerate(defect_names) if map_defect_domain(dname) == dom]
                dom_flag = mat[idx, :].sum(axis=0) > 0 if idx else np.zeros(valid_cols, dtype=bool)
                row[f"{dom}_pct"] = float(100.0 * np.mean(dom_flag))
            morph_rows.append(row)
    df_morph = pd.DataFrame(morph_rows)
    print(f"Morphology parsed cleanly across 18 files: {total_morph_cells:,} individual spermatozoa")

    # 1B. SCSA flow cytometry (36 LMD files)
    scsa_file_rows = []
    for lmd in sorted(glob.glob(os.path.join(hdir, "SCSA_*.LMD"))):
        bn = os.path.basename(lmd)
        m = re.match(r"SCSA_(Bull\d+)_([a-zA-Z]+)", bn)
        bull = m.group(1)
        raw_t = m.group(2).lower()
        trt = {"frozenthawed": "Frozen-thawed", "gradient": "BoviPure", "harvester": "Harvester"}[raw_t]
        res = parse_fcs2_lmd(lmd)
        res_clean = {k: v for k, v in res.items() if k != "alpha_t_vals"}
        res_clean["Bull"] = bull
        res_clean["Treatment"] = trt
        res_clean["File"] = bn
        scsa_file_rows.append(res_clean)
    df_scsa_files = pd.DataFrame(scsa_file_rows)
    df_scsa = (
        df_scsa_files.groupby(["Bull", "Treatment"], as_index=False)
        .agg(
            N_runs=("File", "count"),
            N_gated_total=("n_gated", "sum"),
            alpha_t_median=("alpha_t_median", "mean"),
            alpha_t_mean=("alpha_t_mean", "mean"),
            alpha_t_sd=("alpha_t_sd", "mean"),
            dfi_028_pct=("dfi_028_pct", "mean"),
            dfi_030_pct=("dfi_030_pct", "mean"),
            dfi_robust4sd_pct=("dfi_robust4sd_pct", "mean"),
            hds_pct=("hds_pct", "mean"),
            fl1_lin_median=("fl1_lin_median", "mean"),
            fl3_lin_median=("fl3_lin_median", "mean"),
        )
    )

    # 1C. CASA Bull 1..6 (30 min matched + Nativ/BoviPure 5/15/30 min)
    casa_frames = []
    for bull_i in range(1, 7):
        fp = os.path.join(hdir, f"CASA_Bull{bull_i}.csv")
        dfc = pd.read_csv(fp, sep=";").copy()
        dfc = pd.concat(
            [dfc, pd.DataFrame({"Bull": f"Bull{bull_i}", "batch_clean": dfc["batch_number"].astype(str).str.strip().str.lower()})],
            axis=1,
        )
        casa_frames.append(dfc)
    df_casa_all = pd.concat(casa_frames, ignore_index=True)
    df_casa_all = df_casa_all[df_casa_all["batch_clean"].notna() & (df_casa_all["batch_clean"] != "nan")].copy()
    df_casa_all["Treatment"] = df_casa_all["batch_clean"].apply(
        lambda s: "Frozen-thawed" if s.startswith("nativ") else ("BoviPure" if s.startswith("bovipure") else ("Harvester" if s.startswith("harvester") else "Other"))
    )
    df_casa_all["Timepoint"] = df_casa_all["batch_clean"].apply(
        lambda s: "5min" if "5min" in s and "15" not in s else ("15min" if "15min" in s else ("30min" if "30min" in s else "Other"))
    )
    casa_30 = (
        df_casa_all[df_casa_all["Timepoint"] == "30min"]
        .groupby(["Bull", "Treatment"], as_index=False)[
            [
                "motile_percent_of_total",
                "progressive_percent_of_total",
                "progressive_mean_vcl",
                "progressive_mean_vsl",
                "progressive_mean_vap",
                "progressive_mean_alh",
                "progressive_mean_bcf",
                "progressive_mean_lin",
                "progressive_mean_str",
            ]
        ]
        .mean()
    )

    # 1D. IVF Competitive Assay (12 dye-swapped experiments, 6 bulls)
    df_fert = pd.read_csv(os.path.join(hdir, "Data_FertAssay.csv"), sep=";")
    df_fert.columns = df_fert.columns.str.strip()
    df_fert["Harv_ms_pct_of_ms"] = 100.0 * df_fert["N_msZygotes_Harvester"] / df_fert["N_Zygotes_monosperm(ms)"]
    df_fert["Bovi_ms_pct_of_ms"] = 100.0 * df_fert["N_msZygotes_BoviPure"] / df_fert["N_Zygotes_monosperm(ms)"]
    df_fert["Harv_ms_pct_of_fert"] = 100.0 * df_fert["N_msZygotes_Harvester"] / df_fert["N_Zygotes_fertilized"]
    df_fert["Bovi_ms_pct_of_fert"] = 100.0 * df_fert["N_msZygotes_BoviPure"] / df_fert["N_Zygotes_fertilized"]
    fert_bull = (
        df_fert.groupby("Bull", as_index=False)
        .agg(
            N_exp=("Experiment_number", "count"),
            N_Zygotes_total=("N_Zygotes_total", "sum"),
            N_Zygotes_fert=("N_Zygotes_fertilized", "sum"),
            N_Zygotes_ms=("N_Zygotes_monosperm(ms)", "sum"),
            N_ms_Harvester=("N_msZygotes_Harvester", "sum"),
            N_ms_BoviPure=("N_msZygotes_BoviPure", "sum"),
            N_inZona_Harvester=("N_sperm_inZona_Harvester", "sum"),
            N_inZona_BoviPure=("N_sperm_inZona_BoviPure", "sum"),
            N_psPen_Harvester=("N_penetrated_sperm_psZygotes_Harvester", "sum"),
            N_psPen_BoviPure=("N_penetrated_sperm_psZygotes_BoviPure", "sum"),
        )
    )
    fert_bull["Harv_share_ms_pct"] = 100.0 * fert_bull["N_ms_Harvester"] / fert_bull["N_Zygotes_ms"]
    fert_bull["Bovi_share_ms_pct"] = 100.0 * fert_bull["N_ms_BoviPure"] / fert_bull["N_Zygotes_ms"]

    # Merge Bull-level Morph + SCSA + CASA30 + Fert
    merged = df_morph.merge(df_scsa, on=["Bull", "Treatment"]).merge(casa_30, on=["Bull", "Treatment"])
    merged.to_csv(os.path.join(OUT_TABLES, "bovine_harvester_bull_level.csv"), index=False)
    df_fert.to_csv(os.path.join(OUT_TABLES, "bovine_ivf_replicate_level.csv"), index=False)

    # Summary statistics table across 3 treatments (n=6 paired bulls)
    metrics = [
        ("Normal_pct", "Defect-free spermatozoa (%)"),
        ("MultiDefect_pct", "Multiple defects (>=2 lesions, %)"),
        ("Mean_Defects_Per_Cell", "Mean anatomical lesions per cell"),
        ("Acrosome_pct", "Acrosomal lesion prevalence (%)"),
        ("Head_Nuclear_Vacuole_pct", "Nuclear vacuole / crater defect (%)"),
        ("Head_Shape_Folding_pct", "Head shape / folded defect (%)"),
        ("Neck_Midpiece_Droplet_pct", "Neck / midpiece / cytoplasmic droplet (%)"),
        ("Tail_Endpiece_pct", "Principal / endpiece tail defect (%)"),
        ("dfi_028_pct", "SCSA DNA fragmentation index (%DFI > 0.28)"),
        ("alpha_t_median", "SCSA median alpha_T [FL3 / (FL1 + FL3)]"),
        ("hds_pct", "SCSA high DNA stainability (%HDS)"),
        ("motile_percent_of_total", "CASA 30-min total motility (%)"),
        ("progressive_percent_of_total", "CASA 30-min progressive motility (%)"),
        ("progressive_mean_vcl", "CASA 30-min progressive VCL (um/s)"),
        ("progressive_mean_vsl", "CASA 30-min progressive VSL (um/s)"),
        ("progressive_mean_alh", "CASA 30-min progressive ALH (um)"),
    ]
    summary_rows = []
    piv_base = {trt: merged[merged["Treatment"] == trt].sort_values("Bull") for trt in ["Frozen-thawed", "BoviPure", "Harvester"]}
    for col, label in metrics:
        ft = piv_base["Frozen-thawed"][col].values
        bp = piv_base["BoviPure"][col].values
        hv = piv_base["Harvester"][col].values
        _, p_friedman = stats.friedmanchisquare(ft, bp, hv)
        p_ft_bp, dz_ft_bp = paired_wilcoxon(ft, bp)
        p_ft_hv, dz_ft_hv = paired_wilcoxon(ft, hv)
        p_bp_hv, dz_bp_hv = paired_wilcoxon(bp, hv)
        summary_rows.append(
            {
                "Endpoint": label,
                "Column": col,
                "FrozenThawed_Med_IQR": med_iqr_str(ft),
                "BoviPure_Med_IQR": med_iqr_str(bp),
                "Harvester_Med_IQR": med_iqr_str(hv),
                "FrozenThawed_Mean_SD": mean_sd_str(ft),
                "BoviPure_Mean_SD": mean_sd_str(bp),
                "Harvester_Mean_SD": mean_sd_str(hv),
                "Friedman_p": round(float(p_friedman), 5),
                "Wilcoxon_FT_vs_BoviPure_p": round(p_ft_bp, 5) if np.isfinite(p_ft_bp) else np.nan,
                "Wilcoxon_FT_vs_Harvester_p": round(p_ft_hv, 5) if np.isfinite(p_ft_hv) else np.nan,
                "Wilcoxon_BoviPure_vs_Harvester_p": round(p_bp_hv, 5) if np.isfinite(p_bp_hv) else np.nan,
                "Paired_dz_FT_to_Harvester": round(dz_ft_hv, 3) if np.isfinite(dz_ft_hv) else np.nan,
                "Paired_dz_BoviPure_to_Harvester": round(dz_bp_hv, 3) if np.isfinite(dz_bp_hv) else np.nan,
            }
        )

    # Competitive IVF paired comparison across n=12 dye-swapped replicates AND n=6 bulls
    p_ivf_rep, dz_ivf_rep = paired_wilcoxon(df_fert["N_msZygotes_BoviPure"], df_fert["N_msZygotes_Harvester"])
    p_zona_rep, dz_zona_rep = paired_wilcoxon(df_fert["N_sperm_inZona_BoviPure"], df_fert["N_sperm_inZona_Harvester"])
    p_ivf_bull, _ = paired_wilcoxon(fert_bull["N_ms_BoviPure"], fert_bull["N_ms_Harvester"])
    ivf_row = {
        "Endpoint": "Competitive IVF monospermic zygotes per replicate (n=12)",
        "Column": "N_msZygotes",
        "FrozenThawed_Med_IQR": "NA",
        "BoviPure_Med_IQR": med_iqr_str(df_fert["N_msZygotes_BoviPure"], ".1f"),
        "Harvester_Med_IQR": med_iqr_str(df_fert["N_msZygotes_Harvester"], ".1f"),
        "FrozenThawed_Mean_SD": "NA",
        "BoviPure_Mean_SD": mean_sd_str(df_fert["N_msZygotes_BoviPure"]),
        "Harvester_Mean_SD": mean_sd_str(df_fert["N_msZygotes_Harvester"]),
        "Friedman_p": np.nan,
        "Wilcoxon_FT_vs_BoviPure_p": np.nan,
        "Wilcoxon_FT_vs_Harvester_p": np.nan,
        "Wilcoxon_BoviPure_vs_Harvester_p": round(p_ivf_rep, 5),
        "Paired_dz_FT_to_Harvester": np.nan,
        "Paired_dz_BoviPure_to_Harvester": round(dz_ivf_rep, 3),
    }
    zona_row = {
        "Endpoint": "Competitive IVF zona-bound spermatozoa per replicate (n=12)",
        "Column": "N_sperm_inZona",
        "FrozenThawed_Med_IQR": "NA",
        "BoviPure_Med_IQR": med_iqr_str(df_fert["N_sperm_inZona_BoviPure"], ".1f"),
        "Harvester_Med_IQR": med_iqr_str(df_fert["N_sperm_inZona_Harvester"], ".1f"),
        "FrozenThawed_Mean_SD": "NA",
        "BoviPure_Mean_SD": mean_sd_str(df_fert["N_sperm_inZona_BoviPure"]),
        "Harvester_Mean_SD": mean_sd_str(df_fert["N_sperm_inZona_Harvester"]),
        "Friedman_p": np.nan,
        "Wilcoxon_FT_vs_BoviPure_p": np.nan,
        "Wilcoxon_FT_vs_Harvester_p": np.nan,
        "Wilcoxon_BoviPure_vs_Harvester_p": round(p_zona_rep, 5),
        "Paired_dz_FT_to_Harvester": np.nan,
        "Paired_dz_BoviPure_to_Harvester": round(dz_zona_rep, 3),
    }
    summary_rows.extend([ivf_row, zona_row])
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(OUT_TABLES, "table_vet3_bovine_harvester_scsa_ivf.csv"), index=False)

    print("=== BOVINE HARVESTER vs BOVIPURE vs FROZEN-THAWED (n=6 bulls; 3,600 cells; 36 FCS files; 12 IVF runs) ===")
    print(f"Total gated SCSA events across 36 LMD files: {int(df_scsa_files['n_gated'].sum()):,} / {int(df_scsa_files['n_raw'].sum()):,}")
    print(df_sum[["Endpoint", "FrozenThawed_Med_IQR", "BoviPure_Med_IQR", "Harvester_Med_IQR", "Friedman_p", "Wilcoxon_BoviPure_vs_Harvester_p"]].to_string(index=False))
    print(
        f"\nCompetitive IVF pooled totals (12 dye-swapped experiments, {int(df_fert['N_Zygotes_total'].sum())} total oocytes, "
        f"{int(df_fert['N_Zygotes_fertilized'].sum())} fertilized, {int(df_fert['N_Zygotes_monosperm(ms)'].sum())} monospermic): "
        f"Harvester={int(df_fert['N_msZygotes_Harvester'].sum())} ({100*df_fert['N_msZygotes_Harvester'].sum()/df_fert['N_Zygotes_monosperm(ms)'].sum():.1f}%) "
        f"vs BoviPure={int(df_fert['N_msZygotes_BoviPure'].sum())} ({100*df_fert['N_msZygotes_BoviPure'].sum()/df_fert['N_Zygotes_monosperm(ms)'].sum():.1f}%), "
        f"binomial p={stats.binomtest(int(df_fert['N_msZygotes_Harvester'].sum()), int(df_fert['N_msZygotes_Harvester'].sum()+df_fert['N_msZygotes_BoviPure'].sum()), 0.5).pvalue:.3e}"
    )

    # Check within-Bovine paired correlations (n=12 selection pairs: Harvester vs BoviPure per bull -> IVF delta)
    hv_b = piv_base["Harvester"].set_index("Bull")
    bp_b = piv_base["BoviPure"].set_index("Bull")
    fb_b = fert_bull.set_index("Bull")
    delta_ivf_ms = fb_b["Harv_share_ms_pct"] - fb_b["Bovi_share_ms_pct"]
    delta_dfi = hv_b["dfi_028_pct"] - bp_b["dfi_028_pct"]
    delta_prog = hv_b["progressive_percent_of_total"] - bp_b["progressive_percent_of_total"]
    delta_norm = hv_b["Normal_pct"] - bp_b["Normal_pct"]
    print("Bull-level (n=6) deltas Harvester - BoviPure:")
    for bull in hv_b.index:
        print(
            f"  {bull}: dNormal={delta_norm[bull]:+.1f}%, dDFI={delta_dfi[bull]:+.2f}%, "
            f"dProg={delta_prog[bull]:+.1f}%, IVF_Harv_share={fb_b.loc[bull,'Harv_share_ms_pct']:.1f}% vs Bovi={fb_b.loc[bull,'Bovi_share_ms_pct']:.1f}%"
        )


# ---------------------------------------------------------------------------
# 2. COHORT B: HOLSTEIN X/Y SEXED SEMEN CRYOSURVIVAL (ZENODO 21634301)
# ---------------------------------------------------------------------------
def analyze_holstein_xy():
    xp = os.path.join(BASE_VET, "holstein_bull_xy_zenodo_21634301.xlsx")
    df_fresh = pd.read_excel(xp, sheet_name="Fresh Semen")
    for col in ["volume", "pH", "motility", "viability", "abnormality", "concentration", "tms"]:
        df_fresh[col] = df_fresh[col].apply(parse_eu_float)

    df_sexed = pd.read_excel(xp, sheet_name="After sexed")
    for col in ["motility", "motility before freezing", "viability", "concentration", "abnormality", "tms"]:
        df_sexed[col] = df_sexed[col].apply(parse_eu_float)

    df_post = pd.read_excel(xp, sheet_name="Post-thaw quality")
    post_cols = ["motility", "viability", "concentration", "abnormality", "tms", "motile", "progressive", "dcl", "dsl", "dap", "vcl", "vsl", "vap", "bcf", "alh", "str", "lin", "wob"]
    for col in post_cols:
        df_post[col] = df_post[col].apply(parse_eu_float)

    df_xy = pd.read_excel(xp, sheet_name="X-Y Enriched")
    df_xy["proportion"] = df_xy["proportion"].apply(parse_eu_float)
    df_xy["layer_clean"] = df_xy["layer"].astype(str).str.strip().str.lower()
    df_xy["sperm_clean"] = df_xy["sperm"].astype(str).str.strip().str.lower()
    df_post["layer_clean"] = df_post["layer"].astype(str).str.strip().str.lower()
    df_sexed["layer_clean"] = df_sexed["layer"].astype(str).str.strip().str.lower()

    # Merge target-sex enrichment (upper=Y, lower=X, wait verify which sperm dominates each layer!)
    xy_wide = df_xy.pivot_table(index=["replicate", "treatment", "layer_clean"], columns="sperm_clean", values="proportion", aggfunc="first").reset_index()
    m_post = df_post.merge(xy_wide, on=["replicate", "treatment", "layer_clean"], how="left")
    m_post["motility_loss_pctpts"] = df_sexed.set_index(["replicate", "treatment", "layer_clean"]).loc[
        list(zip(m_post["replicate"], m_post["treatment"], m_post["layer_clean"])), "motility"
    ].values - m_post["motility"]
    m_post["viability_loss_pctpts"] = df_sexed.set_index(["replicate", "treatment", "layer_clean"]).loc[
        list(zip(m_post["replicate"], m_post["treatment"], m_post["layer_clean"])), "viability"
    ].values - m_post["viability"]

    # Check enrichment by layer
    print("\n=== HOLSTEIN X/Y SEXED SEMEN (n=80 vials; 10 bulls x 4 protocols x 2 layers) ===")
    print("Fresh Semen medians (n=10): Motility=", med_iqr_str(df_fresh["motility"], ".1f"), "Viability=", med_iqr_str(df_fresh["viability"], ".1f"), "Abnorm=", med_iqr_str(df_fresh["abnormality"], ".2f"))
    for lyr in ["upper", "lower"]:
        sub = m_post[m_post["layer_clean"] == lyr]
        print(f"Layer {lyr} (n={len(sub)}): X%={mean_sd_str(sub['x'], '.1f')}, Y%={mean_sd_str(sub['y'], '.1f')}, Post-thaw Motility={med_iqr_str(sub['motility'], '.1f')}, Viability={med_iqr_str(sub['viability'], '.1f')}, VCL={med_iqr_str(sub['vcl'], '.1f')}")

    rows = []
    # Compare across T1..T4 (n=20 vials each) and Upper vs Lower (n=40 paired)
    endpoints = [
        ("motility", "Post-thaw subjective motility (%)"),
        ("viability", "Post-thaw viability (%)"),
        ("abnormality", "Post-thaw total abnormality (%)"),
        ("progressive", "CASA progressive motility (%)"),
        ("vcl", "CASA curvilinear velocity VCL (um/s)"),
        ("vsl", "CASA straight-line velocity VSL (um/s)"),
        ("vap", "CASA average path velocity VAP (um/s)"),
        ("alh", "CASA amplitude lateral head ALH (um)"),
        ("lin", "CASA linearity LIN (%)"),
        ("motility_loss_pctpts", "Cryo motility drop (pre - post, pct pts)"),
        ("viability_loss_pctpts", "Cryo viability drop (pre - post, pct pts)"),
    ]
    up = m_post[m_post["layer_clean"] == "upper"].sort_values(["replicate", "treatment"])
    lo = m_post[m_post["layer_clean"] == "lower"].sort_values(["replicate", "treatment"])
    for col, label in endpoints:
        t_vals = [m_post[m_post["treatment"] == t][col].dropna().values for t in ["T1", "T2", "T3", "T4"]]
        kw_h, kw_p = stats.kruskal(*t_vals)
        p_ul, dz_ul = paired_wilcoxon(lo[col].values, up[col].values)
        rows.append(
            {
                "Endpoint": label,
                "T1_BSA2_Med_IQR": med_iqr_str(t_vals[0]),
                "T2_EWA2_Med_IQR": med_iqr_str(t_vals[1]),
                "T3_BSA3_Med_IQR": med_iqr_str(t_vals[2]),
                "T4_EWA3_Med_IQR": med_iqr_str(t_vals[3]),
                "Kruskal_T1_T4_p": round(float(kw_p), 6),
                "UpperLayer_XDom_Med_IQR": med_iqr_str(up[col].values),
                "LowerLayer_YDom_Med_IQR": med_iqr_str(lo[col].values),
                "Wilcoxon_Upper_vs_Lower_p": round(p_ul, 5) if np.isfinite(p_ul) else np.nan,
                "Paired_dz_Lower_to_Upper": round(dz_ul, 3) if np.isfinite(dz_ul) else np.nan,
            }
        )
    df_xy_sum = pd.DataFrame(rows)
    df_xy_sum.to_csv(os.path.join(OUT_TABLES, "table_vet3b_holstein_xy_postthaw.csv"), index=False)
    print(df_xy_sum[["Endpoint", "T1_BSA2_Med_IQR", "T2_EWA2_Med_IQR", "T3_BSA3_Med_IQR", "T4_EWA3_Med_IQR", "Kruskal_T1_T4_p", "Wilcoxon_Upper_vs_Lower_p"]].to_string(index=False))

    # Spearman correlations between X%/Y% purity and kinematics
    for col in ["motility", "viability", "progressive", "vcl", "vap"]:
        rho, p = stats.spearmanr(m_post["y"], m_post[col], nan_policy="omit")
        print(f"  Spearman Y-proportion vs {col} (n=80): rho={rho:+.3f}, p={p:.4f}")


# ---------------------------------------------------------------------------
# 3. COHORT C: ROOSTER (GALLUS GALLUS) CRYOPRESERVATION + MDA + KINEMATICS
# ---------------------------------------------------------------------------
def analyze_rooster_gaga():
    xp = os.path.join(BASE_VET, "chicken_semen_zenodo_25179149.xlsx")
    # Fresh semen evaluation (U1..U10 at rows 2:12)
    df_fr = pd.read_excel(xp, sheet_name="Fresh semen").iloc[2:12, 1:].copy()
    df_fr.columns = ["Rep", "Vol", "Colour", "Consistency", "pH", "Conc", "MassMot", "Motility", "Viability", "Abnormality", "Membrane", "DNA_damage"]
    for c in ["Vol", "pH", "Conc", "Motility", "Viability", "Abnormality", "Membrane", "DNA_damage"]:
        df_fr[c] = df_fr[c].apply(parse_eu_float)

    def read_pre_post_sheet(sheet_name, has_gap_col=True):
        d = pd.read_excel(xp, sheet_name=sheet_name)
        # Find row containing 'Replication' in any cell
        hdr_idx = None
        for r_i in range(min(5, len(d))):
            row_vals = [str(v).strip() for v in d.iloc[r_i].tolist()]
            if "Replication" in row_vals:
                hdr_idx = r_i
                rep_cols = [c_i for c_i, v in enumerate(row_vals) if v == "Replication"]
                break
        r_start = hdr_idx + 1
        r_end = r_start + 10
        recs = []
        # Before & Post blocks
        labels = ["Pre", "Post"] if len(rep_cols) == 2 else ["Post"]
        for stage, c0 in zip(labels, rep_cols):
            for r in range(r_start, r_end):
                rep = str(d.iloc[r, c0]).strip()
                for j, trt in enumerate(["EG1%", "EG2%", "EG3%"]):
                    recs.append({"Rep": rep, "Treatment": trt, "Stage": stage, "Value": parse_eu_float(d.iloc[r, c0 + 1 + j])})
        return pd.DataFrame(recs)

    frames = {}
    for sname, key in [
        ("Motility", "Motility"),
        ("Viability", "Viability"),
        ("Abnormality", "Abnormality"),
        ("Integrites membrane plasma", "Membrane_Integrity"),
        ("DNA Damage", "DNA_Damage"),
        ("MDA post thawing", "MDA"),
        ("Recovery Rate", "Recovery_Rate"),
    ]:
        frames[key] = read_pre_post_sheet(sname)

    # Build wide Pre and Post table keyed by RepNum (1..10) + Treatment
    wide_rows = []
    for trt in ["EG1%", "EG2%", "EG3%"]:
        for rep_i in range(1, 11):
            rep_str = f"U{rep_i}"
            row = {"RepNum": rep_i, "Rep": rep_str, "Treatment": trt}
            for key, dfk in frames.items():
                pre = dfk[(dfk["Rep"] == rep_str) & (dfk["Treatment"] == trt) & (dfk["Stage"] == "Pre")]["Value"]
                post = dfk[(dfk["Rep"] == rep_str) & (dfk["Treatment"] == trt) & (dfk["Stage"] == "Post")]["Value"]
                if len(pre):
                    row[f"{key}_Pre"] = float(pre.iloc[0])
                if len(post):
                    row[f"{key}_Post"] = float(post.iloc[0])
            wide_rows.append(row)
    df_rooster = pd.DataFrame(wide_rows)

    # Parse Kinematics Data (blocks rows 1..10 EG1%, 13..22 EG2%, 25..34 EG3%)
    kd = pd.read_excel(xp, sheet_name="Kinematics Data")
    kin_metrics = ["DAP", "DSL", "DCL", "VAP", "VSL", "VCL", "STR", "LIN", "ALH", "BCF", "WOB"]
    col_starts = [kd.columns.get_loc(m) for m in kin_metrics]
    k_rows = []
    for trt, r_lo, r_hi in [("EG1%", 1, 11), ("EG2%", 13, 23), ("EG3%", 25, 35)]:
        for r in range(r_lo, r_hi):
            rep_i = int(parse_eu_float(kd.iloc[r, 2]))
            krow = {"RepNum": rep_i, "Treatment": trt}
            for km, c_i in zip(kin_metrics, col_starts):
                krow[f"{km}_Pre"] = parse_eu_float(kd.iloc[r, c_i])
                krow[f"{km}_Post"] = parse_eu_float(kd.iloc[r, c_i + 1])
            k_rows.append(krow)
    df_kin = pd.DataFrame(k_rows)
    df_rooster = df_rooster.merge(df_kin, on=["RepNum", "Treatment"])
    df_rooster.to_csv(os.path.join(OUT_TABLES, "rooster_gaga_paired_replicates.csv"), index=False)

    # Compute Treatment comparisons (EG1% vs EG2% vs EG3%, n=10 paired)
    sum_rows = []
    endpoints = [
        ("Motility_Pre", "Pre-freeze motility (%)"),
        ("Motility_Post", "Post-thaw motility (%)"),
        ("Viability_Pre", "Pre-freeze viability (%)"),
        ("Viability_Post", "Post-thaw viability (%)"),
        ("Membrane_Integrity_Pre", "Pre-freeze plasma membrane integrity (%)"),
        ("Membrane_Integrity_Post", "Post-thaw plasma membrane integrity (%)"),
        ("Abnormality_Post", "Post-thaw morphological abnormality (%)"),
        ("DNA_Damage_Pre", "Pre-freeze DNA damage (%)"),
        ("DNA_Damage_Post", "Post-thaw DNA damage (%)"),
        ("MDA_Post", "Post-thaw lipid peroxidation MDA (nmol/mL)"),
        ("Recovery_Rate_Post", "Cryopreservation recovery rate (%)"),
        ("VCL_Pre", "Pre-freeze VCL (um/s)"),
        ("VCL_Post", "Post-thaw VCL (um/s)"),
        ("VAP_Post", "Post-thaw VAP (um/s)"),
        ("VSL_Post", "Post-thaw VSL (um/s)"),
        ("ALH_Post", "Post-thaw ALH (um)"),
        ("LIN_Post", "Post-thaw linearity LIN (%)"),
    ]
    g1 = df_rooster[df_rooster["Treatment"] == "EG1%"].sort_values("RepNum")
    g2 = df_rooster[df_rooster["Treatment"] == "EG2%"].sort_values("RepNum")
    g3 = df_rooster[df_rooster["Treatment"] == "EG3%"].sort_values("RepNum")
    for col, label in endpoints:
        v1, v2, v3 = g1[col].values, g2[col].values, g3[col].values
        _, p_fr = stats.friedmanchisquare(v1, v2, v3)
        p_13, dz_13 = paired_wilcoxon(v1, v3)
        sum_rows.append(
            {
                "Endpoint": label,
                "EG1_Mean_SD": mean_sd_str(v1),
                "EG2_Mean_SD": mean_sd_str(v2),
                "EG3_Mean_SD": mean_sd_str(v3),
                "EG1_Med_IQR": med_iqr_str(v1),
                "EG3_Med_IQR": med_iqr_str(v3),
                "Friedman_p": round(float(p_fr), 6),
                "Wilcoxon_EG1_vs_EG3_p": round(p_13, 5) if np.isfinite(p_13) else np.nan,
                "Paired_dz_EG1_to_EG3": round(dz_13, 3) if np.isfinite(dz_13) else np.nan,
            }
        )
    df_rsum = pd.DataFrame(sum_rows)
    df_rsum.to_csv(os.path.join(OUT_TABLES, "table_vet3c_rooster_cryo_mda_dna.csv"), index=False)

    print("\n=== GAGA ROOSTER CRYOPRESERVATION + MDA + KINEMATICS (n=10 reps x 3 EG = 30 vials) ===")
    print(f"Fresh semen baseline (n=10): Motility={mean_sd_str(df_fr['Motility'], '.1f')}%, Viability={mean_sd_str(df_fr['Viability'], '.1f')}%, Membrane={mean_sd_str(df_fr['Membrane'], '.1f')}%, DNA_damage={mean_sd_str(df_fr['DNA_damage'], '.2f')}%")
    print(df_rsum[["Endpoint", "EG1_Mean_SD", "EG2_Mean_SD", "EG3_Mean_SD", "Friedman_p", "Wilcoxon_EG1_vs_EG3_p"]].to_string(index=False))

    print("\nPost-thaw MDA Spearman correlations across n=30 rooster vials:")
    corr_rows = []
    for target in ["DNA_Damage_Post", "Membrane_Integrity_Post", "Viability_Post", "Motility_Post", "Recovery_Rate_Post", "VCL_Post", "VAP_Post", "VSL_Post", "ALH_Post", "Abnormality_Post"]:
        rho, p = stats.spearmanr(df_rooster["MDA_Post"], df_rooster[target])
        corr_rows.append({"Target": target, "Spearman_rho": round(float(rho), 4), "p_value": float(p)})
        print(f"  MDA_Post vs {target}: rho={rho:+.4f}, p={p:.3e}")
    pd.DataFrame(corr_rows).to_csv(os.path.join(OUT_TABLES, "rooster_mda_spearman_correlations.csv"), index=False)


# ---------------------------------------------------------------------------
# 4. COHORT D: STRICTLY DOMESTIC SPERMTREE + FARMED BROWN TROUT DRAG
# ---------------------------------------------------------------------------
def analyze_domestic_allometry_and_trout():
    st = pd.read_excel(os.path.join(BASE_VET, "spermtree_01_21_22.xlsx"))
    dom_list = [
        ("Bos", "taurus", "Domestic cattle"),
        ("Bos", "indicus", "Zebu cattle"),
        ("Bubalus", "bubalis", "Water buffalo"),
        ("Sus", "scrofa", "Domestic swine"),
        ("Ovis", "aries", "Domestic sheep"),
        ("Capra", "hircus", "Domestic goat"),
        ("Equus", "caballus", "Domestic horse"),
        ("Equus", "asinus", "Domestic donkey"),
        ("Canis", "familiaris", "Domestic dog"),
        ("Canis_sub_familiaris", "lupus", "Domestic dog"),
        ("Felis", "catus", "Domestic cat"),
        ("Oryctolagus", "cuniculus", "Domestic rabbit"),
        ("Camelus", "bactrianus", "Bactrian camel"),
        ("Camelus", "dromedarius", "Dromedary camel"),
        ("Lama", "glama", "Llama"),
        ("Vicugna", "pacos", "Alpaca"),
        ("Gallus", "gallus", "Domestic chicken"),
        ("Meleagris", "gallopavo", "Domestic turkey"),
        ("Anas", "platyrhynchos", "Domestic duck"),
        ("Salmo", "trutta", "Farmed brown trout"),
        ("Salmo", "salar", "Farmed Atlantic salmon"),
        ("Oncorhynchus", "mykiss", "Farmed rainbow trout"),
        ("Cyprinus", "carpio", "Common carp"),
        ("Oreochromis", "niloticus", "Nile tilapia"),
    ]
    dom_map = {(g, s): cname for g, s, cname in dom_list}
    st["Genus_clean"] = st["Genus"].astype(str).str.strip()
    st["Species_clean"] = st["Species"].astype(str).str.strip()
    st["Subsp_clean"] = st["Subspecies"].astype(str).str.strip()
    def _lookup_dom(r):
        g, s, sub = r["Genus_clean"], r["Species_clean"], r["Subsp_clean"]
        if g == "Canis":
            return "Domestic dog" if (s == "familiaris" or sub == "familiaris") else None
        return dom_map.get((g, s))
    st["Common_Domestic_Name"] = st.apply(_lookup_dom, axis=1)
    # Normalize Canis lupus familiaris -> Canis familiaris so both combine into 1 Domestic dog species row
    st.loc[st["Common_Domestic_Name"] == "Domestic dog", "Species_clean"] = "familiaris"
    dom_raw = st[st["Common_Domestic_Name"].notna()].copy()
    for c in ["Head_Length", "Midpiece_Length", "Flagellum_Length", "Total_Length"]:
        if c in dom_raw.columns:
            dom_raw[c] = pd.to_numeric(dom_raw[c], errors="coerce")

    sp_agg = (
        dom_raw.groupby(["Class", "Genus_clean", "Species_clean", "Common_Domestic_Name"], as_index=False)
        .agg(
            N_records=("Genus_clean", "count"),
            Head_length_um=("Head_Length", "median"),
            Midpiece_length_um=("Midpiece_Length", "median"),
            Flagellum_length_um=("Flagellum_Length", "median"),
            Total_sperm_length_um=("Total_Length", "median"),
        )
    )
    sp_agg["Flagellum_to_Head_Ratio"] = sp_agg["Flagellum_length_um"] / sp_agg["Head_length_um"]
    sp_agg["Record_Type"] = "SpermTree_Domestic_Species"
    sp_agg.to_csv(os.path.join(OUT_TABLES, "domestic_spermtree_species.csv"), index=False)

    # Farmed brown trout (Salmo trutta, n=640 cells, 32 paired Stokes drag)
    tm = pd.read_csv(os.path.join(BASE_VET, "trout_morphology.txt"), sep=None, engine="python")
    td = pd.read_csv(os.path.join(BASE_VET, "trout_head_drag.txt"), sep=None, engine="python")
    tm["TREAT"] = tm["TREAT"].astype(str).str.strip()
    td["TREAT"] = td["TREAT"].astype(str).str.strip()
    male_m = tm.groupby(["ID", "TREAT"], as_index=False)[["Lh_mcm", "Wh_mcm", "Lf_mcm", "Lt_mcm", "Ah_mcm2", "Lf_Lh", "Lf_Ah_mcm.1"]].mean()
    trout_merged = td.merge(male_m, on=["ID", "TREAT"])
    trout_merged["Head_AR"] = trout_merged["Lh_mcm"] / trout_merged["Wh_mcm"]

    c_drag = trout_merged[trout_merged["TEMP"] == 8].sort_values("ID")
    w_drag = trout_merged[trout_merged["TEMP"] > 8].sort_values("ID")
    c_m = trout_merged[trout_merged["TREAT"] == "C"].sort_values("ID")
    h_m = trout_merged[trout_merged["TREAT"] != "C"].sort_values("ID")

    p_drag, dz_drag = paired_wilcoxon(c_drag["HEADDRAG_N"].values, w_drag["HEADDRAG_N"].values)
    # Check unique temperatures and TREAT codes in trout_head_drag
    print("\n=== STRICTLY DOMESTIC SPERMTREE & FARMED BROWN TROUT DRAG ===")
    print(f"Domestic SpermTree records={len(dom_raw)} across unique taxa={len(sp_agg)}:")
    print(sp_agg[["Class", "Genus_clean", "Species_clean", "Common_Domestic_Name", "N_records", "Head_length_um", "Midpiece_length_um", "Flagellum_length_um", "Total_sperm_length_um", "Flagellum_to_Head_Ratio"]].to_string(index=False))

    print("\nTrout morphology treatments:", tm["TREAT"].value_counts().to_dict(), "Unique IDs:", tm["ID"].nunique())
    print("Trout drag treatments x TEMP:\n", td.groupby(["TREAT", "TEMP"])["HEADDRAG_N"].agg(["count", "median", "mean", "std"]))
    rho_drag_ah, p_drag_ah = stats.spearmanr(trout_merged["Ah_mcm2"], trout_merged["HEADDRAG_N"])
    rho_drag_ar, p_drag_ar = stats.spearmanr(trout_merged["Head_AR"], trout_merged["HEADDRAG_N"])
    print(f"Trout drag paired TEMP 8 vs {int(w_drag['TEMP'].iloc[0])} deg C (n={len(c_drag)}): p={p_drag:.5f}, dz={dz_drag:.3f}")
    print(f"Trout drag vs Head Area (n=32): rho={rho_drag_ah:+.3f}, p={p_drag_ah:.4f}; vs Head AR: rho={rho_drag_ar:+.3f}, p={p_drag_ar:.4f}")

    # Save unified table_vet1b_domestic_allometry_trout.csv
    t_summary = []
    for (trt, temp), sub in trout_merged.groupby(["TREAT", "TEMP"]):
        t_summary.append(
            {
                "Group": f"Salmo_trutta_{trt}_T{int(temp)}C",
                "N_observations": int(len(sub)),
                "Head_length_um": round(float(sub["Lh_mcm"].mean()), 3),
                "Head_width_um": round(float(sub["Wh_mcm"].mean()), 3),
                "Flagellum_length_um": round(float(sub["Lf_mcm"].mean()), 3),
                "Total_length_um": round(float(sub["Lt_mcm"].mean()), 3),
                "Head_Area_um2": round(float(sub["Ah_mcm2"].mean()), 3),
                "Lf_to_Lh_Ratio": round(float(sub["Lf_Lh"].mean()), 3),
                "Stokes_Head_Drag_pN": round(float(sub["HEADDRAG_N"].mean() * 1e12), 4),
            }
        )
    # Add SpermTree Class medians
    for cls_name, sub in sp_agg.groupby("Class"):
        t_summary.append(
            {
                "Group": f"Domestic_{cls_name}_SpermTree_Medians",
                "N_observations": int(len(sub)),
                "Head_length_um": round(float(sub["Head_length_um"].median()), 3),
                "Head_width_um": np.nan,
                "Flagellum_length_um": round(float(sub["Flagellum_length_um"].median()), 3),
                "Total_length_um": round(float(sub["Total_sperm_length_um"].median()), 3),
                "Head_Area_um2": np.nan,
                "Lf_to_Lh_Ratio": round(float(sub["Flagellum_to_Head_Ratio"].median()), 3),
                "Stokes_Head_Drag_pN": np.nan,
            }
        )
    pd.DataFrame(t_summary).to_csv(os.path.join(OUT_TABLES, "table_vet1b_domestic_allometry_trout.csv"), index=False)


if __name__ == "__main__":
    analyze_bovine_harvester()
    analyze_holstein_xy()
    analyze_rooster_gaga()
    analyze_domestic_allometry_and_trout()
