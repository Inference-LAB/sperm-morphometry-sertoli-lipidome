"""
Publication-Grade Multi-Panel Figures (300 DPI) for Annals of Anatomy Submission
Generates Figures 1-5 in results/figures/:
  - fig1_ap_morphometry_and_efa_reconstruction.png
  - fig2_morphospace_continuity_and_smids_replication.png
  - fig3_mhsma_compartment_decoupling.png
  - fig4_visem_lipid_biomagnification.png
  - fig5_visem_sertoli_lipid_anatomy_circuit.png
"""
import importlib.util
import os
import warnings
warnings.filterwarnings("ignore")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
import pyefd
import seaborn as sns
from skimage import measure

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE_H = {
    "01_Normal": "#0072B2",
    "02_Tapered": "#D55E00",
    "03_Pyriform": "#009E73",
    "04_Amorphous": "#CC79A7",
}
LABELS_H = {
    "01_Normal": "Normal",
    "02_Tapered": "Tapered",
    "03_Pyriform": "Pyriform",
    "04_Amorphous": "Amorphous",
}

_spec4 = importlib.util.spec_from_file_location("morph04", "src/04_extract_sperm_morphometry.py")
morph04 = importlib.util.module_from_spec(_spec4)
_spec4.loader.exec_module(morph04)


def draw_cov_ellipse(ax, x, y, color, n_std=1.5, lw=1.6):
    if len(x) < 5:
        return
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    w, h = 2 * n_std * np.sqrt(np.maximum(vals, 1e-8))
    ell = Ellipse(xy=(np.mean(x), np.mean(y)), width=w, height=h, angle=theta,
                  edgecolor=color, fc="none", lw=lw, ls="--")
    ax.add_patch(ell)


def make_fig1(df_h, df_m, df_s):
    fig = plt.figure(figsize=(15.8, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.78, 1.0], width_ratios=[1.3, 1.0, 1.05], hspace=0.36, wspace=0.30)

    # Panel A: Subgrid of 6 exemplary AP-aligned segmented contours (4 HuSHeM + 2 MHSMA)
    gs_a = gs[0, :].subgridspec(1, 6, wspace=0.08)
    m_dir = "data/raw/mhsma/extracted/mhsma-dataset/mhsma"
    X_m_tr = np.load(f"{m_dir}/x_128_train.npy")
    examples = [
        ("HuSHeM", "01_Normal", df_h[(df_h["qc_pass"] == 1) & (df_h["label_class"] == "01_Normal")].iloc[0], "HuSHeM: Normal"),
        ("HuSHeM", "02_Tapered", df_h[(df_h["qc_pass"] == 1) & (df_h["label_class"] == "02_Tapered")].iloc[2], "HuSHeM: Tapered"),
        ("HuSHeM", "03_Pyriform", df_h[(df_h["qc_pass"] == 1) & (df_h["label_class"] == "03_Pyriform")].iloc[1], "HuSHeM: Pyriform"),
        ("HuSHeM", "04_Amorphous", df_h[(df_h["qc_pass"] == 1) & (df_h["label_class"] == "04_Amorphous")].iloc[3], "HuSHeM: Amorphous"),
        ("SMIDS", "Abnormal_Sperm", df_s[(df_s["qc_pass"] == 1) & (df_s["label_class"] == "Abnormal_Sperm")].iloc[4], "SMIDS: Abnormal"),
        ("MHSMA", "Pure_Vac", df_m[(df_m["qc_pass"] == 1) & (df_m["y_acrosome"] == 0) & (df_m["y_head"] == 0) & (df_m["y_vacuole"] == 1)].iloc[0], "MHSMA: Pure Vacuole"),
    ]
    for k, (coh, _, row, title) in enumerate(examples):
        ax = fig.add_subplot(gs_a[0, k])
        if coh == "MHSMA":
            X_sp = np.load(f"{m_dir}/x_128_{row['split']}.npy")
            img = X_sp[int(row["split_idx"])]
            seg = morph04.segment_mhsma_v8(img)
            ax.imshow(img, cmap="gray")
        else:
            img = cv2.imread(row["file_path"])
            seg = morph04.segment_rgb_cohort(img)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if seg is not None:
            for c in measure.find_contours(seg["head_mask"].astype(float), 0.5):
                ax.plot(c[:, 1], c[:, 0], color="lime", lw=1.4)
            cy, cx = seg["hreg"].centroid
            ux, uy = seg["ap_vec"]
            ax.arrow(cx, cy, ux * 18, uy * 18, color="yellow", width=1.1, head_width=5)
        ax.set_title(f"{title}\nPTI={row['pyriform_tapering_idx']:+.2f}, BAI={row['bai_total']:.3f}", fontsize=8)
        ax.axis("off")
    fig.text(0.015, 0.96, "A", fontsize=13, fontweight="bold")

    # Panel B: Mean Reconstructed EFA Contours (AP-aligned: +u anterior apex on right, -u base on left)
    ax_b = fig.add_subplot(gs[1, 0])
    qh = df_h[df_h["qc_pass"] == 1]
    for cls in ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]:
        sub = qh[qh["label_class"] == cls]
        mean_c = np.zeros((10, 4))
        for k in range(10):
            n = k + 1
            mean_c[k, 0] = sub[f"efa_a{n}"].mean()
            mean_c[k, 1] = sub[f"efa_b{n}"].mean()
            mean_c[k, 2] = sub[f"efa_c{n}"].mean()
            mean_c[k, 3] = sub[f"efa_d{n}"].mean()
        rec = pyefd.reconstruct_contour(mean_c, locus=(0, 0), num_points=240)
        ax_b.plot(rec[:, 0], rec[:, 1], color=PALETTE_H[cls], lw=2.3, label=f"{LABELS_H[cls]} (n={len(sub)})")
    ax_b.axhline(0, color="gray", lw=0.7, ls=":")
    ax_b.axvline(0, color="gray", lw=0.7, ls=":")
    ax_b.text(-1.55, -0.84, "Posterior Base (s=-1)", fontsize=7.5, color="#444444")
    ax_b.text(0.58, -0.84, "Anterior Acrosome (s=+1)", fontsize=7.5, color="#444444")
    ax_b.set_aspect("equal")
    ax_b.set_ylim(-0.98, 1.18)
    ax_b.set_xlabel("AP Axis u (Normalized Scale)")
    ax_b.set_ylabel("Lateral Axis v")
    ax_b.set_title("B. Mean AP-Aligned EFA Head Reconstructions (HuSHeM)", loc="left")
    ax_b.legend(frameon=False, loc="upper center", ncol=2, fontsize=7.8)

    # Panel C: Symmetric EFA Harmonics (d2 Tapering vs a3 Equatorial Trefoil)
    ax_c = fig.add_subplot(gs[1, 1])
    x_pos = np.arange(4)
    med_d2 = [qh[qh["label_class"] == c]["efa_d2"].median() for c in ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]]
    med_a3 = [qh[qh["label_class"] == c]["efa_a3"].median() for c in ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]]
    iqr_d2_lo = [med_d2[i] - qh[qh["label_class"] == c]["efa_d2"].quantile(0.25) for i, c in enumerate(["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"])]
    iqr_d2_hi = [qh[qh["label_class"] == c]["efa_d2"].quantile(0.75) - med_d2[i] for i, c in enumerate(["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"])]
    iqr_a3_lo = [med_a3[i] - qh[qh["label_class"] == c]["efa_a3"].quantile(0.25) for i, c in enumerate(["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"])]
    iqr_a3_hi = [qh[qh["label_class"] == c]["efa_a3"].quantile(0.75) - med_a3[i] for i, c in enumerate(["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"])]
    w = 0.35
    ax_c.bar(x_pos - w/2, med_d2, width=w, yerr=[iqr_d2_lo, iqr_d2_hi], capsize=3, color="#009E73", alpha=0.85, label="EFA d2 (AP Tapering)")
    ax_c.bar(x_pos + w/2, med_a3, width=w, yerr=[iqr_a3_lo, iqr_a3_hi], capsize=3, color="#D55E00", alpha=0.85, label="EFA a3 (Equatorial Constriction)")
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(["Normal", "Tapered", "Pyriform", "Amorphous"], rotation=15)
    ax_c.set_ylabel("Harmonic Amplitude (Median & IQR)")
    ax_c.set_title("C. Harmonic Signature Separation", loc="left")
    ax_c.legend(frameon=False, loc="upper left")

    # Panel D: Sub-Compartmental Interior Polarity vs Fluctuating Bilateral Asymmetry
    ax_d = fig.add_subplot(gs[1, 2])
    for cls in ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]:
        sub = qh[qh["label_class"] == cls]
        ax_d.scatter(sub["bai_total"], sub["ant_post_z_diff"], s=26, alpha=0.72, color=PALETTE_H[cls], label=LABELS_H[cls])
    ax_d.axhline(0, color="gray", lw=0.8, ls="--")
    ax_d.set_xlabel("Bilateral Asymmetry Index (BAI Total)")
    ax_d.set_ylabel("Anterior - Posterior Luminance (Z)")
    ax_d.set_title("D. Chromatin Polarization Loss vs Asymmetry", loc="left")
    ax_d.text(0.97, 0.94, "Normal/Pyriform:\nIntact AP Polarity", transform=ax_d.transAxes, ha="right", va="top",
              fontsize=7.5, color="#333333", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd"))
    ax_d.text(0.97, 0.08, "Amorphous:\nCollapsed Polarity\n(q = 2.6e-11)", transform=ax_d.transAxes, ha="right", va="bottom",
              fontsize=7.5, color="#992266", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#dddddd"))

    fig.savefig("results/figures/fig1_ap_morphometry_and_efa_reconstruction.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2():
    qh_p = pd.read_csv("data/processed/hushem_morphospace_pca.csv")
    qs_p = pd.read_csv("data/processed/smids_projected_pca.csv")
    t4c = pd.read_csv("results/tables/table4c_smids_replication.csv")
    t4 = pd.read_csv("results/tables/table4_hushem_morphometry.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: HuSHeM Continuous Morphospace + 68% Ellipses
    ax = axes[0]
    for cls in ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]:
        sub = qh_p[qh_p["label_class"] == cls]
        ax.scatter(sub["PC1"], sub["PC2"], s=28, alpha=0.72, color=PALETTE_H[cls], label=LABELS_H[cls])
        draw_cov_ellipse(ax, sub["PC1"].values, sub["PC2"].values, PALETTE_H[cls], n_std=1.5)
    ax.set_xlabel("EFA PC1 (16.8% Var: Tapering / Elongation)")
    ax.set_ylabel("EFA PC2 (14.0% Var: Width / Curvature)")
    ax.set_title("A. HuSHeM Continuous Morphospace (n=181)", loc="left")
    ax.text(0.03, 0.03, "PERMANOVA: F=6.18, R²=9.5%, p=0.001\n4-Class Silhouette = 0.012\nGMM Optimal K = 2",
            transform=ax.transAxes, fontsize=7.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
    ax.legend(frameon=False, loc="upper right", ncol=2)

    # Panel B: SMIDS Out-of-Cohort Projection onto HuSHeM PCA
    ax = axes[1]
    sn = qs_p[qs_p["label_class"] == "Normal_Sperm"]
    sa = qs_p[qs_p["label_class"] == "Abnormal_Sperm"]
    ax.scatter(sa["PC1"], sa["PC2"], s=12, alpha=0.35, color="#D55E00", label=f"SMIDS Abnormal (n={len(sa)})")
    ax.scatter(sn["PC1"], sn["PC2"], s=12, alpha=0.35, color="#0072B2", label=f"SMIDS Normal (n={len(sn)})")
    draw_cov_ellipse(ax, sn["PC1"].values, sn["PC2"].values, "#004488", n_std=1.5, lw=2.0)
    draw_cov_ellipse(ax, sa["PC1"].values, sa["PC2"].values, "#993300", n_std=1.5, lw=2.0)
    ax.set_xlim(axes[0].get_xlim())
    ax.set_ylim(axes[0].get_ylim())
    ax.set_xlabel("Projected HuSHeM EFA PC1")
    ax.set_ylabel("Projected HuSHeM EFA PC2")
    ax.set_title("B. Cross-Cohort Projection (SMIDS, n=1,408)", loc="left")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Effect-Size Consistency (SMIDS Cliff's delta vs AUROC)
    ax = axes[2]
    show_cols = [
        "aspect_ratio", "efa_a3", "sym_shape_energy_n2_6", "circularity",
        "ant_post_z_diff", "midline_dev_rms", "s_at_max_width",
        "efa_d2", "pyriform_tapering_idx", "bai_low_n1_3",
    ]
    sub_t = t4c.set_index("Col").loc[show_cols].iloc[::-1]
    y_i = np.arange(len(sub_t))
    colors = ["#0072B2" if d > 0 else "#D55E00" for d in sub_t["Cliffs_Delta"]]
    ax.barh(y_i, sub_t["Cliffs_Delta"], color=colors, height=0.65, alpha=0.88)
    ax.axvline(0, color="black", lw=0.8)
    for idx_y, (_, r) in enumerate(sub_t.iterrows()):
        off = 0.03 if r["Cliffs_Delta"] >= 0 else -0.03
        ha = "left" if r["Cliffs_Delta"] >= 0 else "right"
        ax.text(r["Cliffs_Delta"] + off, idx_y, f"AUC={r['Univariate_AUROC']:.2f}", va="center", ha=ha, fontsize=7)
    ax.set_yticks(y_i)
    ax.set_yticklabels([f.split(" (")[0] for f in sub_t["Feature"]], fontsize=8)
    ax.set_xlim(-1.32, 1.30)
    ax.set_xlabel("Cliff's Delta (Abnormal vs Normal SMIDS)")
    ax.set_title("C. Out-of-Cohort Biomarker Replication", loc="left")

    plt.tight_layout()
    fig.savefig("results/figures/fig2_morphospace_continuity_and_smids_replication.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3(df_m):
    t5 = pd.read_csv("results/tables/table5_mhsma_compartment_decoupling.csv")
    t5b = pd.read_csv("results/tables/table5b_mhsma_block_dissociation_auroc.csv")

    fig = plt.figure(figsize=(17.6, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.10, 1.0], wspace=0.58)

    # Panel A: Cliff's Delta Heatmap across Pure & Tail Subgroups
    ax = fig.add_subplot(gs[0, 0])
    feats_pick = [
        ("aspect_ratio", "Aspect Ratio (L/W)"),
        ("circularity", "Circularity"),
        ("area_px", "Head Area"),
        ("sym_shape_energy_n2_6", "Symmetric EFA Energy"),
        ("bai_total", "Bilateral Asymmetry (BAI)"),
        ("ant_mean_z", "Anterior Zone Intensity (Z)"),
        ("ant_p90_z", "Anterior P90 Brightness"),
        ("post_p10_z", "Posterior P10 Darkness"),
        ("vac_tophat_p95_z", "Top-Hat Crater P95 (Z)"),
        ("vac_tophat_frac", "Top-Hat Crater Frac"),
        ("int_lap_rms", "Interior Sharpness (Laplacian)"),
    ]
    sub_order = [
        "Pure_Acrosome (A1H0V0T0)",
        "Pure_Head (A0H1V0T0)",
        "Pure_Vacuole (A0H0V1T0)",
        "Acrosome+Head (A1H1V0T0)",
        "Tail_Defect (T1_Any)",
    ]
    sub_short = ["Pure\nAcrosome", "Pure\nHead", "Pure\nVacuole", "Acrosome\n+ Head", "Tail\nDefect"]
    mat = np.zeros((len(feats_pick), len(sub_order)))
    annot = np.empty((len(feats_pick), len(sub_order)), dtype=object)
    for i, (fc, _) in enumerate(feats_pick):
        for j, sg in enumerate(sub_order):
            row = t5[(t5["Col"] == fc) & (t5["Subgroup"] == sg)].iloc[0]
            d = row["Cliffs_Delta"]
            q = row["FDR_q"]
            stars = "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else ""))
            mat[i, j] = d
            annot[i, j] = f"{d:+.2f}{stars}"
    sns.heatmap(mat, ax=ax, cmap="RdBu_r", center=0, vmin=-0.45, vmax=0.45,
                annot=annot, fmt="", annot_kws={"fontsize": 7.2}, cbar_kws={"label": "Cliff's Delta vs A0H0V0T0"})
    ax.set_xticklabels(sub_short, fontsize=8)
    ax.set_yticklabels([fl for _, fl in feats_pick], rotation=0, fontsize=8)
    ax.set_title("A. Isolated Compartment Effect Sizes (MHSMA, n=1,215)", loc="left")

    # Panel B: 4-Block Double Dissociation AUROC Heatmap
    ax = fig.add_subplot(gs[0, 1])
    piv = t5b.pivot(index="Anatomical_Block", columns="Target_Compartment", values="OOF_AUROC")
    b_ord = ["Contour_Symmetric_EFA", "Asymmetry_Neck_Basal", "Acrosome_Nucleus_Polarity", "Interior_Vacuole_Texture", "All_Blocks_Combined"]
    b_labs = ["Contour & Sym EFA", "Bilateral Asymmetry", "AP Polarity Contrast", "Top-Hat Vacuole Texture", "All Blocks Combined"]
    t_ord = ["y_acrosome", "y_head", "y_vacuole", "y_tail"]
    t_labs = ["Acrosome", "Head", "Vacuole", "Tail"]
    mat_auc = piv.loc[b_ord, t_ord].values
    sns.heatmap(mat_auc, ax=ax, cmap="YlGnBu", vmin=0.50, vmax=0.83, annot=True, fmt=".3f",
                annot_kws={"fontsize": 8.5, "fontweight": "bold"}, cbar_kws={"label": "5-Fold OOF AUROC"})
    ax.set_xticklabels(t_labs, fontsize=8.5)
    ax.set_yticklabels(b_labs, rotation=0, fontsize=8)
    ax.set_title("B. 4-Block Anatomical Dissociation", loc="left")

    # Panel C: Pure Vacuole (A0H0V1T0) vs Controls — Top-Hat Crater vs Aspect Ratio
    ax = fig.add_subplot(gs[0, 2])
    qm = df_m[df_m["qc_pass"] == 1]
    ctrl = qm[(qm["y_acrosome"] == 0) & (qm["y_head"] == 0) & (qm["y_vacuole"] == 0) & (qm["y_tail"] == 0)]
    pvac = qm[(qm["y_acrosome"] == 0) & (qm["y_head"] == 0) & (qm["y_vacuole"] == 1) & (qm["y_tail"] == 0)]
    pacr = qm[(qm["y_acrosome"] == 1) & (qm["y_head"] == 0) & (qm["y_vacuole"] == 0) & (qm["y_tail"] == 0)]

    plot_df = pd.concat([
        ctrl[["aspect_ratio", "vac_tophat_p95_z"]].assign(Group="Normal\n(n=649)"),
        pacr[["aspect_ratio", "vac_tophat_p95_z"]].assign(Group="Pure Acrosome\n(n=149)"),
        pvac[["aspect_ratio", "vac_tophat_p95_z"]].assign(Group="Pure Vacuole\n(n=44)"),
    ])
    sns.boxplot(data=plot_df, x="Group", y="vac_tophat_p95_z", ax=ax, width=0.5,
                palette=["#0072B2", "#E69F00", "#009E73"], showfliers=False)
    sns.stripplot(data=plot_df, x="Group", y="vac_tophat_p95_z", ax=ax, size=2.2, alpha=0.32, color="black")
    ax.set_ylim(0.5, 4.75)
    ax.set_xlabel("")
    ax.set_ylabel("Interior White Top-Hat Crater P95 (Z)")
    ax.set_title("C. Interior Craters Detect Pure Vacuoles", loc="left")
    ax.text(0.04, 0.96, "Pure Vacuole vs Normal:\nDelta = +0.416, q = 8.6e-5\n(Outer Aspect Ratio NS)",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc"))

    fig.subplots_adjust(left=0.14, right=0.98, top=0.90, bottom=0.12)
    fig.savefig("results/figures/fig3_mhsma_compartment_decoupling.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4():
    t6 = pd.read_csv("results/tables/table6_visem_lipid_enrichment.csv")
    df_v = pd.read_csv("data/processed/visem_integrated_85.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Log2 Sperm/Serum Fold Enrichment Lollipop
    ax = axes[0]
    t6["Log2_Fold"] = np.log2(t6["Fold_Ratio_Median"])
    t6s = t6.sort_values("Log2_Fold")
    y_i = np.arange(len(t6s))
    cols = ["#009E73" if v > 0 else "#D55E00" for v in t6s["Log2_Fold"]]
    ax.hlines(y_i, 0, t6s["Log2_Fold"], color=cols, lw=2.3, alpha=0.85)
    ax.scatter(t6s["Log2_Fold"], y_i, color=cols, s=55, zorder=3)
    ax.axvline(0, color="black", lw=0.9, ls="--")
    for idx_y, (_, r) in enumerate(t6s.iterrows()):
        sig_mark = "***" if r["Wilcoxon_FDR_q"] < 1e-4 else "NS"
        off = 0.14 if r["Log2_Fold"] >= 0 else -0.14
        ha = "left" if r["Log2_Fold"] >= 0 else "right"
        ax.text(r["Log2_Fold"] + off, idx_y, f"{r['Fold_Ratio_Median']:.2f}x ({sig_mark})", va="center", ha=ha, fontsize=7.5)
    ax.set_yticks(y_i)
    ax.set_yticklabels(t6s["Fatty_Acid"], fontsize=8)
    ax.set_xlim(-5.8, 3.3)
    ax.set_xlabel("Log2 (Sperm Membrane % / Serum Phospholipid %)")
    ax.set_title("A. Selective Blood-Testis Lipid Biomagnification (n=85)", loc="left")

    # Panel B: Sperm DHA vs Serum DHA colored by DFI tertile + regression line
    ax = axes[1]
    sc = ax.scatter(df_v["Serum_DHA"], df_v["Sperm_DHA"], c=df_v["DFI_Pct"], cmap="viridis_r",
                    s=45, alpha=0.85, edgecolors="k", linewidths=0.4)
    z = np.polyfit(df_v["Serum_DHA"], df_v["Sperm_DHA"], 1)
    xs = np.linspace(df_v["Serum_DHA"].min(), df_v["Serum_DHA"].max(), 50)
    ax.plot(xs, np.polyval(z, xs), color="#D55E00", lw=1.8, ls="--", label="OLS Baseline (rho=0.236)")
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label("DNA Fragmentation Index, DFI (%)")
    ax.set_xlabel("Serum Phospholipid DHA (%)")
    ax.set_ylabel("Spermatozoa Membrane DHA (%)")
    ax.set_ylim(1.5, 33.5)
    ax.set_title("B. Intrinsic Sperm DHA vs Systemic Supply", loc="left")
    ax.text(0.96, 0.05, "Resid Sperm DHA vs DFI:\nPartial rho = -0.416 (q = 0.0012)\nDHA/(C16+C18) vs DFI:\nPartial rho = -0.499 (q = 0.0001)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
    ax.legend(frameon=False, loc="upper left")

    plt.tight_layout()
    fig.savefig("results/figures/fig4_visem_lipid_biomagnification.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5():
    t7 = pd.read_csv("results/tables/table7_visem_compartment_correlations.csv")
    t8 = pd.read_csv("results/tables/table8_visem_multivariable_models.csv")
    t9 = pd.read_csv("results/tables/table9_visem_sertoli_lipid_bridge.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Age/BMI/Abstinence-Adjusted Partial Spearman Matrix (Lipids & Sertoli/Leydig vs Structural Defects)
    ax = axes[0]
    preds_pick = [
        ("Sperm DHA (%)", "Sperm DHA"),
        ("Sperm n-3 / n-6 PUFA", "Sperm n-3 / n-6 PUFA"),
        ("Sperm DHA / (C16:0+C18:0)", "Sperm DHA / (C16+C18)"),
        ("Sperm Linoleic LA (%)", "Sperm Linoleic LA"),
        ("Sperm/Serum DHA Ratio", "Sperm/Serum DHA Ratio"),
        ("Serum-Adjusted Sperm DHA Resid", "Intrinsic Sperm DHA Resid"),
        ("Inhibin B / FSH Ratio", "Sertoli: Inhibin B / FSH"),
        ("Log10 Seminal AMH", "Sertoli: Log10 Seminal AMH"),
        ("Testosterone / LH Ratio", "Leydig: T / LH Ratio"),
        ("Free Androgen Index (T/SHBG)", "Leydig: FAI (T/SHBG)"),
    ]
    outs_pick = [
        ("Cytoplasmic_Droplet_Pct", "Cytopl.\nDroplet"),
        ("Midpiece_Neck_Defects_Pct", "Midpiece/\nNeck"),
        ("Head_Defects_Pct", "Head\nDefects"),
        ("Tail_Defects_Pct", "Tail\nDefects"),
        ("TZI", "TZI"),
        ("HDS_Pct", "HDS\n(Immature)"),
        ("DFI_Pct", "DFI\n(Breaks)"),
        ("Normal_Pct", "Normal\nMorph"),
        ("Prog_Motility_Pct", "Prog.\nMotility"),
    ]
    mat = np.zeros((len(preds_pick), len(outs_pick)))
    annot = np.empty((len(preds_pick), len(outs_pick)), dtype=object)
    for i, (pn, _) in enumerate(preds_pick):
        for j, (on, _) in enumerate(outs_pick):
            r = t7[(t7["Predictor"] == pn) & (t7["Outcome"] == on)].iloc[0]
            rv = r["Partial_rho_Adj"]
            q = r["Partial_FDR_q"]
            stars = "***" if q < 0.001 else ("**" if q < 0.01 else ("*" if q < 0.05 else ""))
            mat[i, j] = rv
            annot[i, j] = f"{rv:+.2f}{stars}"
    sns.heatmap(mat, ax=ax, cmap="RdBu_r", center=0, vmin=-0.55, vmax=0.55,
                annot=annot, fmt="", annot_kws={"fontsize": 7.0}, cbar_kws={"label": "Adjusted Partial Spearman rho"})
    ax.set_xticklabels([ol for _, ol in outs_pick], fontsize=8)
    ax.set_yticklabels([pl for _, pl in preds_pick], rotation=0, fontsize=8)
    ax.set_title("A. Confounder-Adjusted Lipid-Endocrine-Compartment Map (n=84)", loc="left")

    # Panel B: Sertoli vs Leydig Bridge to Testicular DHA + Multivariable Betas
    ax = axes[1]
    h_pick = [
        ("Serum FSH (IU/L)", "Sertoli: FSH"),
        ("Serum Inhibin B (ng/L)", "Sertoli: Inhibin B"),
        ("Inhibin B / FSH Ratio", "Sertoli: InhibinB/FSH"),
        ("Log10 Seminal AMH", "Sertoli: Log10 Sem. AMH"),
        ("Log10(Seminal/Serum AMH)", "Sertoli: Sem/Ser AMH"),
        ("Free Androgen Index (T/SHBG)", "Leydig: FAI (T/SHBG)"),
        ("Testosterone / LH Ratio", "Leydig: T/LH Ratio"),
    ]
    sub_b = t9[(t9["Lipid_Marker"] == "Serum-Adjusted Sperm DHA Resid")].set_index("Hormone").loc[[h for h, _ in h_pick]].iloc[::-1]
    y_b = np.arange(len(sub_b))
    c_b = ["#0072B2" if axis == "Sertoli" else "#999999" for axis in sub_b["Endocrine_Axis"]]
    ax.barh(y_b, sub_b["Partial_rho_Adj"], color=c_b, height=0.6, alpha=0.88)
    ax.axvline(0, color="black", lw=0.8)
    for k, (idx_h, row) in enumerate(sub_b.iterrows()):
        sig = f"q={row['Partial_FDR_q']:.4f}" if row["Partial_FDR_q"] < 0.05 else f"q={row['Partial_FDR_q']:.2f} NS"
        off = 0.02 if row["Partial_rho_Adj"] >= 0 else -0.02
        ha = "left" if row["Partial_rho_Adj"] >= 0 else "right"
        ax.text(row["Partial_rho_Adj"] + off, k, sig, va="center", ha=ha, fontsize=7.5)
    ax.set_yticks(y_b)
    ax.set_yticklabels([lab for _, lab in h_pick[::-1]], fontsize=8.5)
    ax.set_xlim(-0.68, 0.65)
    ax.set_xlabel("Partial Spearman rho with Intrinsic Sperm DHA Residual")
    ax.set_title("B. Sertoli vs Leydig Coupling to Testicular DHA", loc="left")

    plt.tight_layout()
    fig.savefig("results/figures/fig5_visem_sertoli_lipid_anatomy_circuit.png", bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs("results/figures", exist_ok=True)
    df_h = pd.read_csv("data/processed/hushem_morphometry.csv")
    df_m = pd.read_csv("data/processed/mhsma_morphometry.csv")
    df_s = pd.read_csv("data/processed/smids_morphometry.csv")

    print("Generating Fig 1...", flush=True); make_fig1(df_h, df_m, df_s)
    print("Generating Fig 2...", flush=True); make_fig2()
    print("Generating Fig 3...", flush=True); make_fig3(df_m)
    print("Generating Fig 4...", flush=True); make_fig4()
    print("Generating Fig 5...", flush=True); make_fig5()
    print("All 5 figures generated cleanly at 300 DPI in results/figures/!", flush=True)


if __name__ == "__main__":
    main()
