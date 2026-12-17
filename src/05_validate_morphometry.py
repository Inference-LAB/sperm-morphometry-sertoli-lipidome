"""
Morphometric Pipeline Validation, Sensitivity & Selection-Bias Audit
1. Stratified Visual Audit Panels (QC-pass w/ EFA reconstruction overlay + QC-fail exclusion examples)
2. Independent Reference Segmentation Benchmark (n=60 stratified: 20 HuSHeM, 20 MHSMA, 20 SMIDS)
   - Uses independent RGB/Feature-Space GMM GrabCut + geodesic neck trim (no shared thresholds with Step 04)
   - Computes Dice (DSC), IoU, 95th-percentile Hausdorff Distance (HD95), Avg Symmetric Surface Distance (ASSD)
3. Geometric & Photometric Repeatability Test-Retest Reliability (n=120: 40 per cohort)
   - Rotates (+15 deg) and jitters illumination/noise (-10% contrast, +8 gray shift, sigma=2 Gaussian noise)
   - Computes two-way random single-measure ICC(2,1), within-cell CV%, and AP Polarity Flip Rate (%)
4. QC Selection-Bias Audit across HuSHeM, MHSMA (A/H/V/T labels), and SMIDS classes
"""
import importlib.util
import os
import time
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage, stats
from skimage import measure, morphology

# Load Step 04 module safely without re-running main()
_spec = importlib.util.spec_from_file_location("morph04", "src/04_extract_sperm_morphometry.py")
morph04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(morph04)


def grabcut_independent_reference_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """
    Independent reference mask for stained RGB images using LAB color-space GMM GrabCut
    initialized from border background + central stained chromatin seed, followed by thin-tail prune.
    """
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0].astype(np.float32)
    b_ch = lab[:, :, 2].astype(np.float32)
    # Chromatic absorption in LAB (low L*, shifted a*/b* vs white background)
    l_bg = float(np.median(np.concatenate([l_ch[:8, :].ravel(), l_ch[-8:, :].ravel()])))
    chroma = (l_bg - l_ch) + 0.5 * np.abs(b_ch - float(np.median(b_ch[:8, :])))

    mask_gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    mask_gc[:8, :] = cv2.GC_BGD
    mask_gc[-8:, :] = cv2.GC_BGD
    mask_gc[:, :8] = cv2.GC_BGD
    mask_gc[:, -8:] = cv2.GC_BGD

    yy, xx = np.ogrid[:h, :w]
    cy0, cx0 = h / 2.0, w / 2.0
    r_c = np.hypot(xx - cx0, yy - cy0)
    # Probable foreground inside central region where stained score exceeds background + 12
    mask_gc[(r_c <= min(h, w) * 0.25) & (chroma > 12.0)] = cv2.GC_PR_FGD
    # Sure foreground strictly near peak stained core
    core_thr = max(25.0, float(np.percentile(chroma[r_c <= min(h, w) * 0.22], 85)))
    sure_fg = (r_c <= min(h, w) * 0.16) & (chroma >= core_thr)
    if sure_fg.sum() < 15:
        sure_fg = r_c <= 6.0
    mask_gc[sure_fg] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(lab, mask_gc, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg = ndimage.binary_fill_holes(fg > 0)

    # Pick central main head and prune thin tail (< 7 px diameter) via radius opening
    lbl = measure.label(fg)
    if lbl.max() == 0:
        return fg
    props = measure.regionprops(lbl)
    main = max(props, key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - cx0, p.centroid[0] - cy0) / 20.0))
    cm = lbl == main.label
    dist = ndimage.distance_transform_edt(cm)
    r_open = max(3, min(8, int(round(0.36 * float(dist.max())))))
    op = cv2.morphologyEx(cm.astype(np.uint8), cv2.MORPH_OPEN, morphology.disk(r_open).astype(np.uint8)) > 0
    ol = measure.label(op)
    if ol.max() == 0:
        return cm
    hreg = max(measure.regionprops(ol), key=lambda p: p.area)
    hm = (cv2.dilate((ol == hreg.label).astype(np.uint8), morphology.disk(1).astype(np.uint8)) > 0) & cm
    hm = ndimage.binary_fill_holes(hm)
    return hm


def grabcut_independent_reference_mhsma(gray: np.ndarray) -> np.ndarray:
    """
    Independent reference mask for MHSMA grayscale images using 3-channel synthetic phase features
    [normalized gray, absolute deviation from border bg, multi-scale Sobel magnitude] + GMM GrabCut.
    """
    h, w = gray.shape[:2]
    gf = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.0)
    border = np.concatenate([gf[:10, :].ravel(), gf[-10:, :].ravel(), gf[:, :10].ravel(), gf[:, -10:].ravel()])
    bg = float(np.median(border))
    dev = np.abs(gf - bg)
    sob = np.hypot(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))

    feat3 = np.stack([
        np.clip(gf, 0, 255).astype(np.uint8),
        np.clip(dev * 3.0, 0, 255).astype(np.uint8),
        np.clip(sob * 1.5, 0, 255).astype(np.uint8),
    ], axis=-1)

    mask_gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    mask_gc[:10, :] = cv2.GC_BGD
    mask_gc[-10:, :] = cv2.GC_BGD
    mask_gc[:, :10] = cv2.GC_BGD
    mask_gc[:, -10:] = cv2.GC_BGD

    yy, xx = np.ogrid[:h, :w]
    cy0, cx0 = h / 2.0, w / 2.0
    r_c = np.hypot(xx - cx0, yy - cy0)
    mad = max(float(np.median(dev[:10, :]) * 1.4826), 2.5)
    mask_gc[(r_c <= 30.0) & ((dev > 2.2 * mad) | (sob > np.percentile(sob, 85)))] = cv2.GC_PR_FGD
    sure_fg = (r_c <= 14.0) & (dev > 3.2 * mad)
    if sure_fg.sum() < 15:
        sure_fg = r_c <= 5.0
    mask_gc[sure_fg] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(feat3, mask_gc, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, morphology.disk(2).astype(np.uint8))
    fg = ndimage.binary_fill_holes(fg > 0)

    lbl = measure.label(fg)
    if lbl.max() == 0:
        return fg
    props = measure.regionprops(lbl)
    main = max(props, key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - cx0, p.centroid[0] - cy0) / 14.0))
    cm = lbl == main.label
    dist = ndimage.distance_transform_edt(cm)
    r_open = max(4, min(7, int(round(0.45 * float(dist.max())))))
    op = cv2.morphologyEx(cm.astype(np.uint8), cv2.MORPH_OPEN, morphology.disk(r_open).astype(np.uint8)) > 0
    ol = measure.label(op)
    if ol.max() == 0:
        return cm
    hreg = max(measure.regionprops(ol), key=lambda p: p.area)
    hm = (cv2.dilate((ol == hreg.label).astype(np.uint8), morphology.disk(1).astype(np.uint8)) > 0) & cm
    hm = ndimage.binary_fill_holes(hm)
    return hm


def mask_agreement_metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    p = pred.astype(bool)
    r = ref.astype(bool)
    inter = float(np.sum(p & r))
    ps = float(np.sum(p))
    rs = float(np.sum(r))
    union = float(np.sum(p | r))
    dice = (2.0 * inter / (ps + rs)) if (ps + rs) > 0 else 0.0
    iou = (inter / union) if union > 0 else 0.0
    area_rel_diff = (ps - rs) / max(rs, 1.0)

    # Boundary surface distances (1-px perimeter band)
    p_er = cv2.erode(p.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    r_er = cv2.erode(r.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    p_bnd = p & (~p_er)
    r_bnd = r & (~r_er)
    if np.any(p_bnd) and np.any(r_bnd):
        dt_r = ndimage.distance_transform_edt(~r_bnd)
        dt_p = ndimage.distance_transform_edt(~p_bnd)
        d_pr = dt_r[p_bnd]
        d_rp = dt_p[r_bnd]
        all_d = np.concatenate([d_pr, d_rp])
        hd95 = float(np.percentile(all_d, 95))
        assd = float(np.mean(all_d))
    else:
        hd95 = np.nan
        assd = np.nan
    return {"dice": dice, "iou": iou, "hd95_px": hd95, "assd_px": assd, "area_rel_diff": area_rel_diff}


def icc_2_1(x: np.ndarray, y: np.ndarray) -> float:
    """Two-way random, single-measure absolute agreement ICC(2,1) between repeated paired arrays (n, 2)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return np.nan
    Y = np.column_stack([x[ok], y[ok]])
    n, k = Y.shape  # k = 2
    grand = np.mean(Y)
    row_means = np.mean(Y, axis=1)
    col_means = np.mean(Y, axis=0)
    ss_total = np.sum((Y - grand) ** 2)
    ss_rows = k * np.sum((row_means - grand) ** 2)
    ss_cols = n * np.sum((col_means - grand) ** 2)
    ss_err = ss_total - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / n)
    return float((ms_rows - ms_err) / denom) if abs(denom) > 1e-12 else np.nan


def rotate_image_preserve(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    os.makedirs("results/qc", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    rng = np.random.default_rng(42)

    df_h = pd.read_csv("data/processed/hushem_morphometry.csv")
    df_m = pd.read_csv("data/processed/mhsma_morphometry.csv")
    df_s = pd.read_csv("data/processed/smids_morphometry.csv")
    m_dir = "data/raw/mhsma/extracted/mhsma-dataset/mhsma"
    X_m_splits = {
        sp: np.load(f"{m_dir}/x_128_{sp}.npy") for sp in ["train", "valid", "test"]
    }

    # --- 1. STRATIFIED VISUAL AUDIT MONTAGES (QC-PASS + EFA OVERLAY & QC-FAIL) ---
    pass_samples = []
    for cls in ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]:
        sub = df_h[(df_h["qc_pass"] == 1) & (df_h["label_class"] == cls)]
        picks = sub.sample(n=min(2, len(sub)), random_state=42)
        for _, r in picks.iterrows():
            pass_samples.append(("HuSHeM", r))
    # 2 more HuSHeM for 10 total
    for cls in ["01_Normal", "03_Pyriform"]:
        sub = df_h[(df_h["qc_pass"] == 1) & (df_h["label_class"] == cls)]
        pass_samples.append(("HuSHeM", sub.iloc[min(5, len(sub) - 1)]))

    for prof_filter, tag in [
        ((df_m["y_acrosome"] == 0) & (df_m["y_head"] == 0) & (df_m["y_vacuole"] == 0) & (df_m["y_tail"] == 0), "A0H0V0T0"),
        ((df_m["y_acrosome"] == 1) & (df_m["y_head"] == 0) & (df_m["y_vacuole"] == 0), "A1H0V0"),
        ((df_m["y_acrosome"] == 0) & (df_m["y_head"] == 1) & (df_m["y_vacuole"] == 0), "A0H1V0"),
        ((df_m["y_acrosome"] == 0) & (df_m["y_head"] == 0) & (df_m["y_vacuole"] == 1), "A0H0V1"),
        (df_m["y_tail"] == 1, "T1"),
    ]:
        sub = df_m[(df_m["qc_pass"] == 1) & prof_filter]
        picks = sub.sample(n=min(2, len(sub)), random_state=42)
        for _, r in picks.iterrows():
            pass_samples.append(("MHSMA", r))

    for cls in ["Normal_Sperm", "Abnormal_Sperm"]:
        sub = df_s[(df_s["qc_pass"] == 1) & (df_s["label_class"] == cls)]
        picks = sub.sample(n=min(5, len(sub)), random_state=42)
        for _, r in picks.iterrows():
            pass_samples.append(("SMIDS", r))

    fig, axes = plt.subplots(5, 6, figsize=(17, 14.5))
    for k, (coh, row) in enumerate(pass_samples[:30]):
        ax = axes[k // 6, k % 6]
        if coh == "MHSMA":
            img = X_m_splits[row["split"]][int(row["split_idx"])]
            seg = morph04.segment_mhsma_v8(img)
            ax.imshow(img, cmap="gray")
            lbl_str = row["profile_code"]
        else:
            img = cv2.imread(row["file_path"])
            seg = morph04.segment_rgb_cohort(img)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            lbl_str = str(row["label_class"]).replace("_Sperm", "")
        if seg is not None:
            hm = seg["head_mask"]
            for c in measure.find_contours(hm.astype(float), 0.5):
                ax.plot(c[:, 1], c[:, 0], color="lime", lw=1.3)
            cy, cx = seg["hreg"].centroid
            ux, uy = seg["ap_vec"]
            ax.arrow(cx, cy, ux * 18, uy * 18, color="yellow", width=1.0, head_width=4.5)
        ax.set_title(
            f"{coh}: {lbl_str}\nAR={row['aspect_ratio']:.2f} PTI={row['pyriform_tapering_idx']:+.2f} BAI={row['bai_total']:.3f}",
            fontsize=7.5,
        )
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/qc/validation_panel_qc_pass.png", dpi=150)
    plt.close()

    # QC-Fail Audit Montage (6 per cohort)
    fail_samples = []
    for coh, df_cur in [("HuSHeM", df_h), ("MHSMA", df_m), ("SMIDS", df_s)]:
        sub_f = df_cur[df_cur["qc_pass"] == 0]
        picks = sub_f.sample(n=min(6, len(sub_f)), random_state=42)
        for _, r in picks.iterrows():
            fail_samples.append((coh, r))
    fig, axes = plt.subplots(3, 6, figsize=(16, 8.5))
    for k, (coh, row) in enumerate(fail_samples[:18]):
        ax = axes[k // 6, k % 6]
        if coh == "MHSMA":
            img = X_m_splits[row["split"]][int(row["split_idx"])]
            seg = morph04.segment_mhsma_v8(img)
            ax.imshow(img, cmap="gray")
        else:
            img = cv2.imread(row["file_path"])
            seg = morph04.segment_rgb_cohort(img)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if seg is not None:
            for c in measure.find_contours(seg["head_mask"].astype(float), 0.5):
                ax.plot(c[:, 1], c[:, 0], color="red", lw=1.3)
        ax.set_title(f"{coh} FAIL:\n{row['qc_fail_reason']} (S={row.get('solidity', 0):.2f})", fontsize=7.5)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/qc/validation_panel_qc_fail.png", dpi=150)
    plt.close()
    print("[Validation] Saved QC-pass and QC-fail stratified panels.", flush=True)

    # --- 2. INDEPENDENT REFERENCE SEGMENTATION BENCHMARK (n=60: 20 per cohort) ---
    seg_rows = []
    for coh, df_cur in [("HuSHeM", df_h), ("MHSMA", df_m), ("SMIDS", df_s)]:
        sub_ok = df_cur[df_cur["qc_pass"] == 1].sample(n=20, random_state=101)
        for _, row in sub_ok.iterrows():
            if coh == "MHSMA":
                img = X_m_splits[row["split"]][int(row["split_idx"])]
                seg = morph04.segment_mhsma_v8(img)
                ref = grabcut_independent_reference_mhsma(img)
            else:
                img = cv2.imread(row["file_path"])
                seg = morph04.segment_rgb_cohort(img)
                ref = grabcut_independent_reference_rgb(img)
            if seg is not None and ref.sum() >= 100:
                m = mask_agreement_metrics(seg["head_mask"], ref)
                m["Cohort"] = coh
                m["sample_id"] = row["sample_id"]
                seg_rows.append(m)
    df_seg = pd.DataFrame(seg_rows)
    seg_tab = []
    for coh in ["HuSHeM", "MHSMA", "SMIDS"]:
        sub = df_seg[df_seg["Cohort"] == coh]
        seg_tab.append({
            "Cohort": coh,
            "Ref_Method": "LAB GrabCut" if coh != "MHSMA" else "Multi-Feature Phase GrabCut",
            "N_Eval": len(sub),
            "Dice_Median_IQR": f"{sub['dice'].median():.3f} ({sub['dice'].quantile(0.25):.3f}-{sub['dice'].quantile(0.75):.3f})",
            "IoU_Median_IQR": f"{sub['iou'].median():.3f} ({sub['iou'].quantile(0.25):.3f}-{sub['iou'].quantile(0.75):.3f})",
            "HD95_Median_px": f"{sub['hd95_px'].median():.2f} ({sub['hd95_px'].quantile(0.25):.2f}-{sub['hd95_px'].quantile(0.75):.2f})",
            "ASSD_Median_px": f"{sub['assd_px'].median():.2f}",
            "Area_Bias_Median_Pct": f"{100.0 * sub['area_rel_diff'].median():+.1f}%",
        })
    df_seg_tab = pd.DataFrame(seg_tab)
    df_seg_tab.to_csv("results/tables/table2_segmentation_validation.csv", index=False)
    print("\n=== TABLE 2: INDEPENDENT SEGMENTATION BENCHMARK (n=60) ===")
    print(df_seg_tab.to_string(index=False), flush=True)

    # --- 3. ROTATION (+15 deg) & PHOTOMETRIC JITTER REPEATABILITY (ICC 2,1, n=120) ---
    rep_feats = [
        "area_px", "aspect_ratio", "pyriform_tapering_idx",
        "sym_shape_energy_n2_6", "bai_total", "ant_post_z_diff", "vac_tophat_p95_z",
    ]
    icc_rows = []
    for coh, df_cur in [("HuSHeM", df_h), ("MHSMA", df_m), ("SMIDS", df_s)]:
        sub_rep = df_cur[df_cur["qc_pass"] == 1].sample(n=40, random_state=77)
        base_vals, rot_vals, phot_vals = [], [], []
        pol_flip_rot, pol_flip_phot = 0, 0
        n_ok_rot, n_ok_phot = 0, 0
        for _, row in sub_rep.iterrows():
            base_vals.append(row[rep_feats].to_dict())
            if coh == "MHSMA":
                img0 = X_m_splits[row["split"]][int(row["split_idx"])]
                img_rot = rotate_image_preserve(img0, 15.0)
                img_phot = np.clip(img0.astype(np.float32) * 0.90 + 8.0 + rng.normal(0, 2.0, img0.shape), 0, 255).astype(np.uint8)
                s0 = morph04.segment_mhsma_v8(img0)
                sr = morph04.segment_mhsma_v8(img_rot)
                sp = morph04.segment_mhsma_v8(img_phot)
            else:
                img0 = cv2.imread(row["file_path"])
                img_rot = rotate_image_preserve(img0, 15.0)
                img_phot = np.clip(img0.astype(np.float32) * 0.90 + 8.0 + rng.normal(0, 2.0, img0.shape), 0, 255).astype(np.uint8)
                s0 = morph04.segment_rgb_cohort(img0)
                sr = morph04.segment_rgb_cohort(img_rot)
                sp = morph04.segment_rgb_cohort(img_phot)

            fr = morph04.extract_contour_efa_and_compartments(sr) if sr is not None else None
            fp = morph04.extract_contour_efa_and_compartments(sp) if sp is not None else None
            rot_vals.append({f: fr[f] for f in rep_feats} if fr is not None else {f: np.nan for f in rep_feats})
            phot_vals.append({f: fp[f] for f in rep_feats} if fp is not None else {f: np.nan for f in rep_feats})

            if s0 is not None and sr is not None:
                ux0, uy0 = s0["ap_vec"]
                # Rotate vector (ux0, uy0) by +15 deg image CCW (remember cv2 +15 deg rotates around image Y-down!)
                ang = -np.radians(15.0)
                ux0_r = ux0 * np.cos(ang) - uy0 * np.sin(ang)
                uy0_r = ux0 * np.sin(ang) + uy0 * np.cos(ang)
                uxr, uyr = sr["ap_vec"]
                if (ux0_r * uxr + uy0_r * uyr) < 0:
                    pol_flip_rot += 1
                n_ok_rot += 1
            if s0 is not None and sp is not None:
                ux0, uy0 = s0["ap_vec"]
                uxp, uyp = sp["ap_vec"]
                if (ux0 * uxp + uy0 * uyp) < 0:
                    pol_flip_phot += 1
                n_ok_phot += 1

        df_b = pd.DataFrame(base_vals)
        df_r = pd.DataFrame(rot_vals)
        df_p = pd.DataFrame(phot_vals)
        for f in rep_feats:
            icc_rot = icc_2_1(df_b[f].values, df_r[f].values)
            icc_phot = icc_2_1(df_b[f].values, df_p[f].values)
            icc_rows.append({
                "Cohort": coh, "Feature": f, "N": len(df_b),
                "ICC_Rot15deg": round(icc_rot, 3), "ICC_PhotJitter": round(icc_phot, 3),
                "Polarity_Flip_Rot_Pct": round(100.0 * pol_flip_rot / max(n_ok_rot, 1), 1),
                "Polarity_Flip_Phot_Pct": round(100.0 * pol_flip_phot / max(n_ok_phot, 1), 1),
            })
    df_icc = pd.DataFrame(icc_rows)
    df_icc.to_csv("results/tables/table2b_repeatability_icc.csv", index=False)
    print("\n=== TABLE 2B: REPEATABILITY ICC(2,1) (n=120) ===")
    print(df_icc.to_string(index=False), flush=True)

    # --- 4. QC SELECTION BIAS AUDIT ACROSS ALL LABELS ---
    bias_rows = []
    # HuSHeM chi2 across 4 classes
    ct_h = pd.crosstab(df_h["label_class"], df_h["qc_pass"])
    chi_h = stats.chi2_contingency(ct_h)
    for cls in ct_h.index:
        sub = df_h[df_h["label_class"] == cls]
        bias_rows.append({
            "Cohort": "HuSHeM", "Subgroup": cls, "Total_N": len(sub),
            "QC_Pass_N": int((sub["qc_pass"] == 1).sum()),
            "QC_Pass_Pct": round(100.0 * (sub["qc_pass"] == 1).mean(), 1),
            "Omnibus_p": round(float(chi_h.pvalue), 4),
        })
    # SMIDS chi2 across Normal vs Abnormal
    ct_s = pd.crosstab(df_s["label_class"], df_s["qc_pass"])
    chi_s = stats.chi2_contingency(ct_s)
    for cls in ct_s.index:
        sub = df_s[df_s["label_class"] == cls]
        bias_rows.append({
            "Cohort": "SMIDS", "Subgroup": cls, "Total_N": len(sub),
            "QC_Pass_N": int((sub["qc_pass"] == 1).sum()),
            "QC_Pass_Pct": round(100.0 * (sub["qc_pass"] == 1).mean(), 1),
            "Omnibus_p": round(float(chi_s.pvalue), 4),
        })
    # MHSMA per binary defect label
    for col in ["y_acrosome", "y_head", "y_vacuole", "y_tail"]:
        ct_m = pd.crosstab(df_m[col], df_m["qc_pass"])
        chi_m = stats.chi2_contingency(ct_m)
        for val in [0, 1]:
            sub = df_m[df_m[col] == val]
            bias_rows.append({
                "Cohort": "MHSMA", "Subgroup": f"{col}={val}", "Total_N": len(sub),
                "QC_Pass_N": int((sub["qc_pass"] == 1).sum()),
                "QC_Pass_Pct": round(100.0 * (sub["qc_pass"] == 1).mean(), 1),
                "Omnibus_p": round(float(chi_m.pvalue), 4),
            })
    df_bias = pd.DataFrame(bias_rows)
    df_bias.to_csv("results/tables/table3_qc_selection_bias.csv", index=False)
    print("\n=== TABLE 3: QC SELECTION BIAS AUDIT ===")
    print(df_bias.to_string(index=False))


if __name__ == "__main__":
    main()
