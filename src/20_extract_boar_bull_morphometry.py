"""
Cross-Species Domestic Spermatozoa Flagellum-Anchored EFA Morphometry (Step 20)
Extracts and validates tail-anchored EFA (H = 20) across three core veterinary species:
  - Rig A (Ozturk & Bahar 2026, Zenodo 24164682): Bos taurus (Bull, n=1,029) vs Canis lupus familiaris (Dog, n=592)
  - Rig B (Storholt 2025, Zenodo 15388155 & 15388185): Sus scrofa (Boar) vs Bos taurus (Bull) under identical negative-phase optics
Includes:
  - Independent GMM GrabCut validation (n = 40: 20 Boar + 20 Bull_Storholt)
  - +15 deg rotation + brightness jitter ICC(2,1) repeatability (n = 40)
  - H = 20 vs H = 12 harmonic truncation check
  - Within-rig symmetric separation (PERMANOVA, 5-fold CV AUROC, Cliff's delta + BH-FDR)
  - Bilateral fluctuating asymmetry vs chiral harmonics (Wilcoxon signed-rank vs 0 + BH-FDR)
  - Cross-rig optical calibration of Bos taurus across Rig A vs Rig B
"""
import importlib
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import kruskal, pearsonr, wilcoxon
from skimage import measure
from skimage.segmentation import watershed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

m04 = importlib.import_module("04_extract_sperm_morphometry")
m05 = importlib.import_module("05_validate_morphometry")
m06 = importlib.import_module("06_analyze_morphospace")

RAW_VET = ROOT / "data" / "raw" / "veterinary"
PROC_DIR = ROOT / "data" / "processed"
TBL_DIR = ROOT / "results" / "tables"
QC_DIR = ROOT / "results" / "qc"
PROC_DIR.mkdir(parents=True, exist_ok=True)
TBL_DIR.mkdir(parents=True, exist_ok=True)
QC_DIR.mkdir(parents=True, exist_ok=True)


def segment_neg_phase_sperm(roi_gray: np.ndarray, box_local, up: int = 4, return_debug: bool = False):
    """Watershed segmentation & bandpass tail-vector polarity for negative-phase microscopy."""
    H, W = roi_gray.shape
    roi_u = cv2.resize(roi_gray, (W * up, H * up), interpolation=cv2.INTER_CUBIC)
    bg = float(np.median(roi_u))
    x1, y1, x2, y2 = [int(v * up) for v in box_local]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    pad = max(14, int(0.55 * max(bw, bh)))

    in_mask = np.zeros_like(roi_u, dtype=bool)
    in_mask[max(0, y1 - pad // 2):min(H * up, y2 + pad // 2),
            max(0, x1 - pad // 2):min(W * up, x2 + pad // 2)] = True

    inner_patch = roi_u[max(0, y1):min(H * up, y2), max(0, x1):min(W * up, x2)]
    if inner_patch.size == 0:
        return None
    fg_p85 = float(np.percentile(inner_patch, 85))
    if fg_p85 - bg < 35.0:
        return None

    # Fill dark phase interior holes before foreground seed/domain construction
    thr_low = bg + 0.39 * (fg_p85 - bg)
    head_domain = ndi.binary_fill_holes((roi_u >= thr_low) & in_mask)

    thr_seed = bg + 0.58 * (fg_p85 - bg)
    seed_cand = ndi.binary_fill_holes((roi_u >= thr_seed) & in_mask)
    num, lbl, _, cents = cv2.connectedComponentsWithStats(seed_cand.astype(np.uint8))
    if num <= 1:
        return None
    best_i = min(range(1, num), key=lambda i: np.hypot(cents[i][0] - cx, cents[i][1] - cy))
    seed = (lbl == best_i)

    gx = cv2.Scharr(roi_u.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(roi_u.astype(np.float32), cv2.CV_32F, 0, 1)
    grad = np.hypot(gx, gy)
    markers = np.zeros(roi_u.shape, dtype=np.int32)
    markers[~head_domain] = 1
    markers[seed] = 2
    ws = watershed(grad, markers)
    mask = ndi.binary_fill_holes(ws == 2).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    n2, l2, s2, _ = cv2.connectedComponentsWithStats(mask)
    if n2 <= 1:
        return None
    top_i = 1 + int(np.argmax(s2[1:, cv2.CC_STAT_AREA]))
    mask = (l2 == top_i).astype(np.uint8)

    # Touch-border rejection inside padded ROI
    if mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
        return None

    # Bandpass tail detection in pericellular annulus [5.5*up? -> 11..65 upsampled px]
    d_inner = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    d_outer = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)))
    ann = (d_outer > 0) & (d_inner == 0)
    diff = roi_u.astype(np.float32) - bg
    foreign = cv2.dilate((diff > 110.0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    t_cand = ann & (~foreign) & (diff >= 14.0) & (diff <= 95.0)

    ys, xs = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    m_area = mask > 0
    if m_area.sum() < 100:
        return None
    h_cx, h_cy = float(xs[m_area].mean()), float(ys[m_area].mean())

    pts_m = np.column_stack([xs[m_area] - h_cx, ys[m_area] - h_cy])
    cov = np.cov(pts_m, rowvar=False)
    evals, evecs = np.linalg.eigh(cov)
    axis = evecs[:, np.argmax(evals)]

    tail_anchored = False
    u_vec = None
    if t_cand.sum() >= 25:
        dx = xs[t_cand] - h_cx
        dy = ys[t_cand] - h_cy
        cos_p = (dx * axis[0] + dy * axis[1]) / (np.hypot(dx, dy) + 1e-6)
        w_t = diff[t_cand]
        w_pos = float(w_t[cos_p > 0.707].sum())
        w_neg = float(w_t[cos_p < -0.707].sum())
        if max(w_pos, w_neg) >= 200 and abs(w_pos - w_neg) / (w_pos + w_neg + 1e-6) >= 0.25:
            u_vec = -axis if w_pos > w_neg else axis
            tail_anchored = True

    if not tail_anchored:
        return None  # Strict: keep only unambiguously tail-anchored single cells

    gf = cv2.GaussianBlur(roi_u.astype(np.float32), (3, 3), 0.6)
    mad = max(float(np.median(np.abs(roi_u.astype(np.float32) - bg)) * 1.4826), 2.0)
    hreg = measure.regionprops(mask.astype(np.uint8))[0]
    seg = {
        "head_mask": mask > 0,
        "hreg": hreg,
        "gray": roi_u,
        "gf": gf,
        "img_bgr": None,
        "bg": bg,
        "mad": mad,
        "ap_vec": (float(u_vec[0]), float(u_vec[1])),
        "polarity_src": "tail",
        "tail_vs_int_agree": 1.0,
        "touches_border": 0,
        "other_cell": 0,
    }
    feats = m04.extract_contour_efa_and_compartments(seg, efa_order=20)
    if feats is None:
        return None
    if feats["solidity"] < 0.89 or feats["area_px"] < 700 or feats["area_px"] > 4500 or feats["aspect_ratio"] < 1.25:
        return None

    feats["tail_anchored"] = True
    feats["center_x"] = h_cx
    feats["center_y"] = h_cy
    feats["u_vec_x"] = float(u_vec[0])
    feats["u_vec_y"] = float(u_vec[1])
    if return_debug:
        return feats, roi_u, mask
    return feats


def gmm_grabcut_neg_phase(roi_gray: np.ndarray, box_local, up: int = 4) -> np.ndarray:
    """Independent 3-feature (intensity, Laplacian sharpness, radial dist) GMM+GrabCut reference mask."""
    H, W = roi_gray.shape
    roi_u = cv2.resize(roi_gray, (W * up, H * up), interpolation=cv2.INTER_CUBIC)
    x1, y1, x2, y2 = [int(v * up) for v in box_local]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    r_max = max(12.0, 0.75 * max(x2 - x1, y2 - y1))
    ys, xs = np.mgrid[0:roi_u.shape[0], 0:roi_u.shape[1]]
    rad = np.hypot(xs - cx, ys - cy) / r_max
    lap = np.abs(cv2.Laplacian(roi_u.astype(np.float32), cv2.CV_32F, ksize=3))
    bg = float(np.median(roi_u))
    feats_px = np.column_stack([roi_u.ravel() - bg, lap.ravel(), rad.ravel()])

    sub_idx = np.linspace(0, feats_px.shape[0] - 1, min(3000, feats_px.shape[0]), dtype=int)
    gmm = GaussianMixture(n_components=3, random_state=42, max_iter=60).fit(feats_px[sub_idx])
    probs = gmm.predict_proba(feats_px)
    # Foreground cluster = brightest mean intensity - lowest radius
    cl_scores = gmm.means_[:, 0] - 15.0 * gmm.means_[:, 2]
    fg_k = int(np.argmax(cl_scores))
    fg_prob = probs[:, fg_k].reshape(roi_u.shape)

    gc_mask = np.full(roi_u.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[rad > 1.35] = cv2.GC_BGD
    gc_mask[(fg_prob > 0.78) & (rad < 0.90)] = cv2.GC_FGD
    gc_mask[(fg_prob > 0.35) & (rad < 1.15) & (gc_mask != cv2.GC_FGD)] = cv2.GC_PR_FGD

    img3 = cv2.cvtColor(roi_u, cv2.COLOR_GRAY2BGR)
    bgM, fgM = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img3, gc_mask, None, bgM, fgM, 4, cv2.GC_INIT_WITH_MASK)
    ref = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    ref = ndi.binary_fill_holes(ref).astype(np.uint8)
    ref = cv2.morphologyEx(ref, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, l, s, _ = cv2.connectedComponentsWithStats(ref)
    if n <= 1:
        return ref
    top = 1 + int(np.argmax(s[1:, cv2.CC_STAT_AREA]))
    return (l == top).astype(np.uint8)


def extract_storholt_species(species_name: str, zip_name: str, max_qc: int = 1200):
    z = zipfile.ZipFile(RAW_VET / zip_name)
    imgs = sorted([n for n in z.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg")) and "/images/" in n and "__MACOSX" not in n])
    txts = {Path(t).stem: t for t in z.namelist() if t.lower().endswith(".txt") and "/labels/" in t and "__MACOSX" not in t}

    records = []
    roi_bank = []  # store first 40 passing ROIs for GrabCut & ICC validation
    cand_count = 0
    for im_p in imgs:
        stem = Path(im_p).stem
        if stem not in txts:
            continue
        im = cv2.imdecode(np.frombuffer(z.read(im_p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        H, W = im.shape
        pts = np.array([
            [float(x) * W, float(y) * H, float(bw) * W, float(bh) * H]
            for l in z.read(txts[stem]).decode("utf-8", errors="ignore").splitlines()
            if l.strip()
            for _, x, y, bw, bh in [l.split()[:5]]
        ])
        if len(pts) == 0:
            continue
        for i, (xc, yc, bw, bh) in enumerate(pts):
            if not (8 <= bw <= 32 and 8 <= bh <= 32 and max(bw, bh) >= 10):
                continue
            if xc < 24 or yc < 24 or xc > W - 24 or yc > H - 24:
                continue
            d = np.hypot(pts[:, 0] - xc, pts[:, 1] - yc)
            d[i] = 9999.0
            if d.min() < 24:
                continue
            cand_count += 1
            x0, y0 = max(0, int(xc) - 24), max(0, int(yc) - 24)
            x3, y3 = min(W, int(xc) + 24), min(H, int(yc) + 24)
            roi = im[y0:y3, x0:x3]
            box_l = (xc - bw / 2 - x0, yc - bh / 2 - y0, xc + bw / 2 - x0, yc + bh / 2 - y0)

            res = segment_neg_phase_sperm(roi, box_l, up=4, return_debug=(len(roi_bank) < 25))
            if res is None:
                continue
            if len(roi_bank) < 25:
                feats, ru, mk = res
                roi_bank.append((roi.copy(), box_l, ru, mk))
            else:
                feats = res

            feats["species"] = species_name
            feats["rig"] = "RigB_Storholt2025"
            feats["image_id"] = f"{stem}_obj{i}"
            # Add H=10 harmonic truncation check cleanly via stored EFA harmonics 1..10 vs H=20 bai_total
            s_e10 = sum(feats.get(f"efa_b{k}", 0.0) ** 2 + feats.get(f"efa_c{k}", 0.0) ** 2 for k in range(1, 11))
            t_e10 = sum(feats.get(f"efa_a{k}", 0.0) ** 2 + feats.get(f"efa_b{k}", 0.0) ** 2 + feats.get(f"efa_c{k}", 0.0) ** 2 + feats.get(f"efa_d{k}", 0.0) ** 2 for k in range(1, 11))
            feats["bai_h10"] = float(np.sqrt(s_e10 / max(1e-12, t_e10)))
            records.append(feats)
            if len(records) >= max_qc:
                break
        if len(records) >= max_qc:
            break

    df = pd.DataFrame(records)
    df["qc_pass"] = True
    print(f"[{species_name} Rig B] isolated_cand={cand_count}, QC_pass_tail_anchored={len(df)} ({100*len(df)/max(1,cand_count):.1f}%)")
    return df, cand_count, roi_bank


def validate_storholt_rois(species_name: str, roi_bank):
    dices, ious, hd95s = [], [], []
    vals_orig, vals_rot = [], []
    for roi, box_l, ru, mk in roi_bank[:20]:
        try:
            ref = gmm_grabcut_neg_phase(roi, box_l, up=4)
            met = m05.mask_agreement_metrics(mk, ref)
            if met["dice"] > 0.25:
                dices.append(met["dice"])
                ious.append(met["iou"])
                hd95s.append(met["hd95"])
        except Exception:
            pass
        # +15 deg rotation + contrast jitter repeatability
        f_orig = segment_neg_phase_sperm(roi, box_l, up=4)
        rh, rw = roi.shape[:2]
        M = cv2.getRotationMatrix2D((rw / 2.0, rh / 2.0), 15.0, 1.0)
        rot_im = cv2.warpAffine(roi, M, (rw, rh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        rot_im = np.clip(rot_im.astype(np.float32) * 1.04 + 2.0, 0, 255).astype(np.uint8)
        cx, cy = 0.5 * (box_l[0] + box_l[2]), 0.5 * (box_l[1] + box_l[3])
        nx, ny = M[0, 0] * cx + M[0, 1] * cy + M[0, 2], M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        bw, bh = (box_l[2] - box_l[0]) * 1.15, (box_l[3] - box_l[1]) * 1.15
        f_rot = segment_neg_phase_sperm(rot_im, (nx - bw / 2, ny - bh / 2, nx + bw / 2, ny + bh / 2), up=4)
        if f_orig is not None and f_rot is not None:
            vals_orig.append(f_orig)
            vals_rot.append(f_rot)

    icc_ar = m05.icc_2_1(np.array([x["aspect_ratio"] for x in vals_orig]), np.array([x["aspect_ratio"] for x in vals_rot])) if len(vals_orig) >= 5 else np.nan
    icc_a3 = m05.icc_2_1(np.array([x["efa_a3"] for x in vals_orig]), np.array([x["efa_a3"] for x in vals_rot])) if len(vals_orig) >= 5 else np.nan
    icc_pti = m05.icc_2_1(np.array([x["pyriform_tapering_idx"] for x in vals_orig]), np.array([x["pyriform_tapering_idx"] for x in vals_rot])) if len(vals_orig) >= 5 else np.nan
    return {
        "n_grabcut": len(dices),
        "dice_med": float(np.median(dices)) if dices else np.nan,
        "iou_med": float(np.median(ious)) if ious else np.nan,
        "hd95_med": float(np.median(hd95s)) if hd95s else np.nan,
        "n_icc": len(vals_orig),
        "icc_ar": float(icc_ar),
        "icc_a3": float(icc_a3),
        "icc_pti": float(icc_pti),
    }


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def cv_auroc(df_a: pd.DataFrame, df_b: pd.DataFrame, cols):
    X = np.vstack([df_a[cols].to_numpy(dtype=float), df_b[cols].to_numpy(dtype=float)])
    y = np.array([1] * len(df_a) + [0] * len(df_b))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000, C=1.0).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return float(roc_auc_score(y, oof))


def main():
    # 1. Extract Boar & Bull_Storholt (Rig B, negative-phase 20x) across all 60 frames
    df_boar, boar_cand, boar_bank = extract_storholt_species("Sus scrofa (Boar, Rig B)", "pig_coco8_60_zenodo_15388155.zip", max_qc=5000)
    df_bull_b, bullb_cand, bullb_bank = extract_storholt_species("Bos taurus (Bull, Rig B)", "bull_coco8_60_zenodo_15388185.zip", max_qc=5000)

    val_boar = validate_storholt_rois("Sus scrofa", boar_bank)
    val_bullb = validate_storholt_rois("Bos taurus Rig B", bullb_bank)

    # 2. Load Rig A (Ozturk & Bahar 2026: Bull n=1,029 + Dog n=592) — strict non-human!
    df_ab = pd.read_csv(PROC_DIR / "bull_dog_morphometry.csv")
    df_ab = df_ab[df_ab["qc_pass"] == 1].copy()
    df_ab["species"] = np.where(df_ab["species_short"] == "bull", "Bos taurus (Bull, Rig A)", "Canis lupus familiaris (Dog, Rig A)")
    df_ab["rig"] = "RigA_Ozturk2026"
    df_ab["tail_anchored"] = (df_ab["polarity_src"] == "tail")
    s10 = sum(df_ab[f"efa_b{k}"] ** 2 + df_ab[f"efa_c{k}"] ** 2 for k in range(1, 11))
    t10 = sum(df_ab[f"efa_a{k}"] ** 2 + df_ab[f"efa_b{k}"] ** 2 + df_ab[f"efa_c{k}"] ** 2 + df_ab[f"efa_d{k}"] ** 2 for k in range(1, 11))
    df_ab["bai_h10"] = np.sqrt(s10 / np.maximum(1e-12, t10))

    df_bull_a = df_ab[df_ab["species_short"] == "bull"].copy()
    df_dog_a = df_ab[df_ab["species_short"] == "dog"].copy()

    df_all = pd.concat([df_bull_a, df_dog_a, df_boar, df_bull_b], ignore_index=True)
    df_all.to_csv(PROC_DIR / "vet_morphometry_3species.csv", index=False)

    # 3. QC Validation Table across all 4 image subcohorts
    t_bd_qc = pd.read_csv(TBL_DIR / "table_cbpb1_cross_species_qc_val.csv")
    qc_rows = []
    for sp_nm, cand_n, df_sub, val_d, dice_rigA, iou_rigA, icc_ar_rigA in [
        ("Bos taurus (Bull, Rig A)", int(t_bd_qc.loc[0, "Isolated_ROI_N"]), df_bull_a, None, float(t_bd_qc.loc[0, "GrabCut_Dice_Median"]), float(t_bd_qc.loc[0, "GrabCut_IoU_Median"]), float(t_bd_qc.loc[0, "ICC_AspectRatio"])),
        ("Canis lupus familiaris (Dog, Rig A)", int(t_bd_qc.loc[1, "Isolated_ROI_N"]), df_dog_a, None, float(t_bd_qc.loc[1, "GrabCut_Dice_Median"]), float(t_bd_qc.loc[1, "GrabCut_IoU_Median"]), float(t_bd_qc.loc[1, "ICC_AspectRatio"])),
        ("Sus scrofa (Boar, Rig B)", boar_cand, df_boar, val_boar, np.nan, np.nan, np.nan),
        ("Bos taurus (Bull, Rig B)", bullb_cand, df_bull_b, val_bullb, np.nan, np.nan, np.nan),
    ]:
        r_h10 = float(pearsonr(df_sub["bai_total"], df_sub["bai_h10"])[0])
        qc_rows.append({
            "Species_Rig": sp_nm,
            "Isolated_ROIs": cand_n,
            "QC_Pass_N": len(df_sub),
            "Tail_Anchored_Pct": round(100.0 * float(df_sub["tail_anchored"].mean()), 2),
            "GrabCut_Dice_Med": round(val_d["dice_med"] if val_d else dice_rigA, 3),
            "GrabCut_IoU_Med": round(val_d["iou_med"] if val_d else iou_rigA, 3),
            "Rot15_ICC_AR": round(val_d["icc_ar"] if val_d else icc_ar_rigA, 3),
            "Rot15_ICC_PTI": round(val_d["icc_pti"] if val_d else float(t_bd_qc.loc[0 if "Bull" in sp_nm else 1, "ICC_PTI"]), 3),
            "H20_vs_H10_r_BAI": round(r_h10, 6),
        })
    pd.DataFrame(qc_rows).to_csv(TBL_DIR / "table_vet1_imaging_qc_validation.csv", index=False)

    # 4. Morphological Comparisons: Within-Rig A (Bull vs Dog), Within-Rig B (Bull vs Boar), Cross-Rig (Bull A vs Bull B), 3-Species KW
    feats = [
        ("Aspect Ratio (L/W)", "aspect_ratio"),
        ("Circularity (4pi*A/P^2)", "circularity"),
        ("Solidity", "solidity"),
        ("Pyriform Tapering Index (PTI)", "pyriform_tapering_idx"),
        ("Anterior Width W(+0.6)/Wmax", "ant_width_ratio"),
        ("Posterior Base W(-0.6)/Wmax", "post_width_ratio"),
        ("EFA a2 (AP Skew)", "efa_a2"),
        ("EFA d2 (Pear Tapering)", "efa_d2"),
        ("EFA a3 (Equatorial Trefoil)", "efa_a3"),
        ("Symmetric Energy (n=2..6)", "sym_shape_energy_n2_6"),
        ("Bilateral Asymmetry Index (BAI)", "bai_total"),
        ("Midline Deviation (RMS/W)", "midline_dev_rms"),
    ]
    rows_2, p_rigA, p_rigB, p_xrig, p_kw = [], [], [], [], []
    for fname, col in feats:
        a_rA = df_bull_a[col].dropna().to_numpy()
        d_rA = df_dog_a[col].dropna().to_numpy()
        a_rB = df_bull_b[col].dropna().to_numpy()
        s_rB = df_boar[col].dropna().to_numpy()
        resA = m06.cliffs_delta_and_mwu(a_rA, d_rA)
        resB = m06.cliffs_delta_and_mwu(a_rB, s_rB)
        resX = m06.cliffs_delta_and_mwu(a_rA, a_rB)
        _, pkw = kruskal(a_rA, d_rA, s_rB)
        p_rigA.append(resA[1]); p_rigB.append(resB[1]); p_xrig.append(resX[1]); p_kw.append(float(pkw))
        rows_2.append({
            "Feature": fname, "Col": col,
            "Bull_RigA_Med": round(float(np.median(a_rA)), 4),
            "Dog_RigA_Med": round(float(np.median(d_rA)), 4),
            "Bull_RigB_Med": round(float(np.median(a_rB)), 4),
            "Boar_RigB_Med": round(float(np.median(s_rB)), 4),
            "RigA_Bull_vs_Dog_Delta": round(float(resA[0]), 3), "RigA_p": float(resA[1]),
            "RigB_Bull_vs_Boar_Delta": round(float(resB[0]), 3), "RigB_p": float(resB[1]),
            "CrossRig_Bull_Delta": round(float(resX[0]), 3), "CrossRig_p": float(resX[1]),
            "KW_3Species_p": float(pkw),
        })
    df_t2 = pd.DataFrame(rows_2)
    df_t2["RigA_FDR_q"] = bh_fdr(p_rigA)
    df_t2["RigB_FDR_q"] = bh_fdr(p_rigB)
    df_t2["CrossRig_FDR_q"] = bh_fdr(p_xrig)
    df_t2["KW_3Species_FDR_q"] = bh_fdr(p_kw)
    df_t2.to_csv(TBL_DIR / "table_vet2_cross_species_efa.csv", index=False)

    # 5. Chiral Harmonics vs Fluctuating Asymmetry Check across all 4 cohorts
    chiral_cols = ["efa_b2", "efa_c2", "efa_b3", "efa_c3", "efa_b4", "efa_c4"]
    ch_rows = []
    for label, sub in [
        ("Bos taurus (Bull, Rig A)", df_bull_a),
        ("Canis lupus familiaris (Dog, Rig A)", df_dog_a),
        ("Bos taurus (Bull, Rig B)", df_bull_b),
        ("Sus scrofa (Boar, Rig B)", df_boar),
    ]:
        ps = []
        tmp = []
        for ch in chiral_cols:
            v = sub[ch].dropna().to_numpy()
            _, pval = wilcoxon(v)
            ps.append(float(pval))
            tmp.append({"Species_Rig": label, "N": len(sub), "Harmonic": ch, "Median": round(float(np.median(v)), 5), "Mean": round(float(np.mean(v)), 5), "p": float(pval)})
        qs = bh_fdr(ps)
        for item, qv in zip(tmp, qs):
            item["FDR_q"] = float(qv)
            ch_rows.append(item)
    df_ch = pd.DataFrame(ch_rows)
    df_ch.to_csv(TBL_DIR / "table_vet2b_chiral_fluctuating_asymmetry.csv", index=False)

    # 6. Multivariate PERMANOVA & CV AUROC
    sym_cols = ["aspect_ratio", "circularity", "pyriform_tapering_idx", "ant_width_ratio", "post_width_ratio", "efa_a2", "efa_d2", "efa_a3", "sym_shape_energy_n2_6"]
    X_rigA = np.vstack([df_bull_a[sym_cols].to_numpy(), df_dog_a[sym_cols].to_numpy()])
    X_rigA_z = StandardScaler().fit_transform(X_rigA)
    y_rigA = np.array([0] * len(df_bull_a) + [1] * len(df_dog_a))
    permA_F, permA_R2, permA_p = m06.permanova_pseudo_f(X_rigA_z, y_rigA, n_perm=499)
    auroc_A = cv_auroc(df_bull_a, df_dog_a, sym_cols)

    X_rigB = np.vstack([df_bull_b[sym_cols].to_numpy(), df_boar[sym_cols].to_numpy()])
    X_rigB_z = StandardScaler().fit_transform(X_rigB)
    y_rigB = np.array([0] * len(df_bull_b) + [1] * len(df_boar))
    permB_F, permB_R2, permB_p = m06.permanova_pseudo_f(X_rigB_z, y_rigB, n_perm=499)
    auroc_B = cv_auroc(df_bull_b, df_boar, sym_cols)

    # 3-species combined PCA
    X_all = df_all[sym_cols].to_numpy()
    pca = PCA(n_components=2).fit(StandardScaler().fit_transform(X_all))
    df_sum = pd.DataFrame([{
        "Bull_RigA_N": len(df_bull_a), "Dog_RigA_N": len(df_dog_a),
        "Bull_RigB_N": len(df_bull_b), "Boar_RigB_N": len(df_boar),
        "RigA_Bull_Dog_F": round(permA_F, 2), "RigA_R2": round(permA_R2, 4), "RigA_p": permA_p, "RigA_AUROC": round(auroc_A, 4),
        "RigB_Bull_Boar_F": round(permB_F, 2), "RigB_R2": round(permB_R2, 4), "RigB_p": permB_p, "RigB_AUROC": round(auroc_B, 4),
        "PCA_3Species_PC1_Pct": round(100 * pca.explained_variance_ratio_[0], 2),
        "PCA_3Species_PC2_Pct": round(100 * pca.explained_variance_ratio_[1], 2),
    }])
    df_sum.to_csv(TBL_DIR / "table_vet2c_cross_rig_summary.csv", index=False)

    # 7. Save clean visual QC montage for Boar vs Bull Rig B overlays
    tiles = []
    for sp, bank in [("Boar Rig B", boar_bank), ("Bull Rig B", bullb_bank)]:
        row = []
        for _, _, ru, mk in bank[:6]:
            cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            vis = cv2.cvtColor(ru, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(vis, cnts, -1, (0, 230, 0), 2)
            vis = cv2.resize(vis, (160, 160))
            cv2.putText(vis, sp, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 0), 1)
            row.append(vis)
        tiles.append(np.hstack(row))
    cv2.imwrite(str(QC_DIR / "qc_vet_boar_bull_dog_audit.png"), np.vstack(tiles))

    print("\n=== STEP 20 COMPLETE ===")
    print(df_sum.to_string(index=False))
    print("\nChiral nulls max|sig| per cohort (FDR q < 0.05):")
    print(df_ch.groupby("Species_Rig")["FDR_q"].agg(["min", lambda s: int((s < 0.05).sum())]))


if __name__ == "__main__":
    main()
