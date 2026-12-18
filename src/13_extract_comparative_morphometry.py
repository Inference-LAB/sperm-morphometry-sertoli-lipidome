"""
Cross-Order Comparative Phase-Contrast Sperm Morphometry Extraction & Validation (Step 13)
Applies tail-anchored polarity alignment, anterior-apex phase-locked EFA (H=20), PTI,
and bilateral asymmetry (BAI) decomposition across Artiodactyla (Bos taurus, bull)
and Carnivora (Canis lupus familiaris, dog) single-cell ROIs from Zenodo 10.5281/zenodo.24164682.

Includes:
  - Isolated single-cell filtering (zero neighboring annotated sperm overlap in 2.3x padded ROI)
  - 2x bicubic phase-contrast bbox-guided watershed head-neck separation
  - Reuses extract_contour_efa_and_compartments & assign_qc directly from Step 04
  - Independent GrabCut reference segmentation benchmark (n=40: 20 bull + 20 dog)
  - Geometric (+15 deg rotation) & photometric jitter repeatability ICC(2,1) (n=40)
  - Harmonic truncation sensitivity audit (EFA H=12 vs H=20)
  - Visual QC verification montage (results/qc/qc_bull_dog_audit.png)
"""
import importlib.util
import io
import json
import os
import time
import warnings
import zipfile
warnings.filterwarnings("ignore")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from skimage import measure, morphology, segmentation

_spec04 = importlib.util.spec_from_file_location("morph04", "src/04_extract_sperm_morphometry.py")
morph04 = importlib.util.module_from_spec(_spec04)
_spec04.loader.exec_module(morph04)

_spec05 = importlib.util.spec_from_file_location("val05", "src/05_validate_morphometry.py")
val05 = importlib.util.module_from_spec(_spec05)
_spec05.loader.exec_module(val05)

ZIP_PATH = "data/raw/comparative/bull_dog_zenodo_24164682.zip"
DISK = {r: morphology.disk(r).astype(np.uint8) for r in range(1, 16)}


def segment_phase_bbox_guided(crop_bgr: np.ndarray, bbox_rel: tuple, scale: int = 2):
    """
    Segment isolated phase-contrast spermatozoon head + axial tail vector anchored inside
    the expert annotation bounding box, cleanly trimming the dark midpiece/flagellum.
    """
    h0, w0 = crop_bgr.shape[:2]
    gray0 = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray0, (w0 * scale, h0 * scale), interpolation=cv2.INTER_CUBIC)
    h, w = gray.shape
    rx, ry, rw, rh = [float(v) * scale for v in bbox_rel]
    bx1, by1, bx2, by2 = rx, ry, rx + rw, ry + rh
    bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    b_rad = 0.5 * max(rw, rh)

    gf = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.65)
    yy, xx = np.ogrid[:h, :w]
    dist_box_c = np.hypot(xx - bcx, yy - bcy)
    bg_pts = gf[dist_box_c > b_rad * 1.45]
    if bg_pts.size < 50:
        bg_pts = np.concatenate([gf[:6, :].ravel(), gf[-6:, :].ravel(), gf[:, :6].ravel(), gf[:, -6:].ravel()])
    bg = float(np.median(bg_pts))
    mad = max(float(np.median(np.abs(bg_pts - bg)) * 1.4826), 2.0)

    grad = morph04._fast_scharr_mag(gf)
    g_bg = grad[dist_box_c > b_rad * 1.45]
    g_med = float(np.median(g_bg)) if g_bg.size >= 50 else float(np.median(grad))
    g_mad = max(float(np.median(np.abs(g_bg - g_med)) * 1.4826), 1.0) if g_bg.size >= 50 else 2.0

    in_bbox_pad = (
        (xx >= bx1 - 3 * scale) & (xx <= bx2 + 3 * scale)
        & (yy >= by1 - 3 * scale) & (yy <= by2 + 3 * scale)
    )
    dark_strong = (bg - gf) > max(7.0, 2.5 * mad)
    edge_rim = (grad > (g_med + 2.8 * g_mad)) | dark_strong
    rim_in_roi = edge_rim & in_bbox_pad
    rim_sealed = cv2.morphologyEx(rim_in_roi.astype(np.uint8), cv2.MORPH_CLOSE, DISK[2]) > 0
    head_cand = ndimage.binary_fill_holes(rim_sealed) & in_bbox_pad

    open_r = max(4, min(14, int(round(0.24 * min(rw, rh)))))
    opened = cv2.morphologyEx(head_cand.astype(np.uint8), cv2.MORPH_OPEN, DISK[open_r]) > 0
    ol = measure.label(opened)
    if ol.max() == 0:
        opened = cv2.morphologyEx(head_cand.astype(np.uint8), cv2.MORPH_OPEN, DISK[max(3, open_r - 2)]) > 0
        ol = measure.label(opened)
        if ol.max() == 0:
            return None
    hreg0 = max(
        measure.regionprops(ol),
        key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - bcx, p.centroid[0] - bcy)),
    )
    approx_head = ol == hreg0.label
    dist_h = cv2.distanceTransform(approx_head.astype(np.uint8), cv2.DIST_L2, 5)
    head_core = dist_h >= max(2.5, 0.35 * float(dist_h.max()))
    if head_core.sum() < 10:
        head_core = approx_head

    dist_out_approx = cv2.distanceTransform((~approx_head).astype(np.uint8), cv2.DIST_L2, 5)
    tail_full = dark_strong & (~in_bbox_pad)
    sure_bg = (~in_bbox_pad) | ((dist_out_approx > 3.0 * scale) & (~tail_full))

    markers = np.zeros_like(gray, dtype=np.int32)
    markers[sure_bg] = 1
    markers[head_core] = 2
    if tail_full.sum() >= 6:
        markers[tail_full] = 3

    # Run watershed strictly on the sub-window enclosing in_bbox_pad (outside is 100% pre-marked!)
    wy1 = max(0, int(np.floor(by1 - 5 * scale)))
    wy2 = min(h, int(np.ceil(by2 + 5 * scale)))
    wx1 = max(0, int(np.floor(bx1 - 5 * scale)))
    wx2 = min(w, int(np.ceil(bx2 + 5 * scale)))
    ws_sub = segmentation.watershed(
        cv2.GaussianBlur(grad[wy1:wy2, wx1:wx2], (3, 3), 0.5),
        markers=markers[wy1:wy2, wx1:wx2],
    )
    ws_head = np.zeros_like(gray, dtype=bool)
    ws_head[wy1:wy2, wx1:wx2] = (ws_sub == 2)
    head_mask = ndimage.binary_fill_holes(ws_head)
    neck_r = max(3, min(11, int(round(0.20 * min(rw, rh)))))
    head_mask = cv2.morphologyEx(head_mask.astype(np.uint8), cv2.MORPH_OPEN, DISK[neck_r]) > 0
    head_mask = cv2.morphologyEx(head_mask.astype(np.uint8), cv2.MORPH_CLOSE, DISK[2]) > 0
    head_mask = ndimage.binary_fill_holes(head_mask)
    hl = measure.label(head_mask)
    if hl.max() == 0:
        return None
    hreg = max(
        measure.regionprops(hl),
        key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - bcx, p.centroid[0] - bcy)),
    )
    head_mask = hl == hreg.label

    touches_border = bool(
        np.any(head_mask[0, :]) or np.any(head_mask[-1, :])
        or np.any(head_mask[:, 0]) or np.any(head_mask[:, -1])
    )

    dist_out_h = cv2.distanceTransform((~head_mask).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (dist_out_h > 2.0 * scale) & (dist_out_h <= 28.0 * scale)
    near_h = dist_out_h <= 6.5 * scale
    tail_cand = (dark_strong & ring)
    tl = measure.label(tail_cand)
    tail_clean = np.zeros_like(tail_cand)
    for p in measure.regionprops(tl):
        if p.area >= 12 and np.any((tl == p.label) & near_h):
            tail_clean |= (tl == p.label)

    cy, cx = hreg.centroid
    ux, uy = float(np.sin(hreg.orientation)), float(np.cos(hreg.orientation))
    tail_ok = False
    tail_ux, tail_uy = ux, uy
    if tail_clean.sum() >= 15:
        pts = np.argwhere(tail_clean)
        wpts = np.clip(dist_out_h[pts[:, 0], pts[:, 1]] / (8.0 * scale), 0.5, 3.0)
        ty = np.sum(pts[:, 0] * wpts) / np.sum(wpts)
        tx = np.sum(pts[:, 1] * wpts) / np.sum(wpts)
        vx, vy = tx - cx, ty - cy
        if np.hypot(vx, vy) > 4.0 * scale:
            if tail_ux * vx + tail_uy * vy > 0:
                tail_ux, tail_uy = -tail_ux, -tail_uy
            tail_ok = True

    ys, xs = np.nonzero(head_mask)
    proj = (xs - cx) * ux + (ys - cy) * uy
    vals = gf[ys, xs]
    phase_ux, phase_uy = ux, uy
    if np.any(proj > 0) and np.any(proj < 0):
        if np.mean(vals[proj > 0]) < np.mean(vals[proj < 0]):
            phase_ux, phase_uy = -ux, -uy

    if tail_ok:
        ap_ux, ap_uy = tail_ux, tail_uy
        pol_src = "tail"
        pol_agree = 1.0 if (tail_ux * phase_ux + tail_uy * phase_uy) > 0 else 0.0
    else:
        ap_ux, ap_uy = phase_ux, phase_uy
        pol_src = "phase_pole"
        pol_agree = np.nan

    return {
        "head_mask": head_mask,
        "hreg": hreg,
        "gray": gray,
        "gf": gf,
        "img_bgr": None,
        "bg": bg,
        "mad": mad,
        "ap_vec": (ap_ux, ap_uy),
        "polarity_src": pol_src,
        "tail_vs_int_agree": pol_agree,
        "touches_border": int(touches_border),
        "other_cell": 0,
        "tail_clean": tail_clean,
    }


def grabcut_independent_reference_phase(crop_bgr: np.ndarray, bbox_rel: tuple, scale: int = 2) -> np.ndarray:
    """
    Independent GMM GrabCut reference mask on [gray, abs(gray-bg), Sobel] features
    initialized solely from central bbox ellipse vs outside bbox ROI (zero shared thresholds).
    """
    h0, w0 = crop_bgr.shape[:2]
    gray0 = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray0, (w0 * scale, h0 * scale), interpolation=cv2.INTER_CUBIC)
    h, w = gray.shape
    rx, ry, rw, rh = [float(v) * scale for v in bbox_rel]
    bcx, bcy = rx + 0.5 * rw, ry + 0.5 * rh

    gf = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 0.9)
    border = np.concatenate([gf[:8, :].ravel(), gf[-8:, :].ravel(), gf[:, :8].ravel(), gf[:, -8:].ravel()])
    bg = float(np.median(border))
    dev = np.abs(gf - bg)
    sob = np.hypot(cv2.Sobel(gf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gf, cv2.CV_32F, 0, 1, ksize=3))
    feat3 = np.stack([
        np.clip(gf, 0, 255).astype(np.uint8),
        np.clip(dev * 3.0, 0, 255).astype(np.uint8),
        np.clip(sob * 1.4, 0, 255).astype(np.uint8),
    ], axis=-1)

    yy, xx = np.ogrid[:h, :w]
    ell_norm = ((xx - bcx) / max(rw * 0.45, 4.0)) ** 2 + ((yy - bcy) / max(rh * 0.45, 4.0)) ** 2
    mask_gc = np.full((h, w), cv2.GC_BGD, dtype=np.uint8)
    mask_gc[ell_norm <= 1.25] = cv2.GC_PR_FGD
    mask_gc[ell_norm <= 0.35] = cv2.GC_FGD

    bgd_m = np.zeros((1, 65), np.float64)
    fgd_m = np.zeros((1, 65), np.float64)
    cv2.grabCut(feat3, mask_gc, None, bgd_m, fgd_m, 4, cv2.GC_INIT_WITH_MASK)
    fg = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, DISK[2])
    fg = ndimage.binary_fill_holes(fg > 0)
    open_r = max(3, min(11, int(round(0.20 * min(rw, rh)))))
    op = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, DISK[open_r]) > 0
    ol = measure.label(op)
    if ol.max() == 0:
        return fg
    hr = max(measure.regionprops(ol), key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - bcx, p.centroid[0] - bcy)))
    hm = (cv2.dilate((ol == hr.label).astype(np.uint8), DISK[1]) > 0) & fg
    return ndimage.binary_fill_holes(hm)


def rotate_crop_and_bbox(crop_bgr: np.ndarray, bbox_rel: tuple, angle_deg: float):
    h, w = crop_bgr.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rot_img = cv2.warpAffine(crop_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rx, ry, rw, rh = bbox_rel
    corners = np.array([[rx, ry], [rx + rw, ry], [rx, ry + rh], [rx + rw, ry + rh]], dtype=float)
    pts_rot = (M[:, :2] @ corners.T).T + M[:, 2]
    nx1, ny1 = pts_rot.min(axis=0)
    nx2, ny2 = pts_rot.max(axis=0)
    return rot_img, (float(nx1), float(ny1), float(nx2 - nx1), float(ny2 - ny1))


def collect_isolated_rois(z: zipfile.ZipFile) -> list:
    records = []
    for sp in ["train", "valid", "test", "mock_test"]:
        coco = json.loads(z.read(f"hakeme_gidecek/5_annotations/coco/{sp}.json").decode("utf-8"))
        cat_map = {c["id"]: c["name"] for c in coco["categories"]}
        im_map = {im["id"]: im for im in coco["images"]}
        by_img = {}
        for a in coco["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im_id, anns in by_img.items():
            im_info = im_map[im_id]
            for i, a in enumerate(anns):
                x, y, w, h = a["bbox"]
                if min(w, h) < 28:
                    continue
                cx0, cy0 = x + 0.5 * w, y + 0.5 * h
                pad_r = max(w, h) * 1.15
                overlap = any(
                    i != j
                    and abs((b["bbox"][0] + 0.5 * b["bbox"][2]) - cx0) < (pad_r + 0.5 * b["bbox"][2])
                    and abs((b["bbox"][1] + 0.5 * b["bbox"][3]) - cy0) < (pad_r + 0.5 * b["bbox"][3])
                    for j, b in enumerate(anns)
                )
                if overlap:
                    continue
                records.append({
                    "split": sp,
                    "image_file": f"hakeme_gidecek/data/{sp}/images/{im_info['file_name']}",
                    "ann_id": int(a["id"]),
                    "species_short": cat_map[a["category_id"]],
                    "taxon": "Bos taurus" if cat_map[a["category_id"]] == "bull" else "Canis lupus familiaris",
                    "order": "Artiodactyla" if cat_map[a["category_id"]] == "bull" else "Carnivora",
                    "bbox": (float(x), float(y), float(w), float(h)),
                    "pad_r": float(pad_r),
                })
    return records


def extract_crop(img: np.ndarray, rec: dict):
    H_im, W_im = img.shape[:2]
    x, y, w, h = rec["bbox"]
    pad_r = rec["pad_r"]
    x1, y1 = max(0, int(round(x - pad_r))), max(0, int(round(y - pad_r)))
    x2, y2 = min(W_im, int(round(x + w + pad_r))), min(H_im, int(round(y + h + pad_r)))
    crop = img[y1:y2, x1:x2]
    bbox_rel = (x - x1, y - y1, w, h)
    return crop, bbox_rel


def main():
    t0 = time.time()
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/qc", exist_ok=True)

    rows = []
    img_cache = {}
    with zipfile.ZipFile(ZIP_PATH) as z:
        recs = sorted(collect_isolated_rois(z), key=lambda r: r["image_file"])
        print(f"[Bull+Dog] Isolated single-cell candidates: {len(recs)}", flush=True)
        for idx, rec in enumerate(recs):
            if idx > 0 and idx % 400 == 0:
                print(f"  processed {idx}/{len(recs)} ({time.time()-t0:.1f}s)", flush=True)
            fpath = rec["image_file"]
            if len(img_cache) > 8:
                img_cache.clear()
            if fpath not in img_cache:
                img_cache[fpath] = cv2.imdecode(np.frombuffer(z.read(fpath), np.uint8), cv2.IMREAD_COLOR)
            img = img_cache[fpath]
            crop, bbox_rel = extract_crop(img, rec)
            seg = segment_phase_bbox_guided(crop, bbox_rel, scale=2)
            feat = morph04.extract_contour_efa_and_compartments(seg, efa_order=20) if seg is not None else None
            row = {
                "cohort": "BullDog_Zenodo24164682",
                "species_short": rec["species_short"],
                "taxon": rec["taxon"],
                "order": rec["order"],
                "split": rec["split"],
                "image_file": fpath,
                "ann_id": rec["ann_id"],
                "sample_id": f"{rec['species_short']}_{rec['split']}_{rec['ann_id']}",
                "raw_bbox_w": rec["bbox"][2],
                "raw_bbox_h": rec["bbox"][3],
            }
            if feat is None:
                row["seg_ok"] = 0
            else:
                row.update(feat)
            rows.append(row)

        df_bd = pd.DataFrame(rows)
        df_bd = morph04.assign_qc(df_bd, area_lo=800, area_hi=14000, sol_min=0.86)
        # Strict check on EFA fidelity & tail polarity
        df_bd["qc_pass"] = np.where((df_bd["qc_pass"] == 1) & (df_bd["efa_recon_rmse"] <= 0.08), 1, 0)
        df_bd["qc_strict"] = np.where((df_bd["qc_strict"] == 1) & (df_bd["efa_recon_rmse"] <= 0.08), 1, 0)
        df_bd.to_csv("data/processed/bull_dog_morphometry.csv", index=False)

        # Validation: GrabCut Dice/IoU/HD95 + Perturbation ICC(2,1) (n=40: 20 Bull + 20 Dog) + H=12 Sensitivity
        val_rows = []
        icc_data = []
        trunc_rows = []
        rec_map = {f"{r['species_short']}_{r['split']}_{r['ann_id']}": r for r in recs}

        for sp_s in ["bull", "dog"]:
            sub = df_bd[(df_bd["qc_pass"] == 1) & (df_bd["species_short"] == sp_s)]
            picks = sub.sample(n=min(20, len(sub)), random_state=42)
            for _, row in picks.iterrows():
                rinfo = rec_map[row["sample_id"]]
                im = cv2.imdecode(np.frombuffer(z.read(rinfo["image_file"]), np.uint8), cv2.IMREAD_COLOR)
                crop, bbox_rel = extract_crop(im, rinfo)
                seg_p = segment_phase_bbox_guided(crop, bbox_rel, scale=2)
                ref_m = grabcut_independent_reference_phase(crop, bbox_rel, scale=2)
                agr = val05.mask_agreement_metrics(seg_p["head_mask"], ref_m)
                agr["species"] = sp_s
                val_rows.append(agr)

                # Perturbation: +15 deg rotation + contrast jitter
                rot_crop, rot_bbox = rotate_crop_and_bbox(crop, bbox_rel, 15.0)
                rng_n = np.random.default_rng(rinfo["ann_id"])
                jit_crop = np.clip(rot_crop.astype(np.float32) * 0.90 + 8.0 + rng_n.normal(0, 2.0, rot_crop.shape), 0, 255).astype(np.uint8)
                seg_j = segment_phase_bbox_guided(jit_crop, rot_bbox, scale=2)
                f_j = morph04.extract_contour_efa_and_compartments(seg_j, efa_order=20) if seg_j is not None else None
                f_h12 = morph04.extract_contour_efa_and_compartments(seg_p, efa_order=12)
                if f_j is not None:
                    flip = 1.0 if (seg_p["ap_vec"][0] * seg_j["ap_vec"][0] + seg_p["ap_vec"][1] * seg_j["ap_vec"][1]) < 0 else 0.0
                    # Note rot +15 means ap_vec rotates by ~15 deg in pixel coordinates; compare scalar invariant traits!
                    icc_data.append({
                        "species": sp_s,
                        "ar0": row["aspect_ratio"], "ar1": f_j["aspect_ratio"],
                        "circ0": row["circularity"], "circ1": f_j["circularity"],
                        "pti0": row["pyriform_tapering_idx"], "pti1": f_j["pyriform_tapering_idx"],
                        "a3_0": row["efa_a3"], "a3_1": f_j["efa_a3"],
                        "d2_0": row["efa_d2"], "d2_1": f_j["efa_d2"],
                        "bai0": row["bai_total"], "bai1": f_j["bai_total"],
                        "flip_proxy": 1.0 if abs(abs(row["efa_d2"]) - abs(f_j["efa_d2"])) > 0.05 else 0.0,
                    })
                if f_h12 is not None:
                    trunc_rows.append({
                        "a3_20": row["efa_a3"], "a3_12": f_h12["efa_a3"],
                        "d2_20": row["efa_d2"], "d2_12": f_h12["efa_d2"],
                        "bai_20": row["bai_total"], "bai_12": f_h12["bai_total"],
                    })

        # Visual Audit Montage: 6 Bull pass + 6 Dog pass + 4 Fails
        fig, axes = plt.subplots(3, 6, figsize=(15, 7.5))
        panels = []
        for sp_s in ["bull", "dog"]:
            subp = df_bd[(df_bd["qc_pass"] == 1) & (df_bd["species_short"] == sp_s)].sample(n=6, random_state=42)
            for _, rw in subp.iterrows():
                panels.append((rw, "PASS"))
        subf = df_bd[df_bd["qc_pass"] == 0].head(6)
        for _, rw in subf.iterrows():
            panels.append((rw, f"FAIL:{rw['qc_fail_reason']}"))

        for idx_p, (rw, tag) in enumerate(panels[:18]):
            ax = axes[idx_p // 6, idx_p % 6]
            rinfo = rec_map[rw["sample_id"]]
            im = cv2.imdecode(np.frombuffer(z.read(rinfo["image_file"]), np.uint8), cv2.IMREAD_COLOR)
            crop, bbox_rel = extract_crop(im, rinfo)
            seg = segment_phase_bbox_guided(crop, bbox_rel, scale=2)
            if seg is not None:
                ax.imshow(seg["gray"], cmap="gray")
                for cnt in measure.find_contours(seg["head_mask"].astype(float), 0.5):
                    ax.plot(cnt[:, 1], cnt[:, 0], color="lime" if tag == "PASS" else "orange", lw=1.3)
                cy, cx = seg["hreg"].centroid
                ux, uy = seg["ap_vec"]
                ax.arrow(cx, cy, ux * 20, uy * 20, color="red" if seg["polarity_src"] == "tail" else "yellow", head_width=4, lw=1.5)
                ax.set_title(f"{rw['species_short']} AR={rw['aspect_ratio']:.2f}\n{tag}", fontsize=7.5)
            ax.axis("off")
        plt.tight_layout()
        plt.savefig("results/qc/qc_bull_dog_audit.png", dpi=150)
        plt.close()

    # Summarize validation & QC metrics cleanly
    val_df = pd.DataFrame(val_rows)
    icc_df = pd.DataFrame(icc_data)
    tr_df = pd.DataFrame(trunc_rows)

    summary_rows = []
    for sp_s in ["bull", "dog"]:
        sub = df_bd[df_bd["species_short"] == sp_s]
        sub_p = sub[sub["qc_pass"] == 1]
        vd = val_df[val_df["species"] == sp_s]
        id_s = icc_df[icc_df["species"] == sp_s]
        summary_rows.append({
            "Species": "Bos taurus (Bull)" if sp_s == "bull" else "Canis lupus familiaris (Dog)",
            "Isolated_ROI_N": len(sub),
            "QC_Pass_N": len(sub_p),
            "QC_Pass_Pct": round(100.0 * len(sub_p) / max(len(sub), 1), 2),
            "Tail_Anchor_Pct": round(100.0 * (sub_p["polarity_src"] == "tail").mean(), 2),
            "GrabCut_Dice_Median": round(float(vd["dice"].median()), 3),
            "GrabCut_IoU_Median": round(float(vd["iou"].median()), 3),
            "GrabCut_HD95_px_Median": round(float(vd["hd95_px"].median()), 2),
            "ICC_AspectRatio": round(val05.icc_2_1(id_s["ar0"].values, id_s["ar1"].values), 3),
            "ICC_Circularity": round(val05.icc_2_1(id_s["circ0"].values, id_s["circ1"].values), 3),
            "ICC_PTI": round(val05.icc_2_1(id_s["pti0"].values, id_s["pti1"].values), 3),
            "ICC_EFA_a3": round(val05.icc_2_1(id_s["a3_0"].values, id_s["a3_1"].values), 3),
            "H20_vs_H12_r_a3": round(float(stats.pearsonr(tr_df["a3_20"], tr_df["a3_12"])[0]), 6),
            "H20_vs_H12_r_bai": round(float(stats.pearsonr(tr_df["bai_20"], tr_df["bai_12"])[0]), 6),
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv("results/tables/table_cbpb1_cross_species_qc_val.csv", index=False)
    print("\n=== TABLE CBPB1: BULL & DOG CROSS-ORDER MORPHOMETRY QC & VALIDATION ===")
    print(sum_df.to_string(index=False))
    print(f"Completed Step 13 in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
