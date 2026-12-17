"""
Multi-Cohort Quantitative Sperm Morphometry Extraction Pipeline (Pillar A)
Cohorts: HuSHeM (n=216, stained RGB), MHSMA (n=1,540, oblique phase grayscale), SMIDS (n=2,026, stained RGB)
Extracts:
  - Segmented sperm head masks excluding tail/midpiece and adjacent debris
  - Deterministic posterior-to-anterior (+u) polarity alignment (tail vector + stain/phase fallback verification)
  - Scale-normalized, AP-aligned, anterior-apex phase-locked Elliptic Fourier Descriptors (H=20)
  - Bilateral symmetry (a_n, d_n) vs antisymmetric/chiral asymmetry (b_n, c_n) harmonic decomposition
  - Longitudinal AP width profile, pyriform tapering index, neck-base asymmetry, & midline curvature
  - Sub-compartmental interior densitometry (anterior acrosome vs equatorial vs posterior nucleus) & top-hat vacuole crater metrics
  - Auditable QC flags (qc_pass, qc_strict, qc_fail_reason) across all 3,782 images
"""
import glob
import os
import time
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
import pyefd
from scipy import ndimage
from skimage import filters, measure, morphology, segmentation

DISK_CACHE = {r: morphology.disk(r).astype(np.uint8) for r in range(1, 12)}


def _fast_scharr_mag(img_f32: np.ndarray) -> np.ndarray:
    gx = cv2.Scharr(img_f32, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(img_f32, cv2.CV_32F, 0, 1) / 16.0
    return np.hypot(gx, gy)


def segment_rgb_cohort(img_bgr: np.ndarray):
    """Segment isolated sperm head + tail polarity in stained brightfield RGB images (HuSHeM, SMIDS)."""
    h_img, w_img = img_bgr.shape[:2]
    cy_img, cx_img = h_img / 2.0, w_img / 2.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gf = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.6)
    border = np.concatenate([gf[:8, :].ravel(), gf[-8:, :].ravel(), gf[:, :8].ravel(), gf[:, -8:].ravel()])
    bg_g = float(np.median(border))
    mad_g = max(float(np.median(np.abs(border - bg_g)) * 1.4826), 2.0)

    b, g, r = (
        img_bgr[:, :, 0].astype(np.float32),
        img_bgr[:, :, 1].astype(np.float32),
        img_bgr[:, :, 2].astype(np.float32),
    )
    score = 255.0 - (0.5 * g + 0.3 * r + 0.2 * b)
    blur = cv2.GaussianBlur(score, (3, 3), 0.8)
    thr = filters.threshold_otsu(blur)
    fg = (blur > thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, DISK_CACHE[2])
    fg = ndimage.binary_fill_holes(fg > 0)

    lbl = measure.label(fg)
    if lbl.max() == 0:
        return None
    props = measure.regionprops(lbl)
    large_comps = [p for p in props if p.area >= 180 and p.axis_minor_length >= 7.0]
    main_reg = max(
        large_comps if large_comps else props,
        key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - cx_img, p.centroid[0] - cy_img) / 20.0),
    )
    cell_mask = lbl == main_reg.label
    dist = ndimage.distance_transform_edt(cell_mask)
    max_r = float(dist.max())
    if max_r < 5.0:
        return None

    open_r = max(3, min(10, int(round(0.38 * max_r))))
    opened = cv2.morphologyEx(cell_mask.astype(np.uint8), cv2.MORPH_OPEN, DISK_CACHE[open_r]) > 0
    ol = measure.label(opened)
    if ol.max() == 0:
        return None
    hreg0 = max(measure.regionprops(ol), key=lambda p: p.area)
    head_mask = ol == hreg0.label
    restored = (cv2.dilate(head_mask.astype(np.uint8), DISK_CACHE[1]) > 0) & cell_mask
    head_mask = cv2.morphologyEx(restored.astype(np.uint8), cv2.MORPH_CLOSE, DISK_CACHE[2]) > 0
    head_mask = ndimage.binary_fill_holes(head_mask)
    hl = measure.label(head_mask)
    if hl.max() == 0:
        return None
    hreg = max(measure.regionprops(hl), key=lambda p: p.area)
    head_mask = hl == hreg.label

    touches_border = bool(
        np.any(head_mask[0, :]) or np.any(head_mask[-1, :]) or
        np.any(head_mask[:, 0]) or np.any(head_mask[:, -1])
    )
    other_cell = len([
        p for p in props
        if p.label != main_reg.label and p.area >= 220 and p.axis_minor_length >= 8.0 and p.solidity >= 0.72
    ])

    cy, cx = hreg.centroid
    ux, uy = float(np.sin(hreg.orientation)), float(np.cos(hreg.orientation))

    dist_out = ndimage.distance_transform_edt(~head_mask)
    ring = (dist_out > 3.0) & (dist_out <= 28.0)
    near_head = dist_out <= 8.5
    tail_cand = ((bg_g - gf) > max(6.0, 2.2 * mad_g)) & ring
    tl = measure.label(tail_cand)
    tail_clean = np.zeros_like(tail_cand)
    for p in measure.regionprops(tl):
        if p.area >= 6:
            c = tl == p.label
            if np.any(c & near_head):
                tail_clean |= c

    tail_ok = False
    tail_ux, tail_uy = ux, uy
    if tail_clean.sum() >= 8:
        pts = np.argwhere(tail_clean)
        dists_p = dist_out[pts[:, 0], pts[:, 1]]
        w = np.clip(dists_p / 10.0, 0.5, 2.5)
        ty = np.sum(pts[:, 0] * w) / np.sum(w)
        tx = np.sum(pts[:, 1] * w) / np.sum(w)
        vx, vy = tx - cx, ty - cy
        if np.hypot(vx, vy) > 4.0:
            if tail_ux * vx + tail_uy * vy > 0:
                tail_ux, tail_uy = -tail_ux, -tail_uy
            tail_ok = True

    ys, xs = np.nonzero(head_mask)
    proj = (xs - cx) * ux + (ys - cy) * uy
    vals = gf[ys, xs]
    stain_ux, stain_uy = ux, uy
    if np.any(proj > 0) and np.any(proj < 0):
        if np.mean(vals[proj > 0]) < np.mean(vals[proj < 0]):
            stain_ux, stain_uy = -ux, -uy

    if tail_ok:
        ap_ux, ap_uy = tail_ux, tail_uy
        pol_src = "tail"
        pol_agree = 1.0 if (tail_ux * stain_ux + tail_uy * stain_uy) > 0 else 0.0
    else:
        ap_ux, ap_uy = stain_ux, stain_uy
        pol_src = "stain_pole"
        pol_agree = np.nan

    return {
        "head_mask": head_mask,
        "hreg": hreg,
        "gray": gray,
        "gf": gf,
        "img_bgr": img_bgr,
        "bg": bg_g,
        "mad": mad_g,
        "ap_vec": (ap_ux, ap_uy),
        "polarity_src": pol_src,
        "tail_vs_int_agree": pol_agree,
        "touches_border": int(touches_border),
        "other_cell": int(other_cell),
    }


def segment_mhsma_v8(gray: np.ndarray):
    """Segment sperm head + tail polarity in oblique phase MHSMA grayscale images."""
    h_img, w_img = gray.shape[:2]
    cy_img, cx_img = h_img / 2.0, w_img / 2.0
    gf = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.7)
    border = np.concatenate([gf[:10, :].ravel(), gf[-10:, :].ravel(), gf[:, :10].ravel(), gf[:, -10:].ravel()])
    bg = float(np.median(border))
    mad = max(float(np.median(np.abs(border - bg)) * 1.4826), 2.0)

    grad = _fast_scharr_mag(gf)
    bgrad = np.concatenate([grad[:10, :].ravel(), grad[-10:, :].ravel(), grad[:, :10].ravel(), grad[:, -10:].ravel()])
    g_med = float(np.median(bgrad))
    g_mad = max(float(np.median(np.abs(bgrad - g_med)) * 1.4826), 1.0)

    fg_grad = grad > (g_med + 3.0 * g_mad)
    fg_dark = (bg - gf) > max(8.0, 2.4 * mad)
    fg_bright = (gf - bg) > max(7.2, 2.2 * mad)

    fg = (fg_grad | fg_dark | fg_bright).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, DISK_CACHE[3])
    fg = ndimage.binary_fill_holes(fg > 0)

    lbl0 = measure.label(fg)
    if lbl0.max() == 0:
        return None
    props0 = measure.regionprops(lbl0)
    large = [p for p in props0 if p.area >= 140]
    main_reg = max(
        large if large else props0,
        key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - cx_img, p.centroid[0] - cy_img) / 14.0),
    )
    cell_mask = lbl0 == main_reg.label

    dist = ndimage.distance_transform_edt(cell_mask)
    max_r = float(dist.max())
    if max_r < 4.5:
        return None

    open_r = max(5, min(8, int(round(0.48 * max_r))))
    opened = cv2.morphologyEx(cell_mask.astype(np.uint8), cv2.MORPH_OPEN, DISK_CACHE[open_r]) > 0
    ol = measure.label(opened)
    if ol.max() == 0:
        opened = cv2.morphologyEx(cell_mask.astype(np.uint8), cv2.MORPH_OPEN, DISK_CACHE[4]) > 0
        ol = measure.label(opened)
        if ol.max() == 0:
            return None
    op_props = measure.regionprops(ol)
    h_approx_reg = max(
        op_props,
        key=lambda p: p.area / (1.0 + np.hypot(p.centroid[1] - cx_img, p.centroid[0] - cy_img) / 12.0),
    )
    approx_head = ol == h_approx_reg.label

    dist_h = ndimage.distance_transform_edt(approx_head)
    head_core = dist_h >= max(2.4, 0.34 * float(dist_h.max()))
    if not np.any(head_core):
        head_core = approx_head

    dist_out_app = ndimage.distance_transform_edt(~approx_head)
    tail_seed = (
        (cell_mask & (dist_out_app > 2.2) & ((bg - gf) > max(3.0, 1.0 * mad)))
        | (cell_mask & (dist_out_app > 3.2) & (dist <= 3.9))
    )
    sure_bg = ndimage.distance_transform_edt(~cell_mask) > 1.0

    markers = np.zeros_like(gray, dtype=np.int32)
    markers[sure_bg] = 1
    markers[head_core] = 2
    if tail_seed.sum() >= 5:
        markers[tail_seed] = 3

    grad_smooth = cv2.GaussianBlur(grad, (3, 3), 0.5)
    ws = segmentation.watershed(grad_smooth, markers=markers)
    head_mask = ws == 2
    head_mask = ndimage.binary_fill_holes(head_mask)
    head_mask = cv2.morphologyEx(head_mask.astype(np.uint8), cv2.MORPH_OPEN, DISK_CACHE[4]) > 0
    head_mask = cv2.morphologyEx(head_mask.astype(np.uint8), cv2.MORPH_CLOSE, DISK_CACHE[2]) > 0
    head_mask = ndimage.binary_fill_holes(head_mask)

    hl = measure.label(head_mask)
    if hl.max() == 0:
        return None
    hreg = max(measure.regionprops(hl), key=lambda p: p.area)
    head_mask = hl == hreg.label

    touches_border = bool(
        np.any(head_mask[0, :]) or np.any(head_mask[-1, :]) or
        np.any(head_mask[:, 0]) or np.any(head_mask[:, -1])
    )
    other_cell = len([
        p for p in props0
        if p.label != main_reg.label and p.area >= 220 and p.axis_minor_length >= 8.0 and p.solidity >= 0.70
    ])

    cy, cx = hreg.centroid
    ux, uy = float(np.sin(hreg.orientation)), float(np.cos(hreg.orientation))

    dist_out_h = ndimage.distance_transform_edt(~head_mask)
    ring = (dist_out_h > 3.0) & (dist_out_h <= 32.0)
    near_head = dist_out_h <= 8.5

    tail_cand = (((bg - gf) > max(5.0, 1.9 * mad)) & ring) | (tail_seed & ring)
    tl = measure.label(tail_cand)
    tail_clean = np.zeros_like(tail_cand)
    for p in measure.regionprops(tl):
        if p.area >= 6:
            c = tl == p.label
            if np.any(c & near_head):
                tail_clean |= c

    tail_ok = False
    tail_ux, tail_uy = ux, uy
    if tail_clean.sum() >= 8:
        pts = np.argwhere(tail_clean)
        dists_p = dist_out_h[pts[:, 0], pts[:, 1]]
        w = np.clip(dists_p / 10.0, 0.5, 2.5)
        ty = np.sum(pts[:, 0] * w) / np.sum(w)
        tx = np.sum(pts[:, 1] * w) / np.sum(w)
        vx, vy = tx - cx, ty - cy
        if np.hypot(vx, vy) > 4.0:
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
        "other_cell": int(other_cell),
    }


def extract_contour_efa_and_compartments(seg_out: dict, efa_order: int = 20) -> dict:
    """Compute AP-aligned EFA harmonics, symmetry decomposition, tapering profile, and compartmental textures."""
    hm = seg_out["head_mask"]
    hreg = seg_out["hreg"]
    gray = seg_out["gray"]
    gf = seg_out["gf"]
    bg = seg_out["bg"]
    mad = seg_out["mad"]
    ux, uy = seg_out["ap_vec"]
    vx_ort, vy_ort = -uy, ux  # +v orthogonal CCW from +u (anterior apex)

    cy, cx = hreg.centroid
    area_px = float(hreg.area)
    perim_px = float(hreg.perimeter)
    major_px = float(hreg.axis_major_length)
    minor_px = float(hreg.axis_minor_length)
    aspect_ratio = major_px / max(minor_px, 1e-6)
    circularity = (4.0 * np.pi * area_px) / max(perim_px ** 2, 1e-6)
    solidity = float(hreg.solidity)
    eccentricity = float(hreg.eccentricity)
    equiv_diam = float(hreg.equivalent_diameter_area)

    # Extract closed outer contour and project to scale-normalized AP coordinates (u, v)
    contours = measure.find_contours(hm.astype(float), 0.5)
    if not contours:
        return None
    main_c = max(contours, key=len)  # (N, 2) in (row=y, col=x)
    if len(main_c) < 12:
        return None

    dx = main_c[:, 1] - cx
    dy = main_c[:, 0] - cy
    u_px = dx * ux + dy * uy
    v_px = dx * vx_ort + dy * vy_ort
    pts_uv = np.column_stack([u_px, v_px])

    # Enforce CCW orientation via signed shoelace area
    area2 = np.sum(pts_uv[:, 0] * np.roll(pts_uv[:, 1], -1) - np.roll(pts_uv[:, 0], -1) * pts_uv[:, 1])
    if area2 < 0:
        pts_uv = pts_uv[::-1].copy()
        area2 = -area2
    r_eq = np.sqrt(max(0.5 * area2, 1.0) / np.pi)
    pts_norm = pts_uv / r_eq

    coeffs_raw = pyefd.elliptic_fourier_descriptors(pts_norm, order=efa_order, normalize=False)
    # Phase lock t=0 strictly to the anterior +u peak of harmonic 1 (so a1 > 0, b1 == 0)
    theta0 = np.arctan2(coeffs_raw[0, 1], coeffs_raw[0, 0])
    coeffs = np.zeros_like(coeffs_raw)
    for k in range(efa_order):
        n = k + 1
        ct, st = np.cos(n * theta0), np.sin(n * theta0)
        a, b, c, d = coeffs_raw[k]
        coeffs[k, 0] = a * ct + b * st
        coeffs[k, 1] = -a * st + b * ct
        coeffs[k, 2] = c * ct + d * st
        coeffs[k, 3] = -c * st + d * ct

    # Evaluate contour reconstruction error in normalized units (nearest-point RMSE)
    dc_uv = pyefd.calculate_dc_coefficients(pts_norm)
    recon = pyefd.reconstruct_contour(coeffs, locus=dc_uv, num_points=min(300, max(120, len(pts_norm) * 2)))
    d2 = np.sum((pts_norm[:, None, :] - recon[None, :, :]) ** 2, axis=2)
    efa_recon_rmse = float(np.sqrt(np.mean(np.min(d2, axis=1))))

    # Symmetry vs Antisymmetry harmonic energy decomposition
    sym_e = coeffs[:, 0] ** 2 + coeffs[:, 3] ** 2
    asym_e = coeffs[:, 1] ** 2 + coeffs[:, 2] ** 2
    tot_e = float(np.sum(sym_e + asym_e))
    tot_high_e = float(np.sum(sym_e[1:] + asym_e[1:]))

    bai_total = float(np.sqrt(np.sum(asym_e) / max(tot_e, 1e-12)))
    bai_high = float(np.sqrt(np.sum(asym_e[1:]) / max(tot_high_e, 1e-12)))
    bai_low_n1_3 = float(np.sqrt(np.sum(asym_e[:3]) / max(tot_e, 1e-12)))
    bai_mid_n4_12 = float(np.sqrt(np.sum(asym_e[3:12]) / max(tot_e, 1e-12)))
    sym_shape_energy_n2_6 = float(np.sum(sym_e[1:6]) / max(tot_e, 1e-12))
    asym_shape_energy_n2_6 = float(np.sum(asym_e[1:6]) / max(tot_e, 1e-12))

    # Interior pixel-level AP coordinate & longitudinal chord profile
    ys, xs = np.nonzero(hm)
    pu = (xs - cx) * ux + (ys - cy) * uy
    pv = (xs - cx) * vx_ort + (ys - cy) * vy_ort
    u_min, u_max = float(np.min(pu)), float(np.max(pu))
    ap_len = max(u_max - u_min, 1e-6)
    u_mid = 0.5 * (u_min + u_max)
    s_coord = 2.0 * (pu - u_mid) / ap_len  # -1 = posterior tail base, +1 = anterior apex

    # Measure chord width & lateral midline offset along 9 normalized axial stations
    stations = [-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8]
    widths = {}
    midlines = {}
    for st_val in stations:
        band = np.abs(s_coord - st_val) <= 0.12
        if np.any(band):
            v_band = pv[band]
            widths[st_val] = float(np.max(v_band) - np.min(v_band) + 1.0)
            midlines[st_val] = float(0.5 * (np.max(v_band) + np.min(v_band)))
        else:
            widths[st_val] = 0.0
            midlines[st_val] = 0.0

    # Continuous station widths (dense scan across -0.9..+0.9 to locate max-width anatomical plane)
    dense_s = np.linspace(-0.85, 0.85, 35)
    dense_w = []
    for ds in dense_s:
        bmask = np.abs(s_coord - ds) <= 0.08
        dense_w.append(float(np.max(pv[bmask]) - np.min(pv[bmask]) + 1.0) if np.any(bmask) else 0.0)
    dense_w = np.array(dense_w)
    max_w_val = max(float(np.max(dense_w)), 1e-6)
    s_at_max_width = float(dense_s[int(np.argmax(dense_w))])

    w_mid = max(widths[0.0], 1e-6)
    ant_width_ratio = widths[0.6] / max_w_val
    post_width_ratio = widths[-0.6] / max_w_val
    # Positive = wider anteriorly & narrower neck (pyriform), Negative = narrow anterior & broad posterior (tapered/cone)
    pyriform_tapering_idx = float(np.log2((widths[0.4] + widths[0.6] + 1.0) / (widths[-0.4] + widths[-0.6] + 1.0)))
    anterior_area_frac = float(np.mean(s_coord > 0.0))
    anterior_centroid_shift = float(np.mean(s_coord))  # >0 = anterior mass bulk, <0 = posterior mass bulk

    # Anatomical lateral midline curvature / neck-base offset (normalized by max width)
    mid_vals = np.array([midlines[k] for k in [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]]) / max_w_val
    midline_dev_rms = float(np.sqrt(np.mean(mid_vals ** 2)))
    basal_neck_offset_norm = float(abs(midlines[-0.8]) / max_w_val)
    anterior_lateral_skew = float(abs(midlines[0.6] - midlines[-0.6]) / max_w_val)

    # Sub-compartmental densitometry & interior vacuole crater metrics (eroded interior avoids outer membrane halo)
    dist_in = ndimage.distance_transform_edt(hm)
    interior = dist_in >= 2.0
    if int(interior.sum()) < 40:
        interior = dist_in >= 1.0

    # Background-normalized intensity image
    z_img = (gf - bg) / max(mad, 1.0)
    raw_f = gray.astype(np.float32)

    # White top-hat (bright crater/vacuole spots) & black top-hat (dark condensations)
    wth = cv2.morphologyEx(gf, cv2.MORPH_TOPHAT, DISK_CACHE[3])
    bth = cv2.morphologyEx(gf, cv2.MORPH_BLACKHAT, DISK_CACHE[3])

    int_vals = gf[interior]
    int_z = z_img[interior]
    int_raw = raw_f[interior]
    int_med = float(np.median(int_vals))
    int_mad = max(float(np.median(np.abs(int_vals - int_med)) * 1.4826), 1.5)

    int_mean_raw = float(np.mean(int_raw))
    int_std_raw = float(np.std(int_raw))
    int_cv = int_std_raw / max(int_mean_raw, 1e-6)
    int_iqr_z = float((np.percentile(int_vals, 75) - np.percentile(int_vals, 25)) / max(mad, 1.0))

    # Shannon entropy inside interior (32 bins across 0..256)
    hist, _ = np.histogram(int_raw, bins=32, range=(0, 256))
    probs = hist[hist > 0] / float(hist.sum())
    int_entropy = float(-np.sum(probs * np.log2(probs)))

    # Interior textural sharpness (Laplacian energy)
    lap = cv2.Laplacian(gf, cv2.CV_32F, ksize=3)
    int_lap_rms = float(np.sqrt(np.mean(lap[interior] ** 2))) / max(mad, 1.0)

    # Vacuole crater metrics inside interior + nuclear/anterior zones
    vac_bright_frac = float(np.mean((int_vals - int_med) > max(8.0, 2.2 * int_mad)))
    vac_dark_frac = float(np.mean((int_med - int_vals) > max(8.0, 2.2 * int_mad)))
    wth_int = wth[interior]
    bth_int = bth[interior]
    vac_tophat_frac = float(np.mean(wth_int > max(6.0, 2.0 * mad)))
    vac_tophat_p95_z = float(np.percentile(wth_int, 95) / max(mad, 1.0))
    bth_tophat_p95_z = float(np.percentile(bth_int, 95) / max(mad, 1.0))

    # Anterior acrosomal zone (s > +0.15) vs Equatorial (-0.15..+0.15) vs Posterior chromatin (s < -0.15) inside interior
    iy, ix = np.nonzero(interior)
    i_s = 2.0 * (((ix - cx) * ux + (iy - cy) * uy) - u_mid) / ap_len
    ant_m = i_s > 0.15
    post_m = i_s < -0.15
    eq_m = np.abs(i_s) <= 0.15

    # Fallback if eroded interior is small in a zone
    if not np.any(ant_m):
        ant_m = i_s >= 0.0
    if not np.any(post_m):
        post_m = i_s < 0.0
    if not np.any(eq_m):
        eq_m = np.abs(i_s) <= 0.35

    ant_z_vals = z_img[iy[ant_m], ix[ant_m]]
    post_z_vals = z_img[iy[post_m], ix[post_m]]
    eq_z_vals = z_img[iy[eq_m], ix[eq_m]]
    ant_raw_vals = raw_f[iy[ant_m], ix[ant_m]]
    post_raw_vals = raw_f[iy[post_m], ix[post_m]]

    ant_mean_z = float(np.mean(ant_z_vals))
    post_mean_z = float(np.mean(post_z_vals))
    eq_mean_z = float(np.mean(eq_z_vals))
    ant_p90_z = float(np.percentile(ant_z_vals, 90))
    post_p10_z = float(np.percentile(post_z_vals, 10))
    ant_post_z_diff = ant_mean_z - post_mean_z
    ant_post_raw_contrast = float(
        (np.mean(ant_raw_vals) - np.mean(post_raw_vals)) / max(np.mean(ant_raw_vals) + np.mean(post_raw_vals), 1e-6)
    )
    ant_wth_p95_z = float(np.percentile(wth[iy[ant_m], ix[ant_m]], 95) / max(mad, 1.0))
    post_wth_p95_z = float(np.percentile(wth[iy[post_m], ix[post_m]], 95) / max(mad, 1.0))

    # Chromatic stain contrast (Red vs Blue channel differential) for brightfield RGB stains
    stain_ant_rb = np.nan
    stain_post_rb = np.nan
    if seg_out["img_bgr"] is not None:
        bgr = seg_out["img_bgr"].astype(np.float32)
        rb_diff = bgr[:, :, 2] - bgr[:, :, 0]  # R - B
        stain_ant_rb = float(np.mean(rb_diff[iy[ant_m], ix[ant_m]]))
        stain_post_rb = float(np.mean(rb_diff[iy[post_m], ix[post_m]]))

    feat = {
        "seg_ok": 1,
        "area_px": area_px,
        "perimeter_px": perim_px,
        "major_axis_px": major_px,
        "minor_axis_px": minor_px,
        "equiv_diam_px": equiv_diam,
        "aspect_ratio": aspect_ratio,
        "eccentricity": eccentricity,
        "circularity": circularity,
        "solidity": solidity,
        "ap_length_px": ap_len,
        "max_width_px": max_w_val,
        "s_at_max_width": s_at_max_width,
        "ant_width_ratio": ant_width_ratio,
        "post_width_ratio": post_width_ratio,
        "pyriform_tapering_idx": pyriform_tapering_idx,
        "anterior_area_frac": anterior_area_frac,
        "anterior_centroid_shift": anterior_centroid_shift,
        "midline_dev_rms": midline_dev_rms,
        "basal_neck_offset_norm": basal_neck_offset_norm,
        "anterior_lateral_skew": anterior_lateral_skew,
        "efa_recon_rmse": efa_recon_rmse,
        "bai_total": bai_total,
        "bai_high": bai_high,
        "bai_low_n1_3": bai_low_n1_3,
        "bai_mid_n4_12": bai_mid_n4_12,
        "sym_shape_energy_n2_6": sym_shape_energy_n2_6,
        "asym_shape_energy_n2_6": asym_shape_energy_n2_6,
        "int_mean_raw": int_mean_raw,
        "int_cv": int_cv,
        "int_iqr_z": int_iqr_z,
        "int_entropy": int_entropy,
        "int_lap_rms": int_lap_rms,
        "vac_bright_frac": vac_bright_frac,
        "vac_dark_frac": vac_dark_frac,
        "vac_tophat_frac": vac_tophat_frac,
        "vac_tophat_p95_z": vac_tophat_p95_z,
        "bth_tophat_p95_z": bth_tophat_p95_z,
        "ant_mean_z": ant_mean_z,
        "eq_mean_z": eq_mean_z,
        "post_mean_z": post_mean_z,
        "ant_p90_z": ant_p90_z,
        "post_p10_z": post_p10_z,
        "ant_post_z_diff": ant_post_z_diff,
        "ant_post_raw_contrast": ant_post_raw_contrast,
        "ant_wth_p95_z": ant_wth_p95_z,
        "post_wth_p95_z": post_wth_p95_z,
        "stain_ant_rb": stain_ant_rb,
        "stain_post_rb": stain_post_rb,
        "polarity_src": seg_out["polarity_src"],
        "tail_vs_int_agree": seg_out["tail_vs_int_agree"],
        "touches_border": seg_out["touches_border"],
        "other_cell": seg_out["other_cell"],
    }
    # Store Harmonics 1..10 explicitly (a, b, c, d)
    for k in range(10):
        n = k + 1
        feat[f"efa_a{n}"] = float(coeffs[k, 0])
        feat[f"efa_b{n}"] = float(coeffs[k, 1])
        feat[f"efa_c{n}"] = float(coeffs[k, 2])
        feat[f"efa_d{n}"] = float(coeffs[k, 3])
    return feat


def assign_qc(df: pd.DataFrame, area_lo: float, area_hi: float, sol_min: float) -> pd.DataFrame:
    df = df.copy()
    reasons = []
    qc_pass = []
    qc_strict = []
    for _, r in df.iterrows():
        if r.get("seg_ok", 0) != 1:
            reasons.append("seg_fail")
            qc_pass.append(0)
            qc_strict.append(0)
            continue
        r_list = []
        if r["touches_border"] == 1:
            r_list.append("border_clip")
        if r["other_cell"] > 0:
            r_list.append("multi_cell")
        if not (area_lo <= r["area_px"] <= area_hi):
            r_list.append("area_outlier")
        if r["solidity"] < sol_min:
            r_list.append("low_solidity")
        passed = 1 if len(r_list) == 0 else 0
        strict = 1 if (passed == 1 and r["solidity"] >= 0.88 and r["polarity_src"] == "tail" and r["efa_recon_rmse"] <= 0.15) else 0
        reasons.append("ok" if passed else ";".join(r_list))
        qc_pass.append(passed)
        qc_strict.append(strict)
    df["qc_pass"] = qc_pass
    df["qc_strict"] = qc_strict
    df["qc_fail_reason"] = reasons
    return df


def main():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results/tables", exist_ok=True)
    qc_summary = []

    # 1. HuSHeM (n=216)
    t0 = time.time()
    hushem_rows = []
    h_base = "data/raw/hushem/extracted/HuSHem"
    for cls in ["01_Normal", "02_Tapered", "03_Pyriform", "04_Amorphous"]:
        for p in sorted(glob.glob(f"{h_base}/{cls}/*")):
            img = cv2.imread(p)
            seg = segment_rgb_cohort(img) if img is not None else None
            feat = extract_contour_efa_and_compartments(seg) if seg is not None else None
            row = {"cohort": "HuSHeM", "sample_id": f"{cls}/{os.path.basename(p)}", "file_path": p.replace("\\", "/"), "label_class": cls}
            if feat is None:
                row["seg_ok"] = 0
            else:
                row.update(feat)
            hushem_rows.append(row)
    df_h = assign_qc(pd.DataFrame(hushem_rows), area_lo=350, area_hi=1650, sol_min=0.85)
    df_h.to_csv("data/processed/hushem_morphometry.csv", index=False)
    qc_summary.append({
        "Cohort": "HuSHeM", "Total_N": len(df_h), "Seg_OK_N": int((df_h["seg_ok"] == 1).sum()),
        "QC_Pass_N": int((df_h["qc_pass"] == 1).sum()), "QC_Pass_Pct": round(100.0 * (df_h["qc_pass"] == 1).mean(), 2),
        "QC_Strict_N": int((df_h["qc_strict"] == 1).sum()),
        "Tail_Polarity_Pct": round(100.0 * (df_h[df_h["qc_pass"] == 1]["polarity_src"] == "tail").mean(), 2),
        "Tail_vs_Intensity_Agree_Pct": round(100.0 * df_h[df_h["qc_pass"] == 1]["tail_vs_int_agree"].mean(), 2),
        "Runtime_s": round(time.time() - t0, 2),
    })
    print(f"[HuSHeM] Done n={len(df_h)}, qc_pass={(df_h['qc_pass']==1).sum()} in {time.time()-t0:.2f}s", flush=True)

    # 2. MHSMA (n=1,540 across train/valid/test)
    t1 = time.time()
    m_dir = "data/raw/mhsma/extracted/mhsma-dataset/mhsma"
    mhsma_rows = []
    for split in ["train", "valid", "test"]:
        X = np.load(f"{m_dir}/x_128_{split}.npy")
        ya = np.load(f"{m_dir}/y_acrosome_{split}.npy")
        yh = np.load(f"{m_dir}/y_head_{split}.npy")
        yv = np.load(f"{m_dir}/y_vacuole_{split}.npy")
        yt = np.load(f"{m_dir}/y_tail_{split}.npy")
        for i in range(len(X)):
            seg = segment_mhsma_v8(X[i])
            feat = extract_contour_efa_and_compartments(seg) if seg is not None else None
            row = {
                "cohort": "MHSMA", "split": split, "split_idx": i, "sample_id": f"{split}_{i:04d}",
                "y_acrosome": int(ya[i]), "y_head": int(yh[i]), "y_vacuole": int(yv[i]), "y_tail": int(yt[i]),
                "profile_code": f"A{int(ya[i])}H{int(yh[i])}V{int(yv[i])}T{int(yt[i])}",
            }
            if feat is None:
                row["seg_ok"] = 0
            else:
                row.update(feat)
            mhsma_rows.append(row)
    df_m = assign_qc(pd.DataFrame(mhsma_rows), area_lo=350, area_hi=1700, sol_min=0.86)
    df_m.to_csv("data/processed/mhsma_morphometry.csv", index=False)
    qc_summary.append({
        "Cohort": "MHSMA", "Total_N": len(df_m), "Seg_OK_N": int((df_m["seg_ok"] == 1).sum()),
        "QC_Pass_N": int((df_m["qc_pass"] == 1).sum()), "QC_Pass_Pct": round(100.0 * (df_m["qc_pass"] == 1).mean(), 2),
        "QC_Strict_N": int((df_m["qc_strict"] == 1).sum()),
        "Tail_Polarity_Pct": round(100.0 * (df_m[df_m["qc_pass"] == 1]["polarity_src"] == "tail").mean(), 2),
        "Tail_vs_Intensity_Agree_Pct": round(100.0 * df_m[df_m["qc_pass"] == 1]["tail_vs_int_agree"].mean(), 2),
        "Runtime_s": round(time.time() - t1, 2),
    })
    print(f"[MHSMA] Done n={len(df_m)}, qc_pass={(df_m['qc_pass']==1).sum()} in {time.time()-t1:.2f}s", flush=True)

    # 3. SMIDS (n=2,026: Normal_Sperm + Abnormal_Sperm)
    t2 = time.time()
    smids_rows = []
    s_base = "data/raw/smids/extracted/SMIDS"
    for cls in ["Normal_Sperm", "Abnormal_Sperm"]:
        for p in sorted(glob.glob(f"{s_base}/{cls}/*")):
            img = cv2.imread(p)
            seg = segment_rgb_cohort(img) if img is not None else None
            feat = extract_contour_efa_and_compartments(seg) if seg is not None else None
            row = {"cohort": "SMIDS", "sample_id": f"{cls}/{os.path.basename(p)}", "file_path": p.replace("\\", "/"), "label_class": cls}
            if feat is None:
                row["seg_ok"] = 0
            else:
                row.update(feat)
            smids_rows.append(row)
    df_s = assign_qc(pd.DataFrame(smids_rows), area_lo=450, area_hi=2800, sol_min=0.85)
    df_s.to_csv("data/processed/smids_morphometry.csv", index=False)
    qc_summary.append({
        "Cohort": "SMIDS", "Total_N": len(df_s), "Seg_OK_N": int((df_s["seg_ok"] == 1).sum()),
        "QC_Pass_N": int((df_s["qc_pass"] == 1).sum()), "QC_Pass_Pct": round(100.0 * (df_s["qc_pass"] == 1).mean(), 2),
        "QC_Strict_N": int((df_s["qc_strict"] == 1).sum()),
        "Tail_Polarity_Pct": round(100.0 * (df_s[df_s["qc_pass"] == 1]["polarity_src"] == "tail").mean(), 2),
        "Tail_vs_Intensity_Agree_Pct": round(100.0 * df_s[df_s["qc_pass"] == 1]["tail_vs_int_agree"].mean(), 2),
        "Runtime_s": round(time.time() - t2, 2),
    })
    print(f"[SMIDS] Done n={len(df_s)}, qc_pass={(df_s['qc_pass']==1).sum()} in {time.time()-t2:.2f}s", flush=True)

    df_qc_tab = pd.DataFrame(qc_summary)
    df_qc_tab.to_csv("results/tables/table1_cohort_qc_summary.csv", index=False)
    print("\n=== TABLE 1: COHORT QC SUMMARY ===")
    print(df_qc_tab.to_string(index=False))


if __name__ == "__main__":
    main()
