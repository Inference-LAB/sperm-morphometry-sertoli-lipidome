import glob
import os
import subprocess
import zipfile
import cv2
import numpy as np
import pandas as pd

# 1. Extract archives cleanly
os.makedirs("data/raw/mhsma/extracted", exist_ok=True)
os.makedirs("data/raw/hushem/extracted", exist_ok=True)
os.makedirs("data/raw/smids/extracted", exist_ok=True)

if not os.listdir("data/raw/mhsma/extracted"):
    with zipfile.ZipFile("data/raw/mhsma/mhsma-dataset.zip", "r") as z:
        z.extractall("data/raw/mhsma/extracted")
if not os.listdir("data/raw/smids/extracted"):
    with zipfile.ZipFile("data/raw/smids/SMIDS.zip", "r") as z:
        z.extractall("data/raw/smids/extracted")
if not os.listdir("data/raw/hushem/extracted"):
    subprocess.run(["tar", "-xf", "data/raw/hushem/HuSHem.rar", "-C", "data/raw/hushem/extracted"], check=True)

print("=== 1. VISEM-Tracking Sample Frame & BBox Pixel Dimensions ===")
for img_p in sorted(glob.glob("data/raw/visem_sample/*.jpg")):
    img = cv2.imread(img_p)
    h, w = img.shape[:2]
    lbl_p = img_p.replace(".jpg", ".txt")
    ws, hs, cls_counts = [], [], {}
    with open(lbl_p) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                c, xc, yc, bw, bh = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                cls_counts[c] = cls_counts.get(c, 0) + 1
                ws.append(bw * w)
                hs.append(bh * h)
    ws = np.array(ws)
    hs = np.array(hs)
    print(f"  {os.path.basename(img_p)}: img={w}x{h}, boxes={len(ws)}, classes={cls_counts}, "
          f"bbox_w median={np.median(ws):.1f}px (IQR {np.percentile(ws,25):.1f}-{np.percentile(ws,75):.1f}), "
          f"bbox_h median={np.median(hs):.1f}px (IQR {np.percentile(hs,25):.1f}-{np.percentile(hs,75):.1f})")

print("\n=== 2. MHSMA Contents ===")
for root, _, files in os.walk("data/raw/mhsma/extracted"):
    for fn in sorted(files):
        fp = os.path.join(root, fn)
        print(" ", os.path.relpath(fp, "data/raw/mhsma/extracted"), os.path.getsize(fp))
        if fn.endswith(".npy"):
            arr = np.load(fp)
            print("    shape=", arr.shape, "dtype=", arr.dtype, "min/max=", arr.min(), arr.max())
        elif fn.endswith(".csv"):
            df = pd.read_csv(fp)
            print("    csv shape=", df.shape, "cols=", list(df.columns))
            print(df.head(3).to_string())

print("\n=== 3. HuSHeM Contents ===")
hushem_dirs = {}
for root, _, files in os.walk("data/raw/hushem/extracted"):
    imgs = [f for f in files if f.lower().endswith((".bmp", ".jpg", ".png", ".tif"))]
    if imgs:
        hushem_dirs[os.path.relpath(root, "data/raw/hushem/extracted")] = len(imgs)
        sample = cv2.imread(os.path.join(root, imgs[0]))
        print(f"  {os.path.relpath(root, 'data/raw/hushem/extracted')}: n={len(imgs)}, sample_shape={sample.shape}")

print("\n=== 4. SMIDS Contents ===")
for root, _, files in os.walk("data/raw/smids/extracted"):
    imgs = [f for f in files if f.lower().endswith((".bmp", ".jpg", ".png", ".tif"))]
    if imgs:
        shapes = [cv2.imread(os.path.join(root, f)).shape for f in imgs[:10]]
        print(f"  {os.path.relpath(root, 'data/raw/smids/extracted')}: n={len(imgs)}, sample_shapes={set(shapes)}")

print("\n=== 5. VISEM Clinical/Biochemical CSV Audit ===")
def read_visem_csv(path):
    df = pd.read_csv(path, sep=";", decimal=",")
    # Clean whitespace in column names
    df.columns = [c.strip() for c in df.columns]
    # Also coerce object numeric columns using European commas if any slipped
    for c in df.columns:
        if df[c].dtype == object and c != "video":
            try:
                df[c] = df[c].astype(str).str.replace(",", ".", regex=False).str.strip()
                df[c] = pd.to_numeric(df[c], errors="coerce")
            except Exception:
                pass
    return df

dfs = {}
for fn in ["participant_related_data.csv", "semen_analysis_data.csv", "sex_hormones.csv", "fatty_acids_spermatoza.csv", "fatty_acids_serum.csv", "videos.csv"]:
    df = read_visem_csv(os.path.join("data/raw/visem_meta", fn))
    dfs[fn] = df
    miss = df.isna().sum()
    miss_str = {k: int(v) for k, v in miss.items() if v > 0}
    print(f"  {fn}: shape={df.shape}, missing={miss_str}")
