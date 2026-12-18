"""
Reproducible Veterinary & Domestic Animal Spermatozoa Dataset Fetcher (Step 19)
Target Journal: Theriogenology (Elsevier, Q1 Veterinary Sciences, SCIE, 2025 JIF = 2.9)
Strict Scope: Domestic livestock (cattle, swine, equine, rabbit), companion animals (dog),
poultry (Gallus gallus), and farmed aquaculture fish (Salmo trutta) ONLY.
Zero humans, zero wildlife, zero invertebrates.
"""
import os
import shutil
import urllib.parse
import requests
from pathlib import Path

RAW_VET = Path("data/raw/veterinary")
RAW_COMP = Path("data/raw/comparative")


def dl_requests(url: str, dest: Path, stream: bool = False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        return dest.stat().st_size, "CACHED"
    r = requests.get(url, stream=stream, timeout=120)
    r.raise_for_status()
    with open(dest, "wb") as fh:
        if stream:
            for ch in r.iter_content(chunk_size=512 * 1024):
                if ch:
                    fh.write(ch)
        else:
            fh.write(r.content)
    return dest.stat().st_size, "OK"


def main():
    RAW_VET.mkdir(parents=True, exist_ok=True)

    # 1. Copy strictly domestic / farmed datasets already verified locally
    copy_map = [
        ("bull_dog_zenodo_24164682.zip", "bull_dog_zenodo_24164682.zip"),
        ("trout_morphology.txt", "trout_morphology.txt"),
        ("trout_head_drag.txt", "trout_head_drag.txt"),
        ("spermtree_01_21_22.xlsx", "spermtree_01_21_22.xlsx"),
        ("donkey_pmc9817730.xml", "donkey_pmc9817730.xml"),
        ("rabbit_pmc7011472.xml", "rabbit_pmc7011472.xml"),
        ("jakop_2022_pmc8903242.xml", "jakop_2022_pmc8903242.xml"),
    ]
    for src_n, dst_n in copy_map:
        sp = RAW_COMP / src_n
        dp = RAW_VET / dst_n
        if sp.exists() and not dp.exists():
            shutil.copy2(sp, dp)
            print(f"PROMOTED: {dst_n} ({dp.stat().st_size:,} B)")

    # 2. Direct Zenodo veterinary downloads (default requests session -> 200 OK)
    zen_targets = [
        (15388155, "pig_coco8_60.zip", "pig_coco8_60_zenodo_15388155.zip", True),
        (15388185, "bull_coco8_60.zip", "bull_coco8_60_zenodo_15388185.zip", True),
        (19359495, "RAISE_bull_blueberry_OpenCASA_data.RDS", "bull_blueberry_OpenCASA_zenodo_19359495.RDS", False),
        (21634301, "RAW DATA.xlsx", "holstein_bull_xy_zenodo_21634301.xlsx", False),
        (18849341, "Supplementary_Table_S3_Seminal_plasma_proteomics.csv", "donkey_seminal_proteomics_zenodo_18849341.csv", False),
        (18849341, "Supplementary_Table_S4_Sperm_proteomics.csv", "donkey_sperm_proteomics_zenodo_18849341.csv", False),
        (15129722, "00_data_overview.csv", "boar_zinc_00_overview.csv", False),
        (15129722, "08_Supplemental_Table_1.csv", "boar_zinc_t1.csv", False),
        (15129722, "09_Supplemental_Table_2.csv", "boar_zinc_t2.csv", False),
        (15129722, "10_Supplemental_Table_3.csv", "boar_zinc_t3.csv", False),
        (15129722, "11_Supplemental_Table_4.csv", "boar_zinc_t4.csv", False),
        (15129722, "12_Supplemental_Table_5.csv", "boar_zinc_t5.csv", False),
        (25179149, "RAW DATA SEMEN OF GAGA CHICKEN Yuli Arif (2).xlsx", "chicken_semen_zenodo_25179149.xlsx", False),
    ]
    for zid, key, fname, strm in zen_targets:
        ek = urllib.parse.quote(key)
        url = f"https://zenodo.org/api/records/{zid}/files/{ek}/content"
        try:
            sz, st = dl_requests(url, RAW_VET / fname, stream=strm)
            print(f"{st}: {fname} ({sz:,} B)")
        except Exception as e:
            print(f"WARN FAIL: {fname} -> {e}")

    # 3. Zenodo 8089418 (6 Dairy Bulls x 3 Separation Methods: Morph, CASA, IVF Fert, SCSA .LMD)
    z8 = requests.get("https://zenodo.org/api/records/8089418", timeout=30).json()
    z8_dir = RAW_VET / "bull_harvester_zenodo_8089418"
    z8_dir.mkdir(exist_ok=True)
    n_csv, n_lmd = 0, 0
    for f in z8.get("files", []):
        k = f["key"]
        if k.endswith(".csv") or k.startswith("SCSA_Bull"):
            dest = z8_dir / k.strip()
            sz, st = dl_requests(f["links"]["self"], dest, stream=False)
            if k.endswith(".csv"):
                n_csv += 1
            else:
                n_lmd += 1
    print(f"Zenodo 8089418 verified: {n_csv} CSV files + {n_lmd} SCSA .LMD flow files")

    # 4. Figshare veterinary multi-omics tables (Stallion GC-MS, Stallion Membrane, Bull Cryo Proteomics, Bull Methylation)
    fig_targets = [
        ("https://ndownloader.figshare.com/files/68482165", "stallion_gcms_figshare_33656032.xlsx"),
        ("https://ndownloader.figshare.com/files/31498808", "stallion_bicarb_membrane_figshare_17031101.xlsx"),
        ("https://ndownloader.figshare.com/files/63782724", "bovine_cryo_proteomics_t1_figshare_32032500.xlsx"),
        ("https://ndownloader.figshare.com/files/63782730", "bovine_cryo_proteomics_t2_figshare_32032506.xlsx"),
        ("https://ndownloader.figshare.com/files/63782733", "bovine_cryo_proteomics_t3_figshare_32032509.xlsx"),
        ("https://ndownloader.figshare.com/files/66223767", "bull_methylation_fertility_figshare_32871030.xlsx"),
    ]
    for url, fname in fig_targets:
        try:
            sz, st = dl_requests(url, RAW_VET / fname, stream=False)
            print(f"{st}: {fname} ({sz:,} B)")
        except Exception as e:
            print(f"WARN FAIL: {fname} -> {e}")

    # 5. Open-Access PMC Veterinary Lipids/Antioxidants XMLs
    pmc_targets = [
        ("PMC13634527", "broiler_flaxseed_pmc13634527.xml"),
        ("PMC13808570", "boar_pumpkin_oil_pmc13808570.xml"),
        ("PMC13798979", "boar_cryo_metabolome_pmc13798979.xml"),
        ("PMC13475238", "bovine_ascorbic_qpm_pmc13475238.xml"),
    ]
    for pmcid, fname in pmc_targets:
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
        try:
            sz, st = dl_requests(url, RAW_VET / fname, stream=False)
            print(f"{st}: {fname} ({sz:,} B)")
        except Exception as e:
            print(f"WARN FAIL: {fname} -> {e}")


if __name__ == "__main__":
    main()
