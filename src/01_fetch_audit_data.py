import os
import struct
import time
import zlib
import requests

os.makedirs("data/raw/visem_meta", exist_ok=True)
os.makedirs("data/raw/visem_sample", exist_ok=True)
os.makedirs("data/raw/mhsma", exist_ok=True)
os.makedirs("data/raw/hushem", exist_ok=True)
os.makedirs("data/raw/smids", exist_ok=True)

SESSION = requests.Session()

def req_retry(method, url, **kwargs):
    kwargs.setdefault("timeout", 120)
    for attempt in range(4):
        try:
            r = SESSION.request(method, url, **kwargs)
            r.raise_for_status()
            return r
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))

def parse_remote_zip_cd(url):
    head = req_retry("HEAD", url, allow_redirects=True)
    size = int(head.headers["Content-Length"])
    tail_len = min(262144, size)
    data = req_retry("GET", head.url, headers={"Range": f"bytes={size-tail_len}-{size-1}"}).content
    eocd_idx = data.rfind(b"PK\x05\x06")
    _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack("<IHHHHIIH", data[eocd_idx:eocd_idx+22])
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        loc_idx = data.rfind(b"PK\x06\x07", 0, eocd_idx)
        _, _, z64_offset, _ = struct.unpack("<IIQI", data[loc_idx:loc_idx+20])
        z64 = req_retry("GET", head.url, headers={"Range": f"bytes={z64_offset}-{z64_offset+55}"}).content
        _, _, _, _, _, _, _, _, cd_size, cd_offset = struct.unpack("<IQHHIIQQQQ", z64[:56])
    cd = req_retry("GET", head.url, headers={"Range": f"bytes={cd_offset}-{cd_offset+cd_size-1}"}).content
    pos = 0
    entries = {}
    while pos < len(cd) and cd[pos:pos+4] == b"PK\x01\x02":
        _, _, _, _, cm, _, _, _, cs, us, fl, el, cl, _, _, _, lo = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos:pos+46])
        fn = cd[pos+46:pos+46+fl].decode("utf-8", errors="replace")
        extra = cd[pos+46+fl:pos+46+fl+el]
        if cs == 0xFFFFFFFF or us == 0xFFFFFFFF or lo == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                eid, elen = struct.unpack("<HH", extra[ep:ep+4])
                if eid == 0x0001:
                    vals = list(struct.unpack("<" + "Q"*(elen//8), extra[ep+4:ep+4+elen]))
                    idx = 0
                    if us == 0xFFFFFFFF and idx < len(vals): us = vals[idx]; idx += 1
                    if cs == 0xFFFFFFFF and idx < len(vals): cs = vals[idx]; idx += 1
                    if lo == 0xFFFFFFFF and idx < len(vals): lo = vals[idx]; idx += 1
                    break
                ep += 4 + elen
        entries[fn] = (cm, cs, us, lo)
        pos += 46 + fl + el + cl
    return head.url, entries

def fetch_zip_entry(final_url, entry, out_path):
    cm, cs, us, lo = entry
    hdr = req_retry("GET", final_url, headers={"Range": f"bytes={lo}-{lo+30-1}"}).content
    _, _, _, _, _, _, _, _, _, fn_l, ex_l = struct.unpack("<IHHHHHIIIHH", hdr[:30])
    data_start = lo + 30 + fn_l + ex_l
    comp_data = req_retry("GET", final_url, headers={"Range": f"bytes={data_start}-{data_start+cs-1}"}).content
    if cm == 0:
        raw = comp_data
    elif cm == 8:
        raw = zlib.decompress(comp_data, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported compression {cm}")
    with open(out_path, "wb") as f:
        f.write(raw)
    return len(raw)

print("1) Checking VISEM CSVs...")
if not os.path.exists("data/raw/visem_meta/sex_hormones.csv"):
    visem_url, visem_entries = parse_remote_zip_cd("https://zenodo.org/api/records/2640506/files/visem-dataset.zip/content")
    for k, ent in visem_entries.items():
        if k.endswith(".csv") or k.endswith(".txt"):
            fname = os.path.basename(k)
            sz = fetch_zip_entry(visem_url, ent, os.path.join("data/raw/visem_meta", fname))
            print(f"  Saved {fname}: {sz} bytes")
else:
    print("  VISEM CSVs already present.")

print("2) Downloading HuSHeM, MHSMA, SMIDS...")
downloads = [
    ("https://data.mendeley.com/public-files/datasets/tt3yj2pf38/files/cb128460-9945-43a1-a88b-7233276d5fde/file_downloaded", "data/raw/hushem/HuSHem.rar"),
    ("https://data.mendeley.com/public-files/datasets/hjygss6sw2/files/74ab98e2-3565-4db2-9b5c-1b3ea9c1aa12/file_downloaded", "data/raw/mhsma/mhsma-dataset.zip"),
    ("https://data.mendeley.com/public-files/datasets/6xvdhc9fyb/files/f8b3773f-d9c0-4f60-bfaf-5085378b4a1f/file_downloaded", "data/raw/smids/SMIDS.zip"),
]
for url, path in downloads:
    if not os.path.exists(path):
        with req_retry("GET", url, stream=True) as r:
            with open(path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1048576):
                    f.write(chunk)
    print(f"  {path}: {os.path.getsize(path)} bytes")

print("3) Fetching sample frames & labels from VISEM-Tracking...")
vt_url, vt_entries = parse_remote_zip_cd("https://zenodo.org/api/records/7293726/files/VISEM-Tracking.zip/content")
sample_subjects = sorted({k.split("/")[2] for k in vt_entries if k.startswith("VISEM_Tracking_Train_v4/Train/") and len(k.split("/")) > 3})
print("  VISEM-Tracking subjects:", len(sample_subjects), sample_subjects)
for sid in sample_subjects[:3]:
    img_k = f"VISEM_Tracking_Train_v4/Train/{sid}/images/{sid}_frame_0.jpg"
    lbl_k = f"VISEM_Tracking_Train_v4/Train/{sid}/labels/{sid}_frame_0.txt"
    if img_k in vt_entries and lbl_k in vt_entries:
        fetch_zip_entry(vt_url, vt_entries[img_k], f"data/raw/visem_sample/{sid}_frame_0.jpg")
        fetch_zip_entry(vt_url, vt_entries[lbl_k], f"data/raw/visem_sample/{sid}_frame_0.txt")
        print(f"  Saved sample frame+label for subject {sid}")

