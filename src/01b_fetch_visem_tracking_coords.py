import os
import struct
import time
import zlib
import requests

os.makedirs("data/raw/visem_tracking_txt", exist_ok=True)
SESSION = requests.Session()

def req_retry(method, url, **kwargs):
    kwargs.setdefault("timeout", 120)
    for attempt in range(5):
        try:
            r = SESSION.request(method, url, **kwargs)
            if r.status_code in (200, 206):
                return r
            raise RuntimeError(f"HTTP {r.status_code}")
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(3 * (attempt + 1))

url = "https://zenodo.org/api/records/7293726/files/VISEM-Tracking.zip/content"
head = req_retry("HEAD", url, allow_redirects=True)
size = int(head.headers["Content-Length"])
tail = req_retry("GET", head.url, headers={"Range": f"bytes={size-262144}-{size-1}"}).content
e = tail.rfind(b"PK\x05\x06")
assert e != -1, f"No EOCD in tail len={len(tail)}"
_, _, _, _, _, cds, cdo, _ = struct.unpack("<IHHHHIIH", tail[e:e+22])
if cdo == 0xFFFFFFFF or cds == 0xFFFFFFFF:
    loc = tail.rfind(b"PK\x06\x07", 0, e)
    _, _, z64o, _ = struct.unpack("<IIQI", tail[loc:loc+20])
    z64 = req_retry("GET", head.url, headers={"Range": f"bytes={z64o}-{z64o+55}"}).content
    _, _, _, _, _, _, _, _, cds, cdo = struct.unpack("<IQHHIIQQQQ", z64[:56])

cd = req_retry("GET", head.url, headers={"Range": f"bytes={cdo}-{cdo+cds-1}"}).content
pos = 0
entries = {}
while pos < len(cd) and cd[pos:pos+4] == b"PK\x01\x02":
    _, _, _, _, cm, _, _, _, cs, us, fl, el, cl, _, _, _, lo = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos:pos+46])
    fn = cd[pos+46:pos+46+fl].decode("utf-8", "replace")
    ex = cd[pos+46+fl:pos+46+fl+el]
    if cs == 0xFFFFFFFF or us == 0xFFFFFFFF or lo == 0xFFFFFFFF:
        ep = 0
        while ep + 4 <= len(ex):
            eid, elen = struct.unpack("<HH", ex[ep:ep+4])
            if eid == 0x0001:
                vals = list(struct.unpack("<" + "Q"*(elen//8), ex[ep+4:ep+4+elen]))
                idx = 0
                if us == 0xFFFFFFFF and idx < len(vals): us = vals[idx]; idx += 1
                if cs == 0xFFFFFFFF and idx < len(vals): cs = vals[idx]; idx += 1
                if lo == 0xFFFFFFFF and idx < len(vals): lo = vals[idx]; idx += 1
                break
            ep += 4 + elen
    entries[fn] = (cm, cs, us, lo)
    pos += 46 + fl + el + cl

txts = sorted([k for k in entries if k.endswith(".txt") and "/labels/" not in k])
print("Found summary tracking txts:", len(txts))
for k in txts:
    out = os.path.join("data/raw/visem_tracking_txt", os.path.basename(k))
    if os.path.exists(out) and os.path.getsize(out) > 0:
        continue
    cm, cs, us, lo = entries[k]
    hdr = req_retry("GET", head.url, headers={"Range": f"bytes={lo}-{lo+29}"}).content
    _, _, _, _, _, _, _, _, _, fl, el = struct.unpack("<IHHHHHIIIHH", hdr[:30])
    ds = lo + 30 + fl + el
    comp = req_retry("GET", head.url, headers={"Range": f"bytes={ds}-{ds+cs-1}"}).content
    raw = comp if cm == 0 else zlib.decompress(comp, -zlib.MAX_WBITS)
    with open(out, "wb") as f:
        f.write(raw)
    print(f"  Saved {os.path.basename(k)} ({len(raw)} bytes)")

sample_out = os.path.join("data/raw/visem_tracking_txt", os.path.basename(txts[0]))
with open(sample_out) as f:
    for _ in range(8):
        print("  SAMPLE:", f.readline().strip())
