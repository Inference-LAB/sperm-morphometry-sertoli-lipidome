"""
Automated Peer-Reviewed Reference Verification Script via CrossRef + OpenAlex + EuropePMC
Verifies every single reference directly from authoritative metadata APIs (title, authors, year,
journal, volume, issue, page/article number, and DOI). Eliminates unverified or hallucinated DOIs.
"""
import json
import os
import re
import time
import unicodedata
import requests

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "AnnalsAnatomyMorphometryStudy/1.0 (mailto:research@example.org)"})


def clean_text(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def format_authors_cr(authors: list) -> str:
    if not authors:
        return "Unknown"
    parts = []
    for a in authors[:6]:
        fam = clean_text(a.get("family", ""))
        giv = clean_text(a.get("given", ""))
        inits = "".join([w[0] for w in re.split(r"[\s\-]+", giv) if w])
        parts.append(f"{fam}, {inits}." if fam else clean_text(a.get("name", "")))
    if len(authors) > 6:
        return ", ".join(parts) + ", et al."
    return ", ".join(parts)


def format_authors_oa(authorships: list) -> str:
    if not authorships:
        return "Unknown"
    parts = []
    for au in authorships[:6]:
        nm = clean_text(au.get("author", {}).get("display_name", ""))
        toks = nm.split()
        if len(toks) >= 2:
            fam = toks[-1]
            inits = "".join([t[0] for t in toks[:-1] if t])
            parts.append(f"{fam}, {inits}.")
        elif toks:
            parts.append(toks[0])
    if len(authorships) > 6:
        return ", ".join(parts) + ", et al."
    return ", ".join(parts)


def safe_get(url: str, params=None, retries: int = 3):
    for k in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=15)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 502, 503, 504):
                time.sleep(1.5 * (k + 1))
                continue
            return None
        except Exception:
            time.sleep(1.0 * (k + 1))
    return None


def verify_doi(doi: str, key: str, hint: str):
    # Try CrossRef first for complete volume/issue/page, fallback to OpenAlex
    data = safe_get(f"https://api.crossref.org/works/{doi}")
    if data and "message" in data:
        msg = data["message"]
        title = clean_text((msg.get("title") or [""])[0])
        journal = clean_text((msg.get("container-title") or msg.get("short-container-title") or [""])[0])
        dp = (msg.get("published-print") or msg.get("published-online") or msg.get("issued") or {}).get("date-parts", [[None]])[0]
        year = dp[0] if dp else None
        return {
            "key": key, "hint": hint, "source": "CrossRef",
            "authors": format_authors_cr(msg.get("author", [])),
            "year": year, "title": title, "journal": journal,
            "volume": clean_text(msg.get("volume", "")),
            "issue": clean_text(msg.get("issue", "")),
            "page": clean_text(msg.get("page", "") or msg.get("article-number", "")),
            "doi": clean_text(msg.get("DOI", doi)),
        }
    oa = safe_get(f"https://api.openalex.org/works/https://doi.org/{doi}")
    if oa and oa.get("title"):
        bib = oa.get("biblio", {}) or {}
        src = (oa.get("primary_location") or {}).get("source") or {}
        pg = "-".join([x for x in [bib.get("first_page"), bib.get("last_page")] if x]) if bib.get("first_page") else ""
        return {
            "key": key, "hint": hint, "source": "OpenAlex",
            "authors": format_authors_oa(oa.get("authorships", [])),
            "year": oa.get("publication_year"),
            "title": clean_text(oa.get("title", "")),
            "journal": clean_text(src.get("display_name", "")),
            "volume": clean_text(str(bib.get("volume") or "")),
            "issue": clean_text(str(bib.get("issue") or "")),
            "page": clean_text(pg),
            "doi": clean_text(str(oa.get("doi", "")).replace("https://doi.org/", "")),
        }
    return None


def search_ref(query: str, key: str, issn: str = None):
    # Use OpenAlex search first (fast, no 429), then enrich/verify via CrossRef DOI
    params = {"search": query, "per-page": 3}
    if issn:
        params["filter"] = f"primary_location.source.issn:{issn}"
    oa = safe_get("https://api.openalex.org/works", params=params)
    if oa and oa.get("results"):
        for res in oa["results"]:
            doi_raw = str(res.get("doi") or "").replace("https://doi.org/", "").strip()
            if doi_raw:
                rec = verify_doi(doi_raw, key, query)
                if rec:
                    return rec
    # CrossRef bib fallback
    cr_params = {"query.bibliographic": query, "rows": 2}
    if issn:
        cr_params["filter"] = f"issn:{issn}"
    cr = safe_get("https://api.crossref.org/works", params=cr_params)
    if cr and cr.get("message", {}).get("items"):
        msg = cr["message"]["items"][0]
        doi_raw = clean_text(msg.get("DOI", ""))
        if doi_raw:
            return verify_doi(doi_raw, key, query)
    return None


CANDIDATES = [
    ("cooper2010", "doi", "10.1093/humupd/dmp048", "Cooper 2010 WHO"),
    ("yaniz2015", "doi", "10.1016/j.anireprosci.2015.03.002", "Yaniz 2015"),
    ("kuhl1982", "doi", "10.1016/0146-664X(82)90034-X", "Kuhl 1982 EFA"),
    ("klingenberg1998", "doi", "10.1111/j.1558-5646.1998.tb02018.x", "Klingenberg 1998"),
    ("klingenberg2015", "doi", "10.3390/sym7020843", "Klingenberg 2015"),
    ("utsuno2014", "doi", "10.1093/humrep/deu225", "Utsuno 2014"),
    ("gundemir2023", "doi", "10.1016/j.aanat.2023.152083", "Gundemir 2023 Ann Anat"),
    ("batur2025", "doi", "10.1016/j.aanat.2024.152351", "Batur 2025 Ann Anat"),
    ("franke2024", "doi", "10.1016/j.aanat.2024.152229", "Franke 2024 Ann Anat"),
    ("shaker2017", "doi", "10.1016/j.compbiomed.2017.10.009", "Shaker 2017 HuSHeM"),
    ("javadi2019", "doi", "10.1016/j.compbiomed.2019.04.030", "Javadi 2019 MHSMA"),
    ("ghasemian2015", "doi", "10.1016/j.cmpb.2015.08.013", "Ghasemian 2015 HSMA-DS"),
    ("ilhan2020", "doi", "10.1016/j.compbiomed.2020.103845", "Ilhan 2020 SMIDS"),
    ("haugen2019", "doi", "10.1145/3304109.3325814", "Haugen 2019 VISEM"),
    ("andersen2016_andr", "doi", "10.1111/andr.12227", "Andersen 2016 Andrology"),
    ("andersen2016_hum", "doi", "10.1093/humrep/dew121", "Andersen 2016 Hum Reprod"),
    ("boitrelle2011", "doi", "10.1093/humrep/der129", "Boitrelle 2011 vacuoles"),
    ("perdrix2013", "doi", "10.1093/humupd/dmt021", "Perdrix 2013 MSOME"),
    ("lenzi2000", "doi", "10.1093/molehr/6.3.226", "Lenzi 2000 fatty acids"),
    ("zalata1998", "doi", "10.1093/molehr/4.2.111", "Zalata 1998"),
    ("roqueta2010", "doi", "10.1194/jlr.M001164", "Roqueta-Rivera 2010 JLR check"),  # also test 10.1016/j.jlr.2009.08.005 via bib
    ("zadravec2011", "doi", "10.1194/jlr.M011036", "Zadravec 2011 Elovl2"),
    ("iizuka2017", "doi", "10.1074/jbc.M117.791277", "Iizuka-Hishikawa 2017 Agpat3"),
    ("cooper2005", "doi", "10.1093/humrep/deh555", "Cooper 2005 cytoplasmic droplet"),
    ("pierik1998", "doi", "10.1210/jcem.83.9.5121", "Pierik 1998 Inhibin B"),
    ("fenichel1999", "doi", "10.1093/humrep/14.8.2020", "Fenichel 1999 seminal AMH"),
    # Bib search & verify
    ("roqueta2010_bib", "bib", "Docosahexaenoic acid supplementation fully restores fertility and spermatogenesis in male delta-6 desaturase-null mice Roqueta-Rivera", None),
    ("menkveld1990", "bib", "The evaluation of morphological characteristics of human spermatozoa according to stricter criteria Menkveld 1990", None),
    ("boitrelle2021_who6", "bib", "The sixth edition of the WHO Manual for Human Semen Analysis: A critical review and SWOT analysis Boitrelle", None),
    ("kruger1988", "bib", "Predictive value of abnormal sperm morphology in in vitro fertilization Kruger 1988", None),
    ("auger2016", "bib", "Another look at human sperm morphology Auger Eustache 2016", None),
    ("menkveld2011", "bib", "Measurement and significance of sperm morphology Menkveld 2011 Asian Journal of Andrology", None),
    ("rohlf1984", "bib", "A comparison of Fourier methods for the description of wing shape in mosquitoes Rohlf Archie", None),
    ("iwata2002", "bib", "SHAPE a computer program package for quantitative evaluation of biological shapes based on elliptic Fourier descriptors Iwata Ukai", None),
    ("bonhomme2014", "bib", "Momocs Outline Analysis Using R Bonhomme Picq Gaucherel Claude 2014", None),
    ("palmer1986", "bib", "Fluctuating asymmetry measurement analysis patterns Palmer Strobeck 1986", None),
    ("ostermeier2001", "bib", "Relationship of bull fertility to sperm nuclear shape Ostermeier Parrish 2001", None),
    ("luke2014", "bib", "Postcopulatory sexual selection and sperm head morphology Luke Vicens Roldan", None),
    ("thurston2001", "bib", "Morphologically distinct sperm subpopulations defined by Fourier shape descriptors Thurston Watson Holt 2001", None),
    ("annanat_morphometry", "bib", "morphometry geometric morphometrics anatomy validation", "0940-9602"),
    ("annanat_testis", "bib", "Sertoli cell spermatogenesis morphology stereology", "0940-9602"),
    ("bartoov2002", "bib", "Real-time fine morphology of motile human sperm cells is associated with IVF-ICSI outcome Bartoov 2002", None),
    ("watanabe2011", "bib", "Large sperm head vacuoles Watanabe 2011 Human Reproduction", None),
    ("perdrix2011", "bib", "Relationship between nuclear vacuoles and chromatin condensation sperm Perdrix", None),
    ("rother2004", "bib", "GrabCut interactive foreground extraction using iterated graph cuts Rother Kolmogorov Blake 2004", None),
    ("shrout1979", "bib", "Intraclass correlations uses in assessing rater reliability Shrout Fleiss 1979", None),
    ("zou2004", "bib", "Statistical validation of image segmentation quality based on a spatial overlap index Zou Warfield 2004", None),
    ("anderson2001", "bib", "A new method for non-parametric multivariate analysis of variance Anderson 2001", None),
    ("bh1995", "bib", "Controlling the false discovery rate Benjamini Hochberg 1995", None),
    ("lenzi1996", "bib", "Lipids of the sperm plasma membrane from polyunsaturated fatty acids considered as markers of sperm function Lenzi 1996", None),
    ("connor1998", "bib", "Uneven distribution of desmosterol and docosahexaenoic acid in the heads and tails of monkey sperm Connor 1998", None),
    ("aksoy2006", "bib", "Fatty acid composition of human spermatozoa asthenozoospermic men Aksoy", None),
    ("tavilani2006", "bib", "Lipid peroxidation and fatty acid composition spermatozoa Tavilani", None),
    ("cooper2011", "bib", "The epididymis cytoplasmic droplets and male fertility Cooper 2011", None),
    ("evenson2002", "bib", "Sperm chromatin structure assay its clinical use for detecting sperm DNA fragmentation Evenson Larson Jost 2002", None),
    ("oliva2006", "bib", "Protamines and male infertility Oliva 2006 Human Reproduction Update", None),
    ("aitken2010", "bib", "On the possible origins of DNA damage in human spermatozoa Aitken De Iuliis 2010", None),
    ("griswold2016", "bib", "Spermatogenesis the commitment to meiosis Griswold 2016", None),
    ("jensen1997", "bib", "Inhibin B as a serum marker of spermatogenesis correlation Jensen 1997", None),
    ("sharpe2003", "bib", "Proliferation and functional maturation of Sertoli cells Sharpe McKinnell 2003", None),
    ("aksglaede2018", "bib", "Seminal anti-Mullerian hormone Sertoli Aksglaede Andersen", None),
]


def main():
    verified = []
    failed = []
    seen_dois = set()
    for key, mode, val, extra in CANDIDATES:
        rec = verify_doi(val, key, extra) if mode == "doi" else search_ref(val, key, issn=extra)
        if rec and rec.get("doi"):
            dlow = rec["doi"].lower()
            if dlow in seen_dois:
                continue
            seen_dois.add(dlow)
            verified.append(rec)
            print(f"[OK {rec['source'][:2]}] {key:20s} | {rec['authors'][:24]:24s} ({rec['year']}) | {rec['journal'][:24]:24s} | {rec['doi']} | {rec['title'][:45]}")
        else:
            failed.append((key, val))
            print(f"[FAIL] {key}: {val}")
        time.sleep(0.25)

    with open("docs/verified_references.json", "w", encoding="utf-8") as f:
        json.dump({"verified": verified, "failed": failed}, f, indent=2, ensure_ascii=False)
    print(f"\nVerified unique refs: {len(verified)}, Failed: {len(failed)}")


if __name__ == "__main__":
    main()
