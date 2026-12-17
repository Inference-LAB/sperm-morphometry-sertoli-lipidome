"""
Cleans verified CrossRef/OpenAlex reference records into strict Elsevier Harvard
(Author-Date) alphabetical format with zero em/en dashes and auto-disambiguated years.
"""
import json
import re
import unicodedata

DROP_KEYS = {"rey2024"}  # Keep 62 ultra-focused refs cleanly (or keep rey2024 too -> let's inspect!)

ACRONYMS = {"WHO", "IVF", "ICSI", "MSOME", "ELOVL2", "DNA", "RNA", "VISEM", "SHAPE", "BMI", "AMH", "FSH", "R", "SCSA", "CASA", "P1/P2"}

def smart_sentence_case(title: str) -> str:
    # Fix all-caps or awkward journal titles while preserving normal titles and acronyms
    t = title.strip()
    if t.endswith("."):
        t = t[:-1]
    t = t.replace("&amp;", "&").replace("*‡", "").strip()
    t = re.sub(r"Danish Men1$", "Danish Men", t)
    # Remove Unicode dashes/hyphens
    for ch in ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"]:
        t = t.replace(ch, "-")
    # Fix all-caps words (>=4 uppercase letters that aren't standard acronyms)
    letters = [c for c in t if c.isalpha()]
    words = t.split()
    if letters and (sum(c.isupper() for c in letters) / len(letters) > 0.65 or any(w.isupper() and len(re.sub(r"[^A-Za-z]", "", w)) >= 5 and re.sub(r"[^A-Za-z]", "", w) not in ACRONYMS for w in words)):
        out = []
        for idx, w in enumerate(words):
            core = re.sub(r"[^A-Za-z0-9/]", "", w)
            if core.upper() in ACRONYMS or ("-" in w and all(p.upper() in ACRONYMS for p in re.split(r"[\-:,()]", w) if p)):
                out.append(w.upper() if core.upper() in ACRONYMS else w)
            elif w.isupper() or (sum(c.isupper() for c in letters) / len(letters) > 0.65):
                out.append(w.capitalize() if idx == 0 else w.lower())
            else:
                out.append(w)
        t = " ".join(out)
    t = t.replace("ivf-icsi", "IVF-ICSI").replace("elovl2", "ELOVL2").replace("fluctuating asymmetry", "Fluctuating asymmetry")
    return t

def clean_field(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s or ""))
    s = s.replace("&amp;", "&")
    for ch in ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"]:
        s = s.replace(ch, "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def clean_authors(a: str) -> str:
    a = clean_field(a)
    # Fix all-caps BARTOOV -> Bartoov
    def fix_tok(m):
        w = m.group(0)
        if w.isupper() and len(w) > 2:
            return w.capitalize()
        return w
    a = re.sub(r"\b[A-Z]{3,}\b", fix_tok, a)
    # Fix "and" vs comma formatting; keep clean initials without stray double spaces
    return a

def first_surname(authors: str) -> str:
    return authors.split(",")[0].strip()

def is_multi_author(authors: str) -> tuple:
    # Count comma-separated author surname-initial pairs before et al.
    has_etal = "et al." in authors
    cleaned = authors.replace(", et al.", "").strip()
    surnames = re.findall(r"([A-Za-zÀ-ÖØ-öø-ÿ\-’']+),\s*[A-Za-z\.]+", cleaned)
    if has_etal or len(surnames) >= 3:
        return (f"{surnames[0]} et al.", True) if surnames else (first_surname(authors), True)
    elif len(surnames) == 2:
        return (f"{surnames[0]} and {surnames[1]}", False)
    elif len(surnames) == 1:
        return (surnames[0], False)
    return (first_surname(authors), False)

def main():
    with open("docs/final_verified_references.json", "r", encoding="utf-8") as f:
        raw = json.load(f)

    cleaned = []
    for r in raw:
        if r["key"] in DROP_KEYS:
            continue
        authors = clean_authors(r["authors"])
        title = smart_sentence_case(clean_field(r["title"]))
        journal = clean_field(r["journal"]).replace("Annals of Anatomy - Anatomischer Anzeiger", "Annals of Anatomy")
        page = clean_field(r["page"])
        if "-" in page:
            p1, p2 = page.split("-", 1)
            if p1 == p2:
                page = p1
        rec = {
            "key": r["key"],
            "authors": authors,
            "year": int(r["year"]),
            "title": title,
            "journal": journal,
            "volume": clean_field(r["volume"]),
            "issue": clean_field(r["issue"]),
            "page": page,
            "doi": clean_field(r["doi"]),
        }
        # Reconstruct in-text stem
        stem, _ = is_multi_author(authors)
        rec["cite_stem"] = stem
        cleaned.append(rec)

    # Sort alphabetically by authors, then year, then title
    cleaned.sort(key=lambda x: (unicodedata.normalize("NFKD", x["authors"]).lower(), x["year"], x["title"].lower()))

    # Disambiguate identical (cite_stem, year) pairs cleanly using a, b, c
    counts = {}
    for r in cleaned:
        k = (r["cite_stem"], r["year"])
        counts[k] = counts.get(k, 0) + 1
    seen = {}
    for r in cleaned:
        k = (r["cite_stem"], r["year"])
        if counts[k] > 1:
            idx = seen.get(k, 0)
            seen[k] = idx + 1
            r["year_label"] = f"{r['year']}{chr(ord('a') + idx)}"
        else:
            r["year_label"] = str(r["year"])
        r["intext"] = f"{r['cite_stem']}, {r['year_label']}"

        # Build exact Harvard reference line without any em/en dash
        vol_part = r["volume"]
        if r["issue"]:
            vol_part += f"({r['issue']})"
        loc_parts = [p for p in [vol_part, r["page"]] if p]
        loc_str = ", ".join(loc_parts)
        j_str = f"{r['journal']} {loc_str}".strip() if loc_str else r["journal"]
        ref_line = f"{r['authors']}, {r['year_label']}. {r['title']}. {j_str}. https://doi.org/{r['doi']}"
        assert "\u2013" not in ref_line and "\u2014" not in ref_line, f"Dash found in {ref_line}"
        r["formatted"] = ref_line

    with open("docs/clean_references.json", "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=2, ensure_ascii=False)

    print(f"Cleaned & verified references: {len(cleaned)} (0 em/en dashes)")
    for i, r in enumerate(cleaned, 1):
        print(f"{i:2d}. [{r['key']:18s}] ({r['intext']}) -> {r['title'][:58]}")

if __name__ == "__main__":
    main()
