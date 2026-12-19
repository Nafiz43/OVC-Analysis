#!/usr/bin/env python3
"""Documented PubMed search for the ovarian cancer corpus: identify, screen by rule, download full text.

    python pubmed_corpus.py search   --out data/pubmed_corpus     # ids + metadata of every identified record
    python pubmed_corpus.py screen   --out data/pubmed_corpus     # include / exclude with one reason -> screening.csv
    python pubmed_corpus.py download --out data/pubmed_corpus     # PMC open-access XML of the included records

Every step resumes: files that exist are not fetched again. NCBI E-utilities, no key, < 3 requests/s.
"""
import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

TOPIC = ('("Ovarian Neoplasms"[majr] OR "ovarian cancer"[ti] OR "ovarian cancers"[ti] OR "ovarian carcinoma"[ti] OR '
         '"ovarian carcinomas"[ti] OR "ovarian neoplasm"[ti] OR "ovarian neoplasms"[ti] OR "ovarian tumor"[ti] OR '
         '"ovarian tumors"[ti] OR "ovarian tumour"[ti] OR "ovarian tumours"[ti] OR "ovarian serous"[ti] OR '
         '"high-grade serous"[ti] OR HGSOC[ti])')
GENE = ('(genes[mh] OR "gene expression"[mh] OR "gene expression regulation, neoplastic"[mh] OR mutation[mh] OR '
        '"biomarkers, tumor"[mh] OR "signal transduction"[mh] OR gene[tiab] OR genes[tiab] OR genomic*[tiab] OR '
        'mutation*[tiab] OR expression[tiab] OR transcriptom*[tiab] OR pathway*[tiab] OR signaling[tiab] OR signalling[tiab] OR '
        'molecular[tiab] OR protein*[tiab] OR kinase*[tiab] OR receptor*[tiab] OR inhibitor*[tiab] OR BRCA*[tiab] OR '
        'TP53[tiab] OR p53[tiab] OR "homologous recombination"[tiab] OR epigenetic*[tiab] OR proteom*[tiab])')
QUERY = f"{TOPIC} AND {GENE}"
OA = '"pubmed pmc open access"[filter]'
YEARS = range(2000, 2027)
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

BAD_TYPES = {"Review", "Systematic Review", "Meta-Analysis", "Editorial", "Comment", "Letter", "Case Reports", "News",
             "Published Erratum", "Retracted Publication", "Retraction of Publication", "Retraction Notice",
             "Expression of Concern", "Practice Guideline", "Guideline", "Scoping Review", "Network Meta-Analysis"}
REVIEW_TITLE = re.compile(r"\b(systematic|narrative|scoping|literature|umbrella|mini)[- ]?review\b|\bmeta-analysis\b|: an? (\w+ )?review\b|\bcase report\b", re.I)
OVARY = re.compile(r"(?<!hamster )\bovar(?:y|ian|ies)\b|\bHGSO?C\b|\bgranulosa[- ]cell tumou?rs?\b", re.I)


def call(tool, **kw):
    for k in range(6):
        try:
            req = urllib.request.Request(BASE + tool, urllib.parse.urlencode(kw).encode(), {"User-Agent": "research-script"})
            data = urllib.request.urlopen(req, timeout=180).read()
            time.sleep(0.4)
            return data
        except Exception as e:
            err = e
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"{tool} failed: {err}")


def ids(query):
    r = json.loads(call("esearch.fcgi", db="pubmed", retmode="json", retmax=9999, term=query))["esearchresult"]
    assert int(r["count"]) == len(r["idlist"]), f"{r['count']} hits, {len(r['idlist'])} returned: split the query"
    return r["idlist"]


def record(a):
    c = a.find("MedlineCitation")
    art, txt = c.find("Article"), lambda e: re.sub(r"\s+", " ", "".join(e.itertext())).strip() if e is not None else ""
    aid = {i.get("IdType"): (i.text or "").strip() for i in a.findall("PubmedData/ArticleIdList/ArticleId")}
    dates = []
    for d in [art.find("ArticleDate"), art.find("Journal/JournalIssue/PubDate")]:     # electronic, then issue
        if d is None:
            continue
        y = d.findtext("Year") or (re.search(r"(19|20)\d\d", d.findtext("MedlineDate") or "") or [""])[0]
        if y:
            dates.append("-".join(x for x in (y, d.findtext("Month"), d.findtext("Day")) if x))
    years = [int(x[:4]) for x in dates]
    return {"pmid": c.findtext("PMID"), "pmcid": aid.get("pmc", ""), "doi": aid.get("doi", "").lower(),
            "title": txt(art.find("ArticleTitle")), "abstract": " ".join(txt(x) for x in art.findall("Abstract/AbstractText")),
            "journal": art.findtext("Journal/Title") or "", "year": min(years) if years else None, "dates": dates,
            "language": [x.text for x in art.findall("Language")],
            "types": [x.text for x in art.findall("PublicationTypeList/PublicationType")],
            "mesh": [m.findtext("DescriptorName") for m in c.findall("MeshHeadingList/MeshHeading")],
            "mesh_major": [m.findtext("DescriptorName") for m in c.findall("MeshHeadingList/MeshHeading")
                           if any(x.get("MajorTopicYN") == "Y" for x in m)]}


def search(out):
    out.mkdir(parents=True, exist_ok=True)
    found, oa = [], set()
    for y in YEARS:
        # halves keep every request under the 9,999-id limit
        for lo, hi in ((f"{y}/01/01", f"{y}/06/30"), (f"{y}/07/01", f"{y}/12/31")):
            d = f'("{lo}"[dp] : "{hi}"[dp])'
            found += ids(f"{QUERY} AND {d}")
            oa |= set(ids(f"{QUERY} AND {OA} AND {d}"))
    found = list(dict.fromkeys(found))
    (out / "query.json").write_text(json.dumps({"query": QUERY, "open_access_filter": OA, "years": [YEARS[0], YEARS[-1]],
        "run_date": time.strftime("%Y-%m-%d"), "identified": len(found), "open_access": len(oa)}, indent=1))
    f = out / "records.jsonl"
    have = {json.loads(l)["pmid"] for l in f.open()} if f.exists() else set()
    todo = [i for i in found if i not in have]
    print(f"{len(found):,} identified, {len(oa):,} open access, {len(todo):,} to fetch", flush=True)
    with f.open("a") as h:
        for i in range(0, len(todo), 200):
            for a in ET.fromstring(call("efetch.fcgi", db="pubmed", retmode="xml", id=",".join(todo[i:i + 200]))).findall("PubmedArticle"):
                r = record(a)
                h.write(json.dumps({**r, "open_access": r["pmid"] in oa}) + "\n")
            h.flush()
    print("metadata done", sum(1 for _ in f.open()), flush=True)


def reason(r):
    """First exclusion criterion that applies, else ''. Criteria apply in this order."""
    if "eng" not in r["language"]:
        return "E1 not in English"
    if BAD_TYPES & set(r["types"]) or REVIEW_TITLE.search(r["title"]):
        return "E2 not an original research article"
    if "Preprint" in r["types"]:
        return "E2 preprint"
    if not r["abstract"]:
        return "E3 no abstract"
    if "Animals" in r["mesh"] and "Humans" not in r["mesh"]:
        return "E4 animal-only study"
    if not OVARY.search(r["title"]) and len(OVARY.findall(r["abstract"])) < 2:
        return "E5 ovarian cancer is not the focus"
    return "" if r["open_access"] else "E6 no open-access full text in PMC"


def has_body(f):
    return f.exists() and b"<body" in f.read_bytes()


def screen(out):
    rows, seen = [], set()
    for r in sorted(map(json.loads, (out / "records.jsonl").open()), key=lambda r: int(r["pmid"])):
        why = reason(r)
        key = re.sub(r"[^a-z0-9]", "", r["title"].lower())
        if not why and key in seen:
            why = "E7 duplicate title"
        if not why:
            seen.add(key)
        got = bool(r["pmcid"]) and has_body(out / "xml" / f"{r['pmcid']}.xml")
        rows.append({"article_name": r["title"], "include_exclude": "exclude" if why else "include", "downloaded": "yes" if got else "no",
                     "reason": why, "pmid": r["pmid"], "pmcid": r["pmcid"], "doi": r["doi"], "year": r["year"], "journal": r["journal"]})
    with (out / "screening.csv").open("w", newline="") as h:
        w = csv.DictWriter(h, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "screened;", Counter(r["reason"] or "include" for r in rows).most_common())
    print("included and downloaded:", sum(r["include_exclude"] == "include" and r["downloaded"] == "yes" for r in rows))


def download(out):
    d = out / "xml"
    d.mkdir(exist_ok=True)
    todo = [r["pmcid"] for r in csv.DictReader((out / "screening.csv").open()) if r["include_exclude"] == "include" and not (d / f"{r['pmcid']}.xml").exists()]
    print(len(todo), "to download", flush=True)
    for i in range(0, len(todo), 20):
        want = set(todo[i:i + 20])
        for a in ET.fromstring(call("efetch.fcgi", db="pmc", retmode="xml", id=",".join(x[3:] for x in want))).iter("article"):
            got = {"PMC" + re.sub(r"\D", "", e.text or "") for e in a.findall("front/article-meta/article-id")
                   if e.get("pub-id-type") in ("pmc", "pmcid", "pmcaid")} & want
            for p in got:
                (d / f"{p}.xml").write_bytes(ET.tostring(a))
        if i % 1000 == 0:
            print(i, sum(1 for _ in d.iterdir()), flush=True)
    screen(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["search", "screen", "download"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"search": search, "screen": screen, "download": download}[a.step](a.out)
