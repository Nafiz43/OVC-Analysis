#!/usr/bin/env python3
"""Fetch publication dates of the corpus articles from Crossref, by DOI.

    python fetch_article_dates.py --out article_dates.json

Reads the DOIs from <md-dir>/_doi.json (PDF name -> DOI) and the "**Source File:**" line of each
article. Writes {article stem: [year, month, day]} (Crossref `published`, else `issued`; month and
day can be missing). Only public DOIs are sent. Crossref needs no key.
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ovc_common import MD_DIR


def get(doi):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    for k in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
            m = json.load(urllib.request.urlopen(req, timeout=30))["message"]
            p = (m.get("published") or m.get("issued") or {}).get("date-parts", [[None]])[0]
            return p if p and p[0] else None
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 + 3 * k)
        except Exception:
            time.sleep(2 + 3 * k)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-dir", type=Path, default=MD_DIR)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    doi = {Path(k).name: (v or "").strip().lower() for k, v in json.loads((a.md_dir / "_doi.json").read_text()).items()}
    arts = {}
    for f in a.md_dir.glob("*.md"):
        m = re.search(r"\*\*Source File:\*\* `([^`]+)`", f.read_text(errors="ignore")[:3000])
        d = doi.get(m.group(1)) if m else None
        if d and re.match(r"^10\.\d+/\S+$", d):
            arts[f.stem] = d
    with ThreadPoolExecutor(4) as ex:
        res = dict(zip(arts, ex.map(get, arts.values())))
    a.out.write_text(json.dumps(res))
    print(f"{len(arts)} DOIs, {sum(v is not None for v in res.values())} dated, "
          f"{sum(v is not None and len(v) >= 2 for v in res.values())} with a month -> {a.out}")


if __name__ == "__main__":
    main()
