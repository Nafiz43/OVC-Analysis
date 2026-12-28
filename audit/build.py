#!/usr/bin/env python3
"""Make index.html from a blinded reviewer sheet: python build.py audit_reviewer_1.csv   (never the key file)"""
import csv
import json
import sys
from pathlib import Path

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
assert len(rows) == 100 and not {"group", "model", "fraction"} & set(rows[0]), "use the blinded sheet, not the key"
items = [{k: r[k] for k in ("item", "pmid", "genes", "sentence")} for r in rows]
here = Path(__file__).parent
data = json.dumps(items, ensure_ascii=False, indent=0).replace("<", "\\u003c")
(here / "index.html").write_text((here / "template.html").read_text(encoding="utf-8").replace("/*ITEMS*/", data), encoding="utf-8")
