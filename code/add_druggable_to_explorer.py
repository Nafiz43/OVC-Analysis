#!/usr/bin/env python3
"""Mark druggable genes in the ring network pages (explorer/index.html, nets/gene_network_modules.html).

    python add_druggable_to_explorer.py [--druggable ../results/druggable_genes.csv] [pages ...]

Druggable genes (druggable_genes.py output) get a dark outline and a label in the plate, their
biomarkers and therapies in the gene panel, a "Druggable" table column, and a show/hide checkbox
under the plate. Safe to run again: the data block is replaced, the code edits are made once.
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "/*DRUG*/", "/*/DRUG*/"
EDITS = [   # (anchor in the page, replacement); skipped when the replacement is already there
    ("const size = seed ? 7 : k ? 3.5 + 6 * Math.sqrt(Math.min(1, n[key] / max[n.r])) : 2.2;",
     "const dr = showDrug && DRUG[n.g], size = seed ? 7 : k ? 3.5 + 6 * Math.sqrt(Math.min(1, n[key] / max[n.r])) : dr ? 4 : 2.2;"),
    ("if (k || n.g === sel ||", "if (k || dr || n.g === sel ||"),
    ('opacity="${dim ? .25 : 1}"/>`;', 'opacity="${dim ? .25 : 1}"${dr ? \' stroke="var(--ink)" stroke-width="2.2"\' : \'\'}/>`;'),
    ("Strongest links (articles): ${top.map(([v, w]) => esc(v) + ' ' + w).join(', ') || 'none drawn'}`;",
     "Strongest links (articles): ${top.map(([v, w]) => esc(v) + ' ' + w).join(', ') || 'none drawn'}` + drugTxt(g);"),
    ("['kept','Kept'],", "['kept','Kept'],['drug','Druggable'],"),
    (".map(n => ({ ...n, kept: kept.get(n.g) || '' }))", ".map(n => ({ ...n, kept: kept.get(n.g) || '', drug: DRUG[n.g] ? DRUG[n.g].k : '' }))"),
]
CODE = """let showDrug = true;
function drugTxt(g) {
  const d = DRUG[g]; if (!d) return '';
  return `<br><b>Druggable</b> (${esc(d.k)}): ${esc(d.b)}<br>Ovarian: ${esc(d.o || 'no approved therapy in the table')}`
    + (d.c ? `<br>Approved in: ${esc(d.c)}` : '');
}
setTimeout(() => {   // after the legend is written
  document.getElementById('legend').insertAdjacentHTML('beforeend', '<span><label><input type="checkbox" id="drugBox" checked> '
    + 'Outline and label druggable genes (' + Object.keys(DRUG).length + ' in this network)</label></span>');
  document.getElementById('drugBox').addEventListener('change', e => { showDrug = e.target.checked; draw(); if (typeof causal === 'function') causal(); });
});"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", nargs="*", type=Path, default=[ROOT / "explorer" / "index.html", ROOT / "nets" / "gene_network_modules.html"])
    ap.add_argument("--druggable", type=Path, default=ROOT / "results" / "druggable_genes.csv")
    a = ap.parse_args()
    rows = {r["gene"]: r for r in csv.DictReader(open(a.druggable))}
    for page in a.pages:
        h = page.read_text(encoding="utf-8")
        data = json.loads(re.search(r"<script[^>]*id=['\"]d['\"][^>]*>(.*?)</script>", h, re.S).group(1))
        genes = {n["g"] for n in data["nodes"]}
        drug = {g: {"k": r["kind"], "b": r["biomarkers"], "o": r["ovarian"], "c": r["cancers"]}
                for g, r in rows.items() if g in genes}
        block = f"{START}\nconst DRUG = {json.dumps(drug, ensure_ascii=False)};\n{CODE}\n{END}"
        if START in h:
            h = h[:h.index(START)] + block + h[h.index(END) + len(END):]
        else:
            anchor = "const D = JSON.parse(document.getElementById('d').textContent);"
            assert h.count(anchor) == 1, f"{page}: data line not found"
            h = h.replace(anchor, anchor + "\n" + block)
        for old, new in EDITS:   # pages that already draw druggable genes have neither form
            if new not in h and old in h:
                h = h.replace(old, new)
        page.write_text(h, encoding="utf-8")
        print(f"{page.name}: {len(drug)} druggable genes of {len(genes)}")


if __name__ == "__main__":
    main()
