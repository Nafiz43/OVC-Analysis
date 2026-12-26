"""export_articles.py refuses a folder with articles outside the cutoff: python3 test_export_articles.py"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
    d = Path(d); (d / "c/xml").mkdir(parents=True)
    (d / "genes.csv").write_text("gene\nTP53\nBRCA1\n")
    with (d / "c/screening.csv").open("w", newline="") as h:
        w = csv.writer(h); w.writerow("pmcid pmid year article_name include_exclude downloaded".split())
        for i, y in ((1, 2024), (2, 2026)):
            w.writerow([f"PMC{i}", i, y, "t", "include", "yes"])
            (d / f"c/xml/PMC{i}.xml").write_text("<article><body><p>TP53 and BRCA1 matter.</p></body></article>")

    def run(script, *args):
        return subprocess.run([sys.executable, HERE / script, "--corpus", d / "c", "--genes", d / "genes.csv", *args], capture_output=True, text=True)

    assert run("gene_pairs.py").returncode == 0
    export = lambda year, out: run("export_articles.py", "--out", d / out, "--last-year", str(year))
    files = lambda out: sorted(f.name for f in (d / out).rglob("*.md"))
    assert export(2026, "a").returncode == 0 and files("a") == ["1.md", "2.md"]
    r = export(2024, "a")
    assert r.returncode and "outside this export" in r.stderr and files("a") == ["1.md", "2.md"]
    assert export(2024, "b").returncode == 0 and files("b") == ["1.md"]
    assert export(2024, "b").returncode == 0        # the same export can run again
print("ok")
