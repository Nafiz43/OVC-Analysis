"""gene_pairs.py and export_articles.py write the same files with forked and spawned workers: python3 test_workers.py"""
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = "import multiprocessing as m, runpy, sys; m.set_start_method(sys.argv[1]); sys.argv = sys.argv[2:]; sys.path.insert(0, {!r}); runpy.run_path(sys.argv[0], run_name='__main__')"


def main():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); (d / "c/xml").mkdir(parents=True)
        (d / "genes.csv").write_text("gene\nTP53\nBRCA1\nIL6\nGAPDH\n")
        (d / "c/xml/PMC1.xml").write_text("<article><body><p>TP53 and BRCA1 matter. TP53, BRCA1 and IL-6 and GAPDH act.</p></body></article>")
        with (d / "c/screening.csv").open("w", newline="") as h:
            csv.writer(h).writerows(["pmcid pmid year article_name include_exclude downloaded".split(), ["PMC1", 1, 2020, "t", "include", "yes"]])
        got = {}
        for how in ("fork", "spawn"):
            def run(script, *args):
                subprocess.run([sys.executable, "-c", RUN.format(str(HERE)), how, HERE / script, "--corpus", d / "c", "--genes", d / "genes.csv", *args],
                               check=True, capture_output=True, text=True)
            run("gene_pairs.py"); run("gene_pairs.py", "--max-genes", "2"); run("export_articles.py", "--out", d / how)
            got[how] = [(d / "c/pairs.jsonl").read_text(), (d / "c/pairs_max2.jsonl").read_text(), next((d / how).rglob("1.md")).read_text()]
        assert '["BRCA1", "IL6"]' in got["fork"][0] and '["BRCA1", "IL6"]' not in got["fork"][1] and "gapdh" in got["fork"][2]
        assert got["fork"] == got["spawn"]
    print("ok")


if __name__ == "__main__":
    main()
