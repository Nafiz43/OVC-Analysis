#!/usr/bin/env python3
"""Extract actionable recommendations tied to a fixed gene list from PDF articles (OpenAI).

    python article_findings_analysis.py [--papers DIR] [--genes-file genes.txt] [--model gpt-4.1-mini] [--limit N]

Per PDF: Markdown text (react-gpt read_pdf) -> cut at "References" -> first --word-cap words
-> LLM through react-gpt ModelClient in JSON mode (replies cached in llm-cache/).
Only recommendations whose impacted genes are in the gene list are kept.
Outputs in code/data/actionable-results/ (written row by row; reruns skip PDFs
that already have a valid JSON):
    <pdf stem>.json                                   parsed model reply
    md/<pdf stem>.md                                  the capped text sent to the model
    actionable_recommendations_by_article.csv         Article Title, Publication Year, Actionable Recommendation, Impacted Genes
    article_actionable_recommendations_summary.csv    one row per article
The first CSV feeds build_gene_recommendation_network.py.
Default gene list: the 65 good-prognosis genes below. --genes-file takes one symbol per line.
"""
import argparse
import csv
import json
from pathlib import Path

from react_gpt.text import cap_words, extract_year_from_text, truncate_at_references

from ovc_common import GENE_RESULTS_DIR, PAPERS_DIR, llm_client, pdf_text

GOOD_PROGNOSIS_GENES = [
    "FXR2", "EIF4A1", "HSP90B3P", "TUBBP6", "NACA2", "EIF5AL1", "NPIP", "RACGAP1P",
    "DYNC1I2", "KDM3B", "EEA1", "POTEE", "KIAA1751", "TTF1", "GBAP1", "MTX1", "ACPP",
    "RPL19P12", "PSMD14", "PPIG", "C17orf74", "CCDC112", "BBS5", "LEMD2", "SMURF1",
    "SPDYE3", "PCDP1", "CAPN5", "HIST2H2AC", "NUP214", "GPN3", "SS18", "WDR60",
    "C18orf21", "DVL2", "RNASEK", "TEX11", "LRRC37A3", "CDKN2AIPNL", "LSMD1", "WBP11P1",
    "ICT1", "TOR1B", "EPHB2", "PHKA2", "CLK2P", "CLPP", "CYB5D1", "MED31", "ITPR2",
    "ATP5L2", "CRYBG3", "MPDU1", "UBR3", "ORC2L", "LARS2", "GTF2F1", "ZNF511", "SSB",
    "RBM41", "GPR123", "CHCHD3", "GLRX3", "PELP1", "C17orf81",
]


def make_prompt(article_text: str, genes) -> str:
    return f"""
You are an expert biomedical literature analyst.

Extract actionable recommendations tied to the following gene list:

{", ".join(genes)}

An actionable recommendation means a concrete suggested action
(e.g., therapeutic targeting, biomarker use, monitoring strategy,
experimental manipulation, or clinical decision) involving one or
more genes from the list.

Return ONLY JSON:

{{
 "article_title":"",
 "publication_year":"",
 "recommendations":[
   {{
     "actionable_recommendation":"",
     "impacted_genes":["GENE1","GENE2"],
     "evidence_excerpt":""
   }}
 ],
 "notes":""
}}

Rules:
- impacted_genes must come from the provided gene list
- ignore descriptive findings
- do not hallucinate
- JSON only

Article:
{article_text}
"""


def append_row(path: Path, row, header):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def read_rows(path: Path):
    """Data rows of a CSV written by append_row (no header), or [] if it does not exist."""
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))[1:]


def done(json_path: Path) -> bool:
    try:
        return isinstance(json.loads(json_path.read_text(encoding="utf-8")), dict)
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers", type=Path, default=PAPERS_DIR / "biomarkers")
    ap.add_argument("--out", type=Path, default=GENE_RESULTS_DIR)
    ap.add_argument("--genes-file", type=Path, help="one gene symbol per line (default: built-in 65 genes)")
    ap.add_argument("--model", default="openai:gpt-4.1-mini",
                    help="openai:<m>, anthropic:<m>, or a bare Ollama model name")
    ap.add_argument("--word-cap", type=int, default=10_000)
    ap.add_argument("--limit", type=int, help="process at most N new PDFs")
    a = ap.parse_args()

    genes = a.genes_file.read_text().split() if a.genes_file else GOOD_PROGNOSIS_GENES
    gene_set = set(genes)
    (a.out / "md").mkdir(parents=True, exist_ok=True)
    rec_csv = a.out / "actionable_recommendations_by_article.csv"
    sum_csv = a.out / "article_actionable_recommendations_summary.csv"

    client = llm_client(a.out / "llm-cache")
    client.preflight([a.model])
    seen_recs = {tuple(r) for r in read_rows(rec_csv)}      # reruns after a crash must not duplicate rows
    seen_articles = {r[-1] for r in read_rows(sum_csv)}     # keyed by JSON path
    todo = [p for p in sorted(a.papers.glob("*.pdf")) if not done(a.out / f"{p.stem}.json")]
    print(f"{len(todo)} PDFs to process, {len(genes)} target genes")
    for pdf in todo[: a.limit]:
        try:
            print(f"Processing: {pdf.name}")
            raw, title = pdf_text(pdf)
            text = truncate_at_references(raw)
            capped = cap_words(text, a.word_cap)
            year = extract_year_from_text(text)
            (a.out / "md" / f"{pdf.stem}.md").write_text(f"# {title}\n\n{capped}", encoding="utf-8")

            parsed = client.ask(a.model, "You extract biomedical recommendations.\n" + make_prompt(capped, genes),
                                "json", schema=None)   # plain JSON mode; the prompt gives the shape
            json_path = a.out / f"{pdf.stem}.json"

            recs = parsed.get("recommendations") if isinstance(parsed.get("recommendations"), list) else []
            kept, art_genes = 0, set()
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                text_r = str(rec.get("actionable_recommendation", "")).strip()
                hit = [str(g).strip() for g in (rec.get("impacted_genes") or []) if str(g).strip() in gene_set]
                if text_r and hit:
                    kept += 1
                    art_genes.update(hit)
                    row = [title, year, text_r, ", ".join(hit)]
                    if tuple(row) not in seen_recs:
                        append_row(rec_csv, row, ["Article Title", "Publication Year", "Actionable Recommendation", "Impacted Genes"])
                        seen_recs.add(tuple(row))
            if str(json_path) not in seen_articles:
                append_row(sum_csv, [title, year, kept, ", ".join(sorted(art_genes)), str(json_path)],
                           ["Article Title", "Publication Year", "Valid Recommendation Count",
                            "Impacted Genes", "JSON Path"])
            # The JSON marks the PDF as done, so it is written only after its rows.
            json_path.write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"Error processing {pdf.name}: {e}")


if __name__ == "__main__":
    main()
