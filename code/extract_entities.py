"""Extract one kind of entity from every PDF with an OpenAI model, one CSV row per article.

Replaces the old article_info_extractor_{biomarkers,actionables,env}.py, which
shared all code but the prompt (and the actionables/env versions wrote empty
columns because they read the biomarker JSON keys).

    python extract_entities.py --task biomarkers  [--papers DIR] [--model gpt-5-nano] [--limit N]
    python extract_entities.py --task actionables
    python extract_entities.py --task environment

Per PDF: Markdown text (react-gpt read_pdf) -> cut at "References" -> first --word-cap words
-> LLM through react-gpt ModelClient with a strict JSON schema (cached in results/llm-cache/).
Outputs in code/data/results/:
    <task>_extracted_entities.csv   File Name (path under --papers), Article Name, <task columns>, word counts
    raw/<task>/<path with / as __>.txt   parsed model reply; written last, so it marks a finished PDF
The biomarkers CSV feeds build_entity_networks.py and entity_stats.py.
To add a task: add an entry to TASKS with its prompt and JSON keys.
"""
import argparse
import csv
import json
from pathlib import Path

from react_gpt.text import cap_words, truncate_at_references, word_count

from ovc_common import PAPERS_DIR, RESULTS_DIR, llm_client, pdf_text

TASKS = {
    "biomarkers": {"keys": ["Proteins", "Genes", "DNA", "RNA", "Meth-RNA"], "prompt": """You are an expert biomedical text-mining system.
Your task is to carefully read a given article and extract the names of biological entities,
grouped into the following five categories.

Category Definitions (for guidance only; do not hallucinate):
1. DNA – The entire genetic blueprint; usually referred to as chromosomes or specific DNA regions.
2. Genes – Specific sequences of DNA that code for proteins or RNAs.
3. RNA – Transcribed copies of genes, usually messenger RNA (mRNA), but also includes other RNA types (lncRNA, tRNA, etc.).
4. Proteins – Functional molecules built from amino acids, encoded by genes.
5. Meth-RNA – RNA molecules or transcripts influenced by DNA methylation (epigenetic regulation) OR RNAs with direct methylation marks (e.g., m6A).

Instructions:
- Read the provided article carefully.
- Identify and extract all explicitly mentioned entities under these five categories.
- If an entity could fit more than one category (e.g., gene vs. protein), decide based on local context.
- Output the results strictly in valid JSON with the keys: DNA, Genes, RNA, Proteins, Meth-RNA.
- Do not include any explanations or text outside the JSON."""},
    "actionables": {"keys": ["Actionable_Recommendations"], "prompt": """# Actionable Recommendations Extraction Prompt

**You are an expert biomedical text-mining system.  
Your sole task is to read the provided article and extract all *actionable recommendations* explicitly stated in the text.**

## Definition (for guidance only; do not hallucinate)
**Actionable Recommendations** are statements that clearly indicate:
- a suggested action,  
- a proposed intervention,  
- a recommended change,  
- a step to take,  
- or a practical guideline.

These may apply to:
- clinical practice  
- public health  
- patient behavior  
- environmental or lifestyle changes  
- policy recommendations  
- research methods or future work that are *actionable*  

**Examples (do not include unless stated in the article):**
- “Increase physical activity to reduce risk…”  
- “Implement routine screening for…”  
- “Reduce exposure to…”  
- “Use X technique to improve Y…”  
- “Clinicians should consider…”  

## Instructions
- Read the article carefully.  
- Extract **only** recommendations that describe a concrete action to be taken.  
- Do **not** infer or rewrite; use the article’s wording.  
- Exclude statements that are:
  - purely descriptive  
  - background information  
  - non-actionable future research (“more studies are needed”)  

## Output Format
Return the output strictly as valid JSON:

```
{
  "Actionable_Recommendations": []
}
```

Do not output anything except this JSON."""},
    "environment": {"keys": ["Environmental_Factors"], "prompt": """You are an expert biomedical text-mining system.  
Your task is to carefully read a given scientific article and extract all *environmental factors* explicitly mentioned in the text.

## Definition (for guidance only; do not hallucinate)
**Environmental Factors** are external physical, chemical, behavioral, lifestyle, or contextual exposures that may influence health or biological outcomes. These may include:
- Pollutants (e.g., PM2.5, lead, pesticides)  
- Chemicals or toxins  
- Dietary exposures  
- Lifestyle factors (e.g., smoking, alcohol, exercise, sleep)  
- Environmental conditions (e.g., temperature, humidity, radiation)  
- Occupational or geographic exposures  
- Social or built-environment factors if explicitly mentioned  

## Instructions
- Read the provided article carefully.  
- Identify and extract *only* environmental factors explicitly referenced.  
- Do **not** extract genes, proteins, biomarkers, pathways, or other biological entities unless they are described as *environmental exposures*.  
- Avoid interpretation or inference; extract only what is explicitly stated.  
- Output the results strictly in valid JSON with the single key:

```
{
  "Environmental_Factors": []
}
```

- Do not include any explanations or text outside the JSON."""},
}
SYSTEM = "You are a careful, rigorous biomedical information extractor."


def schema_for(keys):
    """Strict JSON schema: every key is a list of strings."""
    return {"type": "object", "additionalProperties": False, "required": keys,
            "properties": {k: {"type": "array", "items": {"type": "string"}} for k in keys}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--papers", type=Path, default=PAPERS_DIR, help="folder searched recursively for PDFs")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    ap.add_argument("--model", default="openai:gpt-5-nano",
                    help="openai:<m>, anthropic:<m>, or a bare Ollama model name")
    ap.add_argument("--word-cap", type=int, default=10_000)
    ap.add_argument("--limit", type=int, help="process at most N new PDFs (for a trial run)")
    a = ap.parse_args()

    task = TASKS[a.task]
    raw_dir = a.out / "raw" / a.task
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = a.out / f"{a.task}_extracted_entities.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["File Name", "Article Name", *task["keys"],
                                    "Word Count (no-refs)", "Word Count (processed_cap)"])

    client = llm_client(a.out / "llm-cache")
    client.preflight([a.model])
    # Key every PDF by its path under --papers: the same file name can occur in two sub-folders.
    key = lambda p: str(p.relative_to(a.papers))
    marker = lambda p: raw_dir / (key(p).replace("/", "__") + ".txt")
    with open(csv_path, newline="", encoding="utf-8") as f:
        in_csv = {row["File Name"] for row in csv.DictReader(f)}
    todo = [p for p in sorted(a.papers.rglob("*.pdf")) if not marker(p).exists()]
    print(f"{len(todo)} PDFs to process -> {csv_path}")
    for pdf in todo[: a.limit]:
        try:
            print(f"=== {key(pdf)}")
            raw, title = pdf_text(pdf)
            text = truncate_at_references(raw)
            capped = cap_words(text, a.word_cap)
            parsed = client.ask(a.model, SYSTEM + "\n\n" + task["prompt"] + "\n\n### Article Content (verbatim):\n" + capped,
                                "json", schema=schema_for(task["keys"]))
            if key(pdf) not in in_csv:   # a crash after this row but before the marker must not duplicate it
                with open(csv_path, "a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow([key(pdf), title, *[", ".join(map(str, parsed[k])) for k in task["keys"]],
                                            word_count(text), word_count(capped)])
                in_csv.add(key(pdf))
            marker(pdf).write_text(json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8")   # written last
        except Exception as e:
            print(f"Error on {pdf.name}: {e}")


if __name__ == "__main__":
    main()
