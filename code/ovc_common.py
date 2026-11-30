"""Shared helpers for the literature-mining scripts in code/.

Paths: everything defaults to code/data/ (git-ignored). Set OVC_DATA_DIR to
use another folder, for example a server copy of the data.
LLM:   OpenAI calls read OPENAI_API_KEY from the environment or code/data/.env.
"""
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("OVC_DATA_DIR", CODE_DIR / "data"))
PAPERS_DIR = DATA_DIR / "papers"                                   # input PDFs, any sub-folders
MD_DIR = DATA_DIR / "actionable-articles-preprocessed"             # 1.md, 2.md ... from 00_pdf_preprocessor.py
RESULTS_DIR = DATA_DIR / "results"                                 # extraction CSVs
GENE_RESULTS_DIR = DATA_DIR / "actionable-results"                 # gene-targeted recommendations
HGSOC_DIR = DATA_DIR / "HGSOCDATA"                                 # gene lists + occurrence counts
NETS_DIR = CODE_DIR.parent / "nets"                                # published network HTML pages

_REF_HEADING_RE = re.compile(r"^\s*(references?|reference)\s*:?\s*$", flags=re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")


# ---------------- PDF text ----------------
def pdf_to_text(pdf_path) -> str:
    """Plain text of every page (pdfplumber)."""
    import pdfplumber
    with pdfplumber.open(str(pdf_path)) as pdf:
        return "\n\n".join(t for p in pdf.pages if (t := p.extract_text() or "").strip()).strip()


def pdf_metadata(pdf_path) -> Dict[str, Any]:
    import pdfplumber
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            return pdf.metadata or {}
    except Exception:
        return {}


def pdf_title(pdf_path, fallback_text: str = "") -> str:
    """PDF metadata title, else file name, else first text line."""
    meta = pdf_metadata(pdf_path)
    title = str(meta.get("Title") or meta.get("title") or "").strip()
    if title:
        return title
    if Path(pdf_path).stem:
        return Path(pdf_path).stem
    return next((l.strip()[:200] for l in fallback_text.splitlines() if l.strip()), "Untitled Article")


def pdf_year(pdf_path, fallback_text: str = "") -> str:
    """First 19xx/20xx year in PDF metadata, else in the first 80 text lines."""
    for v in pdf_metadata(pdf_path).values():
        if v and (m := _YEAR_RE.search(str(v))):
            return m.group(0)
    m = _YEAR_RE.search("\n".join(fallback_text.splitlines()[:80]))
    return m.group(0) if m else ""


def truncate_at_references(text: str) -> str:
    """Cut at the first stand-alone 'References' heading line."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if _REF_HEADING_RE.match(line):
            return "\n".join(lines[:i]).rstrip()
    return text


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def cap_words(text: str, cap: int) -> str:
    tokens = re.findall(r"\S+", text)
    return text if len(tokens) <= cap else " ".join(tokens[:cap])


# ---------------- LLM I/O ----------------
def parse_json_object(raw: Any) -> Dict[str, Any]:
    """Parse a JSON object from model output (code fences and stray text tolerated); {} on failure."""
    if isinstance(raw, dict):
        return raw
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.split("```json", 1)[-1] if "```json" in text else text.split("```", 1)[-1]
        text = text.split("```", 1)[0].strip()
    for candidate in (text, text[text.find("{"): text.rfind("}") + 1]):
        try:
            out = json.loads(candidate)
            if isinstance(out, dict):
                return out
        except Exception:
            pass
    return {}


def as_list(x: Any) -> List[str]:
    if x is None:
        return []
    return [str(i) for i in x if i is not None] if isinstance(x, list) else [str(x)]


def openai_chat(prompt: str, model: str, system: str, temperature: float = 0, json_mode: bool = False) -> str:
    """One chat completion; returns the message text."""
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(DATA_DIR / ".env")
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set (environment or code/data/.env).")
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    resp = OpenAI().chat.completions.create(
        model=model, temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}], **kw)
    return resp.choices[0].message.content


if __name__ == "__main__":   # self-check of the pure helpers
    assert parse_json_object('```json\n{"a": [1]}\n```') == {"a": [1]}
    assert parse_json_object('Sure! {"Genes": ["TP53"]} done') == {"Genes": ["TP53"]}
    assert parse_json_object("no json") == {}
    assert truncate_at_references("intro\nbody\nReferences\n1. x") == "intro\nbody"
    assert truncate_at_references("a reference genome") == "a reference genome"
    assert cap_words("a b  c d", 2) == "a b" and word_count("a b\nc") == 3
    assert as_list(None) == [] and as_list("x") == ["x"] and as_list(["a", None]) == ["a"]
    print("ok")
