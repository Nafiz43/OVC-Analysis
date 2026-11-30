"""OVC paths plus thin glue to the react-gpt package, which holds the shared engines
(model calls, PDF reading, text cleanup, mention counts, explorer page).

Paths: everything defaults to code/data/ (git-ignored). Set OVC_DATA_DIR to use
another folder, for example a server copy of the data.
Keys:  OPENAI_API_KEY / ANTHROPIC_API_KEY from the environment or code/data/.env.
"""
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("OVC_DATA_DIR", CODE_DIR / "data"))
PAPERS_DIR = DATA_DIR / "papers"                                   # input PDFs, any sub-folders
MD_DIR = DATA_DIR / "actionable-articles-preprocessed"             # 1.md, 2.md ... from 00_pdf_preprocessor.py
RESULTS_DIR = DATA_DIR / "results"                                 # extraction CSVs
GENE_RESULTS_DIR = DATA_DIR / "actionable-results"                 # gene-targeted recommendations
HGSOC_DIR = DATA_DIR / "HGSOCDATA"                                 # gene lists + occurrence counts
NETS_DIR = CODE_DIR.parent / "nets"                                # published network HTML pages


def llm_client(cache_dir, **options):
    """react-gpt ModelClient. Replies are cached in cache_dir, so reruns are free.
    options: Config fields such as timeout, retries, num_ctx, num_predict, ollama_url."""
    from dotenv import load_dotenv
    from react_gpt.config import Config
    from react_gpt.models import ModelClient
    load_dotenv(DATA_DIR / ".env")
    host = os.getenv("OLLAMA_HOST")   # same variable Ollama uses, e.g. a GPU server's address
    if host and "ollama_url" not in options:
        options["ollama_url"] = host if "://" in host else "http://" + host
    return ModelClient(Config(corpus=str(CODE_DIR), output=str(cache_dir), models=[], **options))


def pdf_text(pdf_path):
    """(markdown text, title) of a PDF via react-gpt (pymupdf4llm, OCR fallback on macOS)."""
    from react_gpt.corpus import read_pdf
    pdf = read_pdf(Path(pdf_path))
    return pdf["text"], pdf["title"] or Path(pdf_path).stem
