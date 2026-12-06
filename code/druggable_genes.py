#!/usr/bin/env python3
"""Gene-level druggability from a biomarker table (one row per biomarker, one column per cancer type).

    python druggable_genes.py --xlsx "Druggable Biomarkers.xlsx" [--out ../results/druggable_genes.csv]

The table names biomarkers ("BRCA1/2 and other HRR genes / HRD", "PD-L1", "FRα"), not genes, so
BIOMARKER_GENES maps each one to HGNC symbols by hand. Kind: "target" (the drug acts on the gene or
its product, or the gene's alteration selects the drug), "selection marker" (the gene's loss selects
a drug that acts elsewhere, e.g. dMMR -> checkpoint inhibitors), "negative marker" (the drug needs
the gene unaltered). Biomarkers with no gene (TMB-high) are skipped.
Output: one row per gene: gene, kind, biomarkers, ovarian (therapy text in the Ovarian column),
cancers (cancer types with a therapy entry).
"""
import argparse
from pathlib import Path

import pandas as pd

HRR_PROSTATE = "ATM BRIP1 BARD1 CDK12 CHEK1 CHEK2 FANCL PALB2 RAD51B RAD51C RAD51D RAD54L"   # olaparib label (PROfound)
BIOMARKER_GENES = {   # biomarker (first column of the table) -> (genes, kind)
    "MSI-H / dMMR": ("MLH1 MSH2 MSH6 PMS2", "selection marker"),
    "NTRK fusions": ("NTRK1 NTRK2 NTRK3", "target"),
    "RET fusions": ("RET", "target"),
    "BRAF V600E": ("BRAF", "target"),
    "HER2 overexpression (IHC 3+)": ("ERBB2", "target"),
    "BRCA1/2 and other HRR genes / HRD": ("BRCA1 BRCA2 " + HRR_PROSTATE, "selection marker"),
    "HER2 (ERBB2)": ("ERBB2", "target"),
    "PI3K / AKT / PTEN": ("PIK3CA AKT1 PTEN", "target"),
    "PD-L1": ("CD274", "target"),
    "TROP2": ("TACSTD2", "target"),
    "B7-H3": ("CD276", "target"),
    "KRAS G12C": ("KRAS", "target"),
    "NRG1 fusions": ("NRG1", "target"),
    "RAS (multi-RAS inhibition)": ("KRAS NRAS HRAS", "target"),
    "RAS wild-type (KRAS / NRAS)": ("KRAS NRAS", "negative marker"),
    "EGFR": ("EGFR", "target"),
    "ALK": ("ALK", "target"),
    "ROS1": ("ROS1", "target"),
    "MET exon 14 skipping": ("MET", "target"),
    "ER / PR": ("ESR1 PGR", "target"),
    "ESR1 mutations": ("ESR1", "target"),
    "PIK3CA": ("PIK3CA", "target"),
    "Androgen receptor": ("AR", "target"),
    "PSMA": ("FOLH1", "target"),
    "KIT mutations": ("KIT", "target"),
    "Folate receptor alpha (FRα)": ("FOLR1", "target"),
    "KRAS mutation (low-grade serous)": ("KRAS", "target"),
    "Claudin 18.2": ("CLDN18", "target"),
    "FGFR3 alterations": ("FGFR3", "target"),
    "Nectin-4": ("NECTIN4", "target"),
}
NO_GENE = {"TMB-high (≥10 mut/Mb)"}
# The HRR row's ovarian label means BRCA or an HRD score, not this gene list; the list is the prostate label.
ONLY_IN = {g: {"Prostate"} for g in HRR_PROSTATE.split()}
# cells that name no approved therapy ("Rare, no approval", "In trials", "Not useful", ...)
NO_THERAPY = r"no approval|not useful|not used|not required|in trials|early trials|investigational|limited role|^see |withdrawn|studied"
RANK = {"target": 0, "selection marker": 1, "negative marker": 2}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "results" / "druggable_genes.csv")
    a = ap.parse_args()
    t = pd.read_excel(a.xlsx).set_index("Biomarker")
    cancers = [c for c in t.columns if c not in ("Category", "AI / computational models used?", "Notes")]
    unknown = set(t.index) - set(BIOMARKER_GENES) - NO_GENE
    if unknown:
        raise SystemExit(f"Biomarkers without a gene mapping: {sorted(unknown)}")
    has = t[cancers].apply(lambda col: col.notna() & ~col.astype(str).str.contains(NO_THERAPY, case=False, regex=True))
    rows = {}
    for bm, (genes, kind) in BIOMARKER_GENES.items():
        r = t.loc[bm]
        for g in genes.split():
            e = rows.setdefault(g, {"gene": g, "kind": kind, "biomarkers": [], "ovarian": [], "cancers": set()})
            e["kind"] = min(e["kind"], kind, key=RANK.get)
            e["biomarkers"].append(bm)
            keep = ONLY_IN.get(g, set(cancers)) if bm.startswith("BRCA1/2") else set(cancers)
            if has.at[bm, "Ovarian"] and "Ovarian" in keep:
                e["ovarian"].append(f"{bm}: {r['Ovarian']}")
            e["cancers"] |= {c for c in cancers if has.at[bm, c] and c in keep}
    out = pd.DataFrame([{**e, "biomarkers": "; ".join(e["biomarkers"]), "ovarian": " | ".join(e["ovarian"]),
                         "cancers": ", ".join(c for c in cancers if c in e["cancers"])} for e in rows.values()])
    out.sort_values("gene").to_csv(a.out, index=False)
    print(f"{len(out)} genes ({out.kind.value_counts().to_dict()}), {(out.ovarian != '').sum()} with an ovarian therapy -> {a.out}")


if __name__ == "__main__":
    main()
