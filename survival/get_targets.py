"""Download other TCGA-OV outcomes, so the panels can be tested on more than overall survival.

    python get_targets.py          # -> data/targets_ov_tcga.csv

Columns (one row per patient; empty = unknown):
    PFS_MONTHS, PFS_STATUS   progression-free survival (1 = progression)   cBioPortal ov_tcga_pan_can_atlas_2018
    DSS_MONTHS, DSS_STATUS   disease-specific survival (1 = dead with tumour)   same study
    platinum                 1 = resistant, 0 = sensitive ("Tooearly" is empty)   cBioPortal ov_tcga_pub
    subtype                  TCGA mRNA subtype: Differentiated, Immunoreactive, Mesenchymal,
                             Proliferative   GDC PanCanAtlas TCGASubtype.20170308.tsv
All sources are open access. Use them with --target pfs | dss | platinum | subtype in the panel scripts.
"""
import csv
import io
import json
import urllib.request

from survival_cv import DATA

CBIO = "https://www.cbioportal.org/api/studies/{}/clinical-data?clinicalDataType=PATIENT&projection=SUMMARY&pageSize=100000"
SUBTYPES = "https://api.gdc.cancer.gov/data/0f31b768-7f67-4fc4-abc3-06ac5bd90bf0"


def cbio(study):
    rows = {}
    for r in json.load(urllib.request.urlopen(CBIO.format(study), timeout=120)):
        rows.setdefault(r["patientId"], {})[r["clinicalAttributeId"]] = r["value"]
    return rows


def main():
    pan, pub = cbio("ov_tcga_pan_can_atlas_2018"), cbio("ov_tcga_pub")
    sub = {}
    for r in csv.DictReader(io.StringIO(urllib.request.urlopen(SUBTYPES, timeout=120).read().decode()), delimiter="\t"):
        if r["cancer.type"] == "OVCA" and r["Subtype_mRNA"] not in ("", "NA"):
            sub[r["pan.samplesID"][:12]] = r["Subtype_mRNA"]
    status = lambda v: v.split(":")[0] if v else ""
    out = DATA / "targets_ov_tcga.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PATIENT_ID", "PFS_MONTHS", "PFS_STATUS", "DSS_MONTHS", "DSS_STATUS", "platinum", "subtype"])
        for p in sorted(set(pan) | set(pub) | set(sub)):
            a, b = pan.get(p, {}), pub.get(p, {})
            w.writerow([p, a.get("PFS_MONTHS", ""), status(a.get("PFS_STATUS")), a.get("DSS_MONTHS", ""),
                        status(a.get("DSS_STATUS")), {"Resistant": 1, "Sensitive": 0}.get(b.get("PLATINUM_STATUS"), ""),
                        sub.get(p, "")])
    print(f"-> {out}")


if __name__ == "__main__":
    main()
