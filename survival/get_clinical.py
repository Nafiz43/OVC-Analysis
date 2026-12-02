"""Download TCGA-OV clinical covariates for the clinical baseline.

    python get_clinical.py          # -> data/clinical_ov_tcga.csv

Source: the TCGA BCR Biotab patient file for TCGA-OV from the NCI GDC
(nationwidechildrens.org_clinical_patient_ov.txt, open access). Columns written:
    PATIENT_ID
    age        age at diagnosis, years
    stage      FIGO stage as a number: IA 1.0, IB 1.33, IC 1.67, IIA 2.0 ... IIIC 3.67, IV 4.0
    grade      1 to 4 (GX and GB are missing)
    residual   largest residual nodule after surgery: 0 none, 1 = 1-10 mm, 2 = 11-20 mm, 3 = >20 mm
Missing values stay empty; survival_cv.py fills them with training-fold medians.
"""
import csv
import io
import json
import re
import urllib.request

from survival_cv import DATA

GDC = "https://api.gdc.cancer.gov"
RESIDUAL = {"No Macroscopic disease": 0, "1-10 mm": 1, "11-20 mm": 2, ">20 mm": 3}


def gdc_patient_file():
    query = {"filters": {"op": "and", "content": [
        {"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-OV"}},
        {"op": "=", "content": {"field": "data_format", "value": "BCR Biotab"}}]},
        "fields": "file_id,file_name", "format": "JSON", "size": "100"}
    req = urllib.request.Request(GDC + "/files", data=json.dumps(query).encode(), headers={"Content-Type": "application/json"})
    hits = json.load(urllib.request.urlopen(req, timeout=60))["data"]["hits"]
    fid = next(h["file_id"] for h in hits if h["file_name"] == "nationwidechildrens.org_clinical_patient_ov.txt")
    return urllib.request.urlopen(f"{GDC}/data/{fid}", timeout=120).read().decode()


def stage_number(s):
    m = re.match(r"Stage (IV|I{1,3})([ABC]?)$", s or "")
    if not m:
        return ""
    return round({"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] + {"": 0, "A": 0, "B": 1 / 3, "C": 2 / 3}[m.group(2)], 2)


def main():
    rows = list(csv.reader(io.StringIO(gdc_patient_file()), delimiter="\t"))
    head, data = rows[0], rows[3:]          # rows 1-2 are TCGA header descriptions
    col = {c: head.index(c) for c in ["bcr_patient_barcode", "age_at_initial_pathologic_diagnosis",
                                      "clinical_stage", "tumor_grade", "residual_disease_largest_nodule"]}
    out = DATA / "clinical_ov_tcga.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PATIENT_ID", "age", "stage", "grade", "residual"])
        for r in data:
            age = r[col["age_at_initial_pathologic_diagnosis"]]
            grade = r[col["tumor_grade"]]
            w.writerow([r[col["bcr_patient_barcode"]], age if age.isdigit() else "",
                        stage_number(r[col["clinical_stage"]]),
                        grade[1] if re.fullmatch(r"G[1-4]", grade) else "",
                        RESIDUAL.get(r[col["residual_disease_largest_nodule"]], "")])
    print(f"{len(data)} patients -> {out}")


if __name__ == "__main__":
    main()
