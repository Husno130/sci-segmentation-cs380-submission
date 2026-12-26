#!/usr/bin/env python3
"""Verify project data links and manifest/sanity checks. Read-only."""
from __future__ import annotations

import csv
import json
import sys
import zipfile
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
MAN = PROJ / "manifests"

EXPECTED_LINKS = [
    "instrumented_sci_mri",
    "cervical_ms_lesion",
    "spine_generic",
    "openneuro_whole_spine",
    "openneuro_autozshim_t2",
    "odc_neurological",
    "odc_recovery",
]


def rows(name):
    with open(MAN / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("PASS " if cond else "FAIL ") + msg)
        ok &= bool(cond)

    for name in EXPECTED_LINKS:
        check((PROJ / "data" / name).exists(), f"data link exists: data/{name}")
    if not ok:
        print("Run: python scripts/build_manifest.py — or recreate the data symlinks.")
        return 1

    instr = rows("instrumented_sci_mri.csv")
    check(len(instr) == 101, f"Instrumented datasets items = {len(instr)} (expected 101)")
    usable = [r for r in instr if r["usable_cord_training"] == "True"]
    check(len(usable) >= 98, f"Instrumented usable cord-training subjects = {len(usable)} (expected >=98)")
    bad = [r["subject_id"] for r in instr if r["quality_flags"]]
    check(any("CSM/103_MY_ProcData" == s for s in bad), "CSM/103 anomaly flagged")
    check(any("CSM/13_MY_ProcData" == s for s in bad), "CSM/13 missing mask flagged")

    ms = rows("cervical_ms_slices.csv")
    msp = rows("cervical_ms_patients.csv")
    check(len(ms) == 231, f"MS slices = {len(ms)} (expected 231)")
    check(len(msp) == 87, f"MS patients = {len(msp)} (expected 87)")
    check(all(r["mask_values"] == "0|128|255" for r in ms), "All MS masks contain exactly 0/128/255")

    sg = rows("spine_generic_subjects.csv")
    check(len(sg) == 267, f"Spine-Generic subjects = {len(sg)} (expected 267)")
    check(all(r["usable"] == "True" for r in sg), "All Spine-Generic subjects usable (T1w/T2w + SC_seg labels)")

    ws = rows("openneuro_whole_spine_subjects.csv")
    az = rows("openneuro_autozshim_subjects.csv")
    check(len(ws) == 16 and sum(r["usable_t2w"] == "True" for r in ws) == 15,
          "whole-spine: 16 subjects / 15 usable (sub-unfErssm024 excluded)")
    check(len(az) == 8 and sum(r["usable_t2w"] == "True" for r in az) == 7,
          "autozshim: 8 subjects / 7 usable (sub-ZS041 excluded)")

    odc = rows("odc_sci_tables.csv")
    data_tables = {r["dataset_key"]: r for r in odc if r["role"] == "data"}
    check(data_tables.get("odc_neurological", {}).get("n_rows") == "61", "ODC neurological table = 61 rows")
    check(data_tables.get("odc_recovery", {}).get("n_rows") == "115", "ODC recovery table = 115 rows")

    wz = PROJ / "weights" / "sciseg" / "model_SCIsegV2_r20240729.zip"
    if wz.exists():
        try:
            with zipfile.ZipFile(wz) as z:
                badf = z.testzip()
            check(badf is None, f"SCIseg weights zip exists and is valid ({wz.stat().st_size/1e6:.1f} MB)")
        except Exception as e:
            check(False, f"SCIseg weights zip invalid: {e}")
    else:
        print("WARN SCIseg weights zip not found in weights/sciseg/")

    inv = MAN / "dataset_inventory.json"
    check(inv.exists() and json.loads(inv.read_text())["generated_at_utc"], "dataset_inventory.json valid")

    print("\nOVERALL:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
