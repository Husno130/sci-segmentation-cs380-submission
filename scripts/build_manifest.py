#!/usr/bin/env python3
"""Scan all project datasets and write verified CSV/JSON manifests.

Run from anywhere:
    python scripts/build_manifest.py
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import struct
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

PROJ = Path(__file__).resolve().parents[1]
DATA = PROJ / "data"
MAN = PROJ / "manifests"
MAN.mkdir(exist_ok=True)

DTYPES = {
    2: "uint8", 4: "int16", 8: "int32", 16: "float32", 64: "float64",
    256: "int8", 512: "uint16", 768: "uint32",
}


def _header_from_bytes(h: bytes):
    dims = struct.unpack("<8h", h[40:56])
    dt = struct.unpack("<h", h[70:72])[0]
    pix = struct.unpack("<8f", h[76:108])
    vox = int(struct.unpack("<f", h[108:112])[0])
    shape = tuple(int(d) for d in dims[1:1 + dims[0]])
    zooms = tuple(round(float(z), 4) for z in pix[1:4])
    return shape, zooms, dt, vox


def nifti_header(path: Path):
    """Read the 348-byte NIfTI header from .nii or .nii.gz (without full decompression)."""
    if str(path).endswith(".gz"):
        with gzip.open(path, "rb") as f:
            h = f.read(352)
    else:
        with open(path, "rb") as f:
            h = f.read(352)
    if len(h) < 348:
        raise ValueError(f"not a valid NIfTI header: {path}")
    return _header_from_bytes(h)


def load_nifti_plain(path: Path) -> np.ndarray:
    """Load an uncompressed .nii file (used for the small Instrumented dataset masks)."""
    with open(path, "rb") as f:
        h = f.read(352)
    shape, _, dt, vox = _header_from_bytes(h)
    if dt not in DTYPES:
        raise ValueError(f"unsupported datatype {dt} in {path}")
    arr = np.fromfile(path, dtype=DTYPES[dt], offset=vox)
    return arr[: int(np.prod(shape))].reshape(shape)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path.relative_to(PROJ)} ({len(rows)} rows)")


# --------------------------------------------------------------------------
# 1. Instrumented Spinal Cord T1/T2w MRI
# --------------------------------------------------------------------------
def build_instrumented():
    root = DATA / "instrumented_sci_mri"
    rows = []
    for group_dir in sorted([p for p in root.iterdir() if p.is_dir()]):
        group = group_dir.name
        for sub in sorted(group_dir.iterdir()):
            if not sub.is_dir():
                continue
            t12 = sub / "t12t2.nii"
            t2 = sub / "MAVT2N4.nii"
            cord_p = sub / "KMK_seg_T2space.nii"
            lab_p = sub / "KMK_seg_T2space_labeled.nii"
            flags = []
            row = {
                "subject_id": f"{group}/{sub.name}",
                "group": group,
                "folder": sub.name,
                "t12t2": t12.exists(),
                "mavt2n4": t2.exists(),
                "cord_mask": cord_p.exists(),
                "level_mask": lab_p.exists(),
                "t2_bytes": t2.stat().st_size if t2.exists() else 0,
                "shape": "",
                "voxel_size_mm": "",
                "cord_voxels": "",
                "cord_binary": "",
                "n_levels": "",
                "labeled_voxels": "",
                "labeled_outside_cord": "",
                "labeled_missing_cord": "",
                "cord_label_iou": "",
                "level_centroids_monotonic": "",
                "level_values_consecutive": "",
                "usable_cord_training": False,
                "usable_level_analysis": False,
                "quality_flags": "",
                "notes": "",
            }
            if not t2.exists():
                flags.append("missing_t2")
            elif row["t2_bytes"] < 1_000_000:
                flags.append("tiny_t2_file")
            if not cord_p.exists():
                flags.append("missing_binary_cord_mask")
            if not lab_p.exists():
                flags.append("missing_level_mask")

            cord = labeled = None
            if cord_p.exists():
                cord = load_nifti_plain(cord_p)
                shape, zooms, _, _ = nifti_header(cord_p)
                row["shape"] = "x".join(map(str, shape))
                row["voxel_size_mm"] = "x".join(f"{z:g}" for z in zooms)
                cord_vals = np.unique(cord)
                binary = set(cord_vals.tolist()) <= {0, 1}
                row["cord_binary"] = binary
                row["cord_voxels"] = int((cord > 0).sum())
                if not binary:
                    flags.append("nonbinary_cord_mask")
                    row["notes"] += f"cord values={cord_vals.tolist()};"
                if row["cord_voxels"] == 0:
                    flags.append("empty_cord_mask")

            if lab_p.exists():
                labeled = load_nifti_plain(lab_p)
                lvals = np.unique(labeled)
                lvals = lvals[lvals != 0]
                row["n_levels"] = int(len(lvals))
                row["labeled_voxels"] = int((labeled > 0).sum())
                consecutive = (
                    len(lvals) > 0
                    and int(lvals.min()) == 1
                    and set(lvals.astype(int).tolist()) == set(range(1, len(lvals) + 1))
                )
                row["level_values_consecutive"] = consecutive
                if not consecutive and len(lvals) > 0:
                    flags.append("label_values_not_consecutive")
                    row["notes"] += f"level values={lvals.astype(int).tolist()};"
                # centroids along axis 0 should be strictly ordered with label order
                cents = []
                for v in lvals:
                    zs = np.where((labeled == v).any(axis=(1, 2)))[0]
                    if len(zs):
                        cents.append((float(zs.mean()), int(v)))
                cents.sort()
                mono = all(cents[i][0] <= cents[i + 1][0] + 1e-6 for i in range(len(cents) - 1))
                row["level_centroids_monotonic"] = mono
                if not mono:
                    flags.append("non_monotonic_levels")
                if cord is not None:
                    cb, lb = cord > 0, labeled > 0
                    inter = int((cb & lb).sum())
                    union = int((cb | lb).sum())
                    out = int((lb & ~cb).sum())
                    miss = int((cb & ~lb).sum())
                    cord_n = max(int(cb.sum()), 1)
                    iou = inter / max(union, 1)
                    row["labeled_outside_cord"] = out
                    row["labeled_missing_cord"] = miss
                    row["cord_label_iou"] = round(iou, 4)
                    miss_frac = miss / cord_n
                    if out > 0:
                        flags.append("labeled_outside_cord")
                    if out > 1000 or iou < 0.5:
                        flags.append("cord_label_spill_severe")
                    if miss_frac > 0.5:
                        flags.append("labeled_misses_cord_gt50pct")

            cord_ok = (
                t2.exists()
                and row["t2_bytes"] >= 1_000_000
                and cord_p.exists()
                and row["cord_binary"] is True
                and row["cord_voxels"] not in ("", 0)
            )
            row["usable_cord_training"] = bool(cord_ok)
            lab_ok = (
                cord_ok
                and lab_p.exists()
                and row["level_centroids_monotonic"] is True
                and row["level_values_consecutive"] is True
                and int(row["labeled_outside_cord"] or 0) <= 100
                and int(row["labeled_missing_cord"] or 0) <= 0.5 * max(int(row["cord_voxels"] or 0), 1)
            )
            row["usable_level_analysis"] = bool(lab_ok)
            row["quality_flags"] = ";".join(flags)
            rows.append(row)

    fields = list(rows[0].keys())
    write_csv(MAN / "instrumented_sci_mri.csv", rows, fields)
    return rows


# --------------------------------------------------------------------------
# 2. Cervical spinal cord + MS-lesion MRI (2D PNG slices)
# --------------------------------------------------------------------------
def build_ms():
    root = DATA / "cervical_ms_lesion"
    img_dir = root / "images" / "image"
    msk_dir = root / "ground truth masks" / "mask"
    imgs = {p.name: p for p in img_dir.glob("patient_*.png")}
    msks = {p.name: p for p in msk_dir.glob("patient_*.png")}
    assert set(imgs) == set(msks), "image/mask filenames do not match"
    rows = []
    patients = defaultdict(lambda: {"n_slices": 0, "lesion_px": 0, "cord_px": 0})
    for name in sorted(imgs):
        im = Image.open(imgs[name])
        m = Image.open(msks[name])
        if im.size != m.size:
            raise ValueError(f"size mismatch {name}: {im.size} vs {m.size}")
        a = np.array(m)
        vals = set(np.unique(a).tolist())
        les = int((a == 128).sum())
        cord = int((a == 255).sum())
        pid = name.rsplit("_slice_", 1)[0]
        patients[pid]["n_slices"] += 1
        patients[pid]["lesion_px"] += les
        patients[pid]["cord_px"] += cord
        rows.append({
            "slice_id": name[:-4],
            "patient_id": pid,
            "image_relpath": f"images/image/{name}",
            "mask_relpath": f"ground truth masks/mask/{name}",
            "width": im.size[0],
            "height": im.size[1],
            "image_mode": im.mode,
            "mask_values": "|".join(str(v) for v in sorted(vals)),
            "lesion_px": les,
            "cord_px": cord,
            "lesion_fraction_of_cord_plus_lesion": round(les / max(les + cord, 1), 4),
        })
    write_csv(MAN / "cervical_ms_slices.csv", rows, list(rows[0].keys()))
    prow = []
    for pid in sorted(patients, key=lambda s: int(s.split("_")[1])):
        d = patients[pid]
        prow.append({
            "patient_id": pid,
            "n_slices": d["n_slices"],
            "lesion_px": d["lesion_px"],
            "cord_px": d["cord_px"],
            "lesion_fraction_of_cord_plus_lesion": round(d["lesion_px"] / max(d["lesion_px"] + d["cord_px"], 1), 4),
        })
    write_csv(MAN / "cervical_ms_patients.csv", prow, list(prow[0].keys()))
    return rows, prow


# --------------------------------------------------------------------------
# 3. Spine-Generic multi-subject
# --------------------------------------------------------------------------
def build_spine_generic():
    root = DATA / "spine_generic"
    rows = []
    for sub_dir in sorted(p for p in root.glob("sub-*") if p.is_dir()):
        sid = sub_dir.name
        t2 = sub_dir / "anat" / f"{sid}_T2w.nii.gz"
        t1 = sub_dir / "anat" / f"{sid}_T1w.nii.gz"
        l2 = root / "derivatives" / "labels" / sid / "anat" / f"{sid}_T2w_label-SC_seg.nii.gz"
        l1 = root / "derivatives" / "labels" / sid / "anat" / f"{sid}_T1w_label-SC_seg.nii.gz"
        flags = []
        shape_s = zooms_s = ""
        shape_match = ""
        if t2.exists():
            shape, zooms, _, _ = nifti_header(t2)
            shape_s = "x".join(map(str, shape))
            zooms_s = "x".join(f"{z:g}" for z in zooms)
        else:
            flags.append("missing_T2w")
        if not t1.exists():
            flags.append("missing_T1w")
        if not l2.exists():
            flags.append("missing_T2w_SC_seg")
        else:
            lshape, _, _, _ = nifti_header(l2)
            shape_match = (lshape == shape) if t2.exists() else ""
            if shape_match is False:
                flags.append("T2w_label_shape_mismatch")
        if not l1.exists():
            flags.append("missing_T1w_SC_seg")
        rows.append({
            "subject_id": sid,
            "t2w_relpath": t2.relative_to(root).as_posix() if t2.exists() else "",
            "t1w_relpath": t1.relative_to(root).as_posix() if t1.exists() else "",
            "t2w_sc_seg_relpath": l2.relative_to(root).as_posix() if l2.exists() else "",
            "t1w_sc_seg_relpath": l1.relative_to(root).as_posix() if l1.exists() else "",
            "t2w_shape": shape_s,
            "t2w_voxel_size_mm": zooms_s,
            "t2w_label_shape_match": shape_match,
            "usable": (not flags),
            "quality_flags": ";".join(flags),
        })
    write_csv(MAN / "spine_generic_subjects.csv", rows, list(rows[0].keys()))
    return rows


# --------------------------------------------------------------------------
# 4. OpenNeuro datasets
# --------------------------------------------------------------------------
def _openneuro_rows(root: Path, require_t1: bool):
    rows = []
    for sub_dir in sorted(p for p in root.glob("sub-*") if p.is_dir()):
        sid = sub_dir.name
        anat = sub_dir / "anat"
        t1 = anat / f"{sid}_T1w.nii.gz"
        t2 = anat / f"{sid}_T2w.nii.gz"
        t1_bytes = t1.stat().st_size if t1.exists() else 0
        t2_bytes = t2.stat().st_size if t2.exists() else 0
        notes = []
        if t1.exists() and t1_bytes == 0:
            notes.append("0-byte T1w")
        if not t1.exists():
            notes.append("no T1w")
        if not t2.exists():
            notes.append("no T2w")
        elif t2_bytes == 0:
            notes.append("0-byte T2w")
        usable = t2_bytes > 0 and ((t1_bytes > 0) if require_t1 else True)
        rows.append({
            "subject_id": sid,
            "t1w_bytes": t1_bytes,
            "t2w_bytes": t2_bytes,
            "usable_t2w": usable,
            "notes": "; ".join(notes),
        })
    return rows


def build_openneuro():
    ws = _openneuro_rows(DATA / "openneuro_whole_spine", require_t1=True)
    write_csv(MAN / "openneuro_whole_spine_subjects.csv", ws, list(ws[0].keys()))
    az = _openneuro_rows(DATA / "openneuro_autozshim_t2", require_t1=False)
    write_csv(MAN / "openneuro_autozshim_subjects.csv", az, list(az[0].keys()))
    return ws, az


# --------------------------------------------------------------------------
# 5. ODC-SCI tables
# --------------------------------------------------------------------------
def build_odc():
    rows = []
    roots = {
        "odc_neurological": ("ODC-SCI neurological measurements for clinical risk prediction", DATA / "odc_neurological"),
        "odc_recovery": ("ODC-SCI recovery-related outcomes", DATA / "odc_recovery"),
    }
    for key, (name, root) in roots.items():
        for p in sorted(root.glob("*.csv")):
            with open(p, newline="", encoding="utf-8-sig", errors="replace") as f:
                r = list(csv.reader(f))
            role = "dictionary" if "dict" in p.name.lower() else "data"
            rows.append({
                "dataset_key": key,
                "proposal_name": name,
                "file": p.name,
                "role": role,
                "n_rows": len(r) - 1 if r else 0,
                "n_columns": len(r[0]) if r else 0,
            })
        for p in sorted(root.glob("*.pdf")):
            rows.append({
                "dataset_key": key,
                "proposal_name": name,
                "file": p.name,
                "role": "pdf_documentation",
                "n_rows": "",
                "n_columns": "",
            })
    write_csv(MAN / "odc_sci_tables.csv", rows, list(rows[0].keys()))
    return rows


def _dir_stats(path: Path):
    n = 0
    b = 0
    for dp, _, fns in os.walk(path):
        for fn in fns:
            fp = Path(dp) / fn
            try:
                if fp.is_file():
                    n += 1
                    b += fp.stat().st_size
            except OSError:
                pass
    return n, b


def build_inventory(instr, ms, ms_pat, sg, ws, az, odc):
    inv = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "project_root": str(PROJ),
        "datasets": {
            "instrumented_sci_mri": {
                "proposal_name": "Instrumented Spinal Cord T1/T2w MRI (Mendeley, CC BY 4.0)",
                "source_folder_original": "Dataset of Instrumented Spinal Cord T1T2-weighted MRI Scans",
                "project_data_path": "data/instrumented_sci_mri",
                "n_items": len(instr),
                "by_group": dict(Counter(r["group"] for r in instr)),
                "usable_cord_training": sum(1 for r in instr if r["usable_cord_training"]),
                "usable_level_analysis": sum(1 for r in instr if r["usable_level_analysis"]),
                "notes": "Contains T1/T2 images, binary cord masks and vertebral-level label masks. NO lesion ground-truth masks. See quality_flags in manifest.",
            },
            "cervical_ms_lesion": {
                "proposal_name": "Cervical spinal cord + MS-lesion MRI (Mendeley)",
                "source_folder_original": "Dataset for the Segmentation of Cervical Spinal Cord and Cervical MS Lesions",
                "project_data_path": "data/cervical_ms_lesion",
                "n_slices": len(ms),
                "n_patients": len(ms_pat),
                "mask_values": {"0": "background", "128": "lesion", "255": "spinal cord"},
                "notes": "2D axial PNG slices (320x250 or 320x270). Inner zips extracted in place.",
            },
            "spine_generic": {
                "proposal_name": "Spine-Generic (multi-centre T1w/T2w, Zenodo/open)",
                "source_folder_original": "data-multi-subject (OpenNeuro ds002902 v1.0.0)",
                "project_data_path": "data/spine_generic",
                "n_subjects": len(sg),
                "usable": sum(1 for r in sg if r["usable"]),
                "notes": "Full BIDS multi-subject dataset, 267 subjects with T1w/T2w and T2w/T1w SC_seg labels. Large (52 GB); prune to T2w + SC labels if disk-limited.",
            },
            "openneuro_whole_spine": {
                "proposal_name": "OpenNeuro spinal-cord datasets - whole-spine (ds005616)",
                "source_folder_original": "open_neuro(testing_data, T1)-20261218T055003Z-1-001/open_neuro(testing_data, T1)",
                "project_data_path": "data/openneuro_whole_spine",
                "n_subjects": len(ws),
                "usable_t2w": sum(1 for r in ws if r["usable_t2w"]),
                "notes": "Image-only (no masks). Exclude sub-unfErssm024 (0-byte T1w, no T2w).",
            },
            "openneuro_autozshim_t2": {
                "proposal_name": "OpenNeuro spinal-cord datasets - AutomatedZShimSpinalCord (ds004068)",
                "source_folder_original": "open_neuro(testing_data, T2)-20261218T055003Z-1-001/open_neuro(testing_data, T2)",
                "project_data_path": "data/openneuro_autozshim_t2",
                "n_subjects": len(az),
                "usable_t2w": sum(1 for r in az if r["usable_t2w"]),
                "notes": "Mostly fMRI z-shim study; image-only (no masks). Only 7 subjects have T2w (sub-ZS041 has none). 2 zero-byte bold files in sub-ZS041 are irrelevant.",
            },
            "odc_sci_neurological": {
                "proposal_name": "ODC-SCI public data sets - neurological measurements for clinical risk prediction",
                "source_folder_original": "neurological measurements for clinical risk prediction-20261218T055007Z-1-001/neurological measurements for clinical risk prediction",
                "project_data_path": "data/odc_neurological",
                "notes": "Tabular only (odc-sci_1282.csv, 61 rows x 67 cols). IDs SCI-NPxx; no patient-level link to MRI datasets.",
            },
            "odc_sci_recovery": {
                "proposal_name": "ODC-SCI public data sets - recovery-related outcomes",
                "source_folder_original": "recovery-related outcomes-20261218T074912Z-1-001/recovery-related outcomes",
                "project_data_path": "data/odc_recovery",
                "notes": "Tabular only (odc-sci_1479.csv, 115 rows x 458 cols). IDs studyid; no patient-level link to MRI datasets.",
            },
        },
        "missing": {
            "sciseg_weights": {
                "proposal_name": "SCIseg pre-trained weights (GitHub / Spinal Cord Toolbox)",
                "status": "downloaded_to_weights_dir" if (PROJ / "weights" / "sciseg" / "model_SCIsegV2_r20240729.zip").exists() else "missing",
                "url": "https://github.com/ivadomed/model_seg_sci/releases/download/r20240729/model_SCIsegV2_r20240729.zip",
                "sct_task": "sct_deepseg lesion_sci_t2",
            }
        },
    }
    with open(MAN / "dataset_inventory.json", "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=2)
    print("wrote manifests/dataset_inventory.json")


if __name__ == "__main__":
    instr = build_instrumented()
    ms, ms_pat = build_ms()
    sg = build_spine_generic()
    ws, az = build_openneuro()
    odc = build_odc()
    build_inventory(instr, ms, ms_pat, sg, ws, az, odc)
