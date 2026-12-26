#!/usr/bin/env python3
"""Build SCIsegV2 3-class reference masks and cached crops for the 12 SCI subjects.

Spinal Cord Toolbox (v7.4) `sct_deepseg lesion_sci_t2 -i img -o out.nii.gz` writes TWO binary files:
    <out base>_sc_seg.nii.gz      -> spinal cord
    <out base>_lesion_seg.nii.gz  -> intramedullary lesion
This script combines both files into the 3-class convention used by the project:
    0 = background, 1 = cord, 2 = lesion (lesion overrides cord),
then re-crops the mask into `outputs/cache/instr_SCI_*.npz` (`sciseg` array) and rewrites
`outputs/tables/sciseg_inference.csv`.

Usage:
    python scripts/rebuild_sciseg_references.py --root /path/to/SCI_Segmentation_Final
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import nibabel as nib
import nibabel.processing
import numpy as np

TARGET_SPACING = 1.0
PATCH_H = 64
PATCH_W = 96


def safe_id(s) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def reorient_rpi(img):
    cur = nib.orientations.io_orientation(img.affine)
    targ = nib.orientations.axcodes2ornt(("R", "P", "I"))
    return img.as_reoriented(nib.orientations.ornt_transform(cur, targ))


def resample_nifti_pair(img_path, mask_path=None, target=TARGET_SPACING):
    img = reorient_rpi(nib.load(str(img_path)))
    zooms = np.abs(img.header.get_zooms()[:3]).astype(float)
    if zooms.min() >= target * 0.99 and zooms.max() <= target * 1.01:
        data = np.asanyarray(img.dataobj).astype(np.float32)
        affine = img.affine
        shape = img.shape[:3]
    else:
        out = nib.processing.resample_to_output(img, voxel_sizes=(target, target, target), order=1)
        data = np.asanyarray(out.dataobj).astype(np.float32)
        affine = out.affine
        shape = out.shape[:3]
    mask = None
    if mask_path is not None:
        m = reorient_rpi(nib.load(str(mask_path)))
        m = nib.processing.resample_from_to(m, (shape, affine), order=0)
        mask = np.asanyarray(m.dataobj).astype(np.int16)
    return data, mask, affine, shape


def crop_around_cord(vol, mask_bin, patch_lr=PATCH_H, patch_ap=PATCH_W, z_margin=2):
    # vol/mask shape: (X=LR, Y=AP, Z=SI)
    mask_bin = mask_bin.astype(bool)
    zs = np.where(mask_bin.any(axis=(0, 1)))[0]
    if len(zs) == 0:
        zs = np.arange(vol.shape[2] // 3, 2 * vol.shape[2] // 3)
    z0 = max(0, int(zs.min()) - z_margin)
    z1 = min(vol.shape[2], int(zs.max()) + z_margin + 1)
    idx = np.argwhere(mask_bin[:, :, z0:z1] > 0)
    if len(idx) == 0:
        cx, cy = vol.shape[0] / 2.0, vol.shape[1] / 2.0
    else:
        cx, cy = float(idx[:, 0].mean()), float(idx[:, 1].mean())
    pv, pm = vol, mask_bin
    if pv.shape[0] < patch_lr:
        pt = patch_lr - pv.shape[0]
        pl, pr = pt // 2, pt - pt // 2
        pv = np.pad(pv, ((pl, pr), (0, 0), (0, 0)), mode="constant")
        pm = np.pad(pm, ((pl, pr), (0, 0), (0, 0)), mode="constant")
        cx += pl
    if pv.shape[1] < patch_ap:
        pt = patch_ap - pv.shape[1]
        pl, pr = pt // 2, pt - pt // 2
        pv = np.pad(pv, ((0, 0), (pl, pr), (0, 0)), mode="constant")
        pm = np.pad(pm, ((0, 0), (pl, pr), (0, 0)), mode="constant")
        cy += pl
    x0 = int(round(cx - patch_lr / 2.0))
    y0 = int(round(cy - patch_ap / 2.0))
    x0 = max(0, min(x0, pv.shape[0] - patch_lr))
    y0 = max(0, min(y0, pv.shape[1] - patch_ap))
    vc = pv[x0:x0 + patch_lr, y0:y0 + patch_ap, z0:z1]
    mc = pm[x0:x0 + patch_lr, y0:y0 + patch_ap, z0:z1]
    vc = np.transpose(vc, (2, 0, 1))  # (nz, LR, AP)
    mc = np.transpose(mc, (2, 0, 1))
    return vc.astype(np.float16), mc.astype(np.uint8), {"x0": x0, "y0": y0, "z0": z0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="SCI_Segmentation_Project root")
    args = ap.parse_args()
    root = args.root.resolve()
    DATA = root / "data"
    OUT = root / "outputs"
    CACHE = OUT / "cache"
    PRED = OUT / "predictions" / "sciseg"
    TAB = OUT / "tables"
    TAB.mkdir(parents=True, exist_ok=True)

    # SCI subjects (group == SCI) directly from data folders
    sci_root = DATA / "instrumented_sci_mri" / "SCI"
    subjects = sorted(p.name for p in sci_root.iterdir() if p.is_dir())
    print("SCI subjects:", len(subjects))

    rows = []
    for folder_name in subjects:
        sid = f"SCI/{folder_name}"
        safe = safe_id(sid)
        folder = sci_root / folder_name
        raw_sc = PRED / f"{safe}_sciseg_raw_sc_seg.nii.gz"
        raw_les = PRED / f"{safe}_sciseg_raw_lesion_seg.nii.gz"
        mapped_p = PRED / f"{safe}_sciseg_mapped.nii.gz"
        if not (raw_sc.exists() and raw_les.exists()):
            print(f"  WARN missing raw SCIseg files for {sid}")
            continue
        gt_img = nib.load(str(folder / "KMK_seg_T2space.nii"))

        def _load_on_gt(p):
            im = nib.load(str(p))
            if im.shape[:3] != gt_img.shape[:3] or not np.allclose(im.affine, gt_img.affine, atol=1e-2):
                im = nib.processing.resample_from_to(im, (gt_img.shape[:3], gt_img.affine), order=0)
            return np.asanyarray(im.dataobj) > 0

        sc = _load_on_gt(raw_sc)
        les = _load_on_gt(raw_les)
        mapped = np.zeros(sc.shape, dtype=np.uint8)
        mapped[sc] = 1
        mapped[les] = 2  # lesion overrides cord
        m_img = nib.Nifti1Image(mapped, gt_img.affine)
        m_img.set_data_dtype(np.uint8)
        nib.save(m_img, str(mapped_p))

        # ---- refresh cached crop ----
        _, lab2, aff2, shape2 = resample_nifti_pair(folder / "MAVT2N4.nii", folder / "KMK_seg_T2space.nii")
        cord2 = lab2 > 0
        mimg = reorient_rpi(nib.load(str(mapped_p)))
        mimg = nib.processing.resample_from_to(mimg, (shape2, aff2), order=0)
        marr = np.asanyarray(mimg.dataobj).astype(np.uint8)
        sc_crop, _, meta = crop_around_cord(marr.astype(np.float16), cord2)
        sciseg = (sc_crop > 0).astype(np.uint8) * np.clip(sc_crop, 0, 2).astype(np.uint8)
        cp = CACHE / f"instr_{safe}.npz"
        d = dict(np.load(cp))
        # sanity: crop box must match the image cache box
        same_box = (int(d["x0"]) == meta["x0"] and int(d["y0"]) == meta["y0"] and int(d["z0"]) == meta["z0"])
        d["sciseg"] = sciseg
        np.savez(cp, **d)
        c1 = int((sciseg == 1).sum()); c2 = int((sciseg == 2).sum())
        rows.append({
            "subject_id": sid,
            "cord_vox": int(sc.sum()),
            "lesion_vox": int(les.sum()),
            "has_lesion": bool(les.any()),
            "raw_values": "sc_seg=1|lesion_seg=1",
            "wall_time_sec": np.nan,
            "peak_gpu_mem_mb": np.nan,
            "crop_cord_vox": c1,
            "crop_lesion_vox": c2,
            "crop_box_matches": bool(same_box),
        })
        print(f"  {sid:26s} cord={int(sc.sum()):6d} lesion={int(les.sum()):5d} | crop cord={c1:5d} lesion={c2:4d} box_match={same_box}")

    import csv
    out_csv = TAB / "sciseg_inference.csv"
    # write main columns expected by downstream + extras
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_csv, "rows:", len(rows))
    print("subjects with lesion:", sum(r["has_lesion"] for r in rows), "/", len(rows),
          "| total lesion vox in crops:", sum(r["crop_lesion_vox"] for r in rows))


if __name__ == "__main__":
    main()
