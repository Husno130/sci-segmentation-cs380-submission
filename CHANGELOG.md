# Changelog

All notable changes to the SCI lesion segmentation and biomarker project are documented here.

## v1.0 — Final submission (2026-12-26)

- Completed full training and evaluation pipeline on all six public dataset groups.
- Final report (9 pages, DOCX + PDF): data, system architecture, model designs, training details,
  results (cord, MS lesion, SCI adaptation, biomarkers, resources, ODC-SCI MLP, OpenNeuro,
  prototype), discussion/limitations, required project characteristics and references.
- Final presentation (12 slides, PPTX + PDF) for the final demonstration.
- Added modular dataset scripts: `scripts/build_manifest.py`, `scripts/verify_datasets.py`,
  `scripts/rebuild_sciseg_references.py`.
- Included executed training notebooks (`notebooks/01_SCI_Segmentation_EndToEnd.ipynb`,
  `notebooks/02_SCI_Adaptation.ipynb`) and PDF previews in `docs/notebooks/`.
- Included Streamlit prototype (`streamlit_app.py`) with precomputed demo cases in `demo/`,
  a launcher (`run_app.sh`), prototype requirements (`requirements-app.txt`) and a prepared local
  virtual environment (`.venv/`, not tracked in git).
- Corrected SCIsegV2 reference generation: SCT 7.4 writes separate cord (`_sc_seg`) and lesion
  (`_lesion_seg`) files; both are combined into 3-class masks (0 background, 1 cord, 2 lesion,
  lesion overrides cord). All SCI adaptation models were trained/evaluated against this reference.
- Initialised Git repository with clean history; added `.gitignore`, `CHANGELOG.md`, `README.md`,
  and `submission/` folder containing the report and code zip.

## v0.1 — Initial pipeline (2026-12-18)

- Data preparation, dataset verification and manifests for all six public dataset groups.
- End-to-end notebook covering preprocessing (RPI, 1 mm isotropic, z-score, 64×96 cord crops,
  16×64×64 3D patches), patient-level splits, models (2D U-Net, Attention U-Net, multi-channel
  2D U-Net, nnU-Net-style 2D, 3D U-Net, tabular MLP), losses, augmentation, evaluation metrics,
  biomarker extraction, SCIsegV2 baseline and Streamlit prototype generator.
