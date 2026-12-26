# SCI Lesion Segmentation & Recovery-Biomarker Quantification

**Deep Learning for Automated Intramedullary Lesion Segmentation and Recovery-Biomarker Quantification in Spinal Cord Injury on T2-weighted MRI**

**Course:** CS380 — Artificial Neural Networks and Deep Learning  
**Instructor:** Lec. Qasim Safeer  
**Department / Semester:** AI-24 (A)

**Group members:**
- Husnain Haider — F24607004
- Alishba Shahzad — F24607022
- Memoona Rashid — F24607052

This repository is the complete project submission for automated spinal cord and intramedullary lesion segmentation on T2-weighted MRI, automated recovery-biomarker quantification (lesion volume, lesion length, ventral/dorsal tissue-bridge widths), and an interactive Streamlit prototype.

---

## 1. Quick start — run the Streamlit prototype

No GPU is needed to run the dashboard; the demo cases are included in `demo/`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-app.txt
.venv/bin/python -m streamlit run streamlit_app.py
```

or use the launcher:

```bash
./run_app.sh
```

Open the URL printed by Streamlit (default `http://localhost:8501`). The app loads demo cases `SCI/102` and `SCI/90` and shows interactive cord/lesion overlays (SCIsegV2 reference vs adapted model), a slice slider, and the automated biomarker panel with CSV download.

---

## 2. Project overview

- **Task:** 3-class segmentation (background / spinal cord / intramedullary lesion) on T2w MRI + automated MRI biomarkers.
- **Data:** six public dataset groups — Spine-Generic multi-centre T1w/T2w, cervical MS-lesion MRI, Instrumented SCI T1/T2w MRI, two OpenNeuro image-only datasets, and ODC-SCI clinical tables — plus the SCIsegV2 pre-trained baseline.
- **Models:** 2D U-Net, Attention U-Net, multi-channel 2D U-Net (T2w + cord-mask channel), nnU-Net-style residual 2D network with deep supervision, 3D U-Net, and a tabular MLP for ODC-SCI.
- **Transfer learning:** Spine-Generic cord → MS lesion → SCI adaptation; multi-channel models receive the cord mask as an additional input channel.
- **Outputs:** evaluation tables, figures, biomarkers, trained checkpoints, executed training notebooks, report and a functional Streamlit dashboard.

### Headline results

| Task | Best model / evaluation | Key metric |
|---|---|---|
| Spine-Generic cord segmentation (T2w) | 2D U-Net | Dice **0.939 ± 0.006**, RVE 0.051, ASD 0.304 mm |
| Spine-Generic cord segmentation (T1w) | 2D U-Net | Dice **0.965 ± 0.019** |
| Spine-Generic cord segmentation (3D) | 3D U-Net (1.40 M params) | Dice **0.917 ± 0.018** |
| MS lesion segmentation (true GT, 13 patients / 49 slices) | Multi-channel 2D U-Net | Lesion Dice **0.793**, cord Dice **0.946**, lesion F1 **0.932** |
| SCI adaptation (12 subjects, agreement vs corrected SCIsegV2 reference) | MS-pretrained multi-channel 2D U-Net (3 seeds) | Cord Dice **0.845**, lesion Dice **0.429**, lesion F1 **0.323** |
| SCI from-scratch baseline | SCI 2D U-Net | Cord Dice 0.832, lesion Dice **0.191** |
| ODC-SCI tabular recovery prediction (standalone, n=106) | 29→64→32→1 MLP | AUC **0.960**, F1 0.895, accuracy 0.852 |

The Instrumented SCI dataset has **no manual lesion masks**; all SCI lesion and biomarker metrics measure agreement with SCIsegV2 reference masks. The MS dataset has true lesion ground truth.

---

## 3. Repository structure

```text
.
├── README.md                          # this file
├── CHANGELOG.md                       # version history
├── requirements.txt                   # full training environment (PyTorch, MONAI, nibabel, ...)
├── requirements-app.txt               # prototype-only requirements (Streamlit, numpy, pandas, matplotlib)
├── environment.yml                    # conda environment definition for full training
├── run_app.sh                         # launcher for the Streamlit prototype
├── streamlit_app.py                   # interactive prototype (overlay + biomarker panel)
├── demo/                              # precomputed demo cases (2 npz + biomarkers_demo.csv)
├── configs/data.yaml                  # dataset paths and roles
├── manifests/                         # verified dataset inventories (CSV/JSON)
├── scripts/
│   ├── build_manifest.py              # scan data/ and regenerate manifests
│   ├── verify_datasets.py             # verify dataset links and manifest sanity
│   └── rebuild_sciseg_references.py   # combine SCT cord/lesion outputs into 3-class reference masks
├── notebooks/
│   ├── 01_SCI_Segmentation_EndToEnd.ipynb   # executed full training/evaluation pipeline
│   └── 02_SCI_Adaptation.ipynb              # executed SCI adaptation with corrected SCIsegV2 reference
├── src/                               # Python package layout (data/models/losses/evaluation/biomarkers/utils)
├── outputs/
│   ├── tables/                        # final metric tables (cord, MS lesion, SCI adaptation, resources, biomarkers, ODC, OpenNeuro)
│   ├── figures/                       # result figures (examples, curves, biomarker agreement, ROC, resource trade-off, ...)
│   ├── reports/                       # full results summary + best-model metadata
│   └── checkpoints/                   # trained model checkpoints (21 full-run .pt files, see Section 5)
├── docs/
│   ├── Proposal_CS380_SCI_Segmentation.docx
│   ├── SCI_Segmentation_Final_Report.docx / .pdf   # 9-page final project report
│   ├── figures/                       # report/slide figures
│   └── notebooks/                     # PDF previews of both executed notebooks + combined PDF
└── presentation/                      # 12-slide project presentation (PPTX + PDF)
```

Datasets and the large SCIsegV2 baseline weights are not stored in the repository; see Section 4.

---

## 4. Datasets and full training setup

### Datasets

Place the six public datasets under `data/` with these folder names (the scripts and notebooks use relative paths from `configs/data.yaml`):

| Staged folder | Dataset | Role |
|---|---|---|
| `data/spine_generic` | Spine-Generic multi-centre T1w/T2w (OpenNeuro ds002902, 267 subjects) | Cord pre-training / evaluation, T1w contrast, 3D U-Net |
| `data/cervical_ms_lesion` | Cervical spinal cord + MS-lesion MRI (Mendeley, 87 patients, 231 slices) | Lesion pre-training / evaluation with true masks |
| `data/instrumented_sci_mri` | Instrumented Spinal Cord T1/T2w MRI (Mendeley, 101 subjects: 50 Controls, 39 CSM, 12 SCI) | Cord domain-shift evaluation and SCI adaptation |
| `data/openneuro_whole_spine` | OpenNeuro ds005616 (15 usable T2w) | Qualitative generalisation |
| `data/openneuro_autozshim_t2` | OpenNeuro ds004068 (7 usable T2w) | Data diversity / inventory |
| `data/odc_neurological`, `data/odc_recovery` | ODC-SCI clinical tables | Standalone tabular MLP |

Verify the staged links/manifests:

```bash
python3 scripts/verify_datasets.py
# optional: regenerate manifests from data/
python3 scripts/build_manifest.py
```

### Full training environment

Create a Python 3.10 environment and install a CUDA PyTorch build for the GPU, then the remaining requirements:

```bash
conda create -n sci_seg python=3.10 -y
conda activate sci_seg
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

(or `conda env create -f environment.yml` then install the matching PyTorch build.)

The SCIsegV2 baseline uses Spinal Cord Toolbox 7.4 (`sct_deepseg lesion_sci_t2`). The official weights (230.5 MB, r20240729, `https://github.com/ivadomed/model_seg_sci/releases/tag/r20240729`) are not stored in the repository because of GitHub file-size limits; download the zip to `weights/sciseg/model_SCIsegV2_r20240729.zip` or let SCT fetch it with `sct_deepseg lesion_sci_t2 -install`. SCT writes two files (`*_sc_seg.nii.gz` cord and `*_lesion_seg.nii.gz` lesion); `scripts/rebuild_sciseg_references.py` combines them into the 3-class reference masks used by the project.

### Running the training notebooks

Open the notebooks in Jupyter and run `Kernel → Restart & Run All` on a machine with an NVIDIA GPU (RTX 3060/3070 or better, ≥ 6 GB VRAM) with the datasets under `data/`:

1. **`notebooks/01_SCI_Segmentation_EndToEnd.ipynb`** — preprocessing cache (RPI, 1 mm isotropic, z-score, 64×96 cord crops; 16×64×64 3D patches), patient-level splits, Spine-Generic cord 2D/3D models, T1w contrast, five MS-lesion models, SCIsegV2 baseline, metrics, biomarkers, ODC-SCI MLP, figures/tables and demo generation.
2. **`notebooks/02_SCI_Adaptation.ipynb`** — SCI adaptation on the 12 Instrumented SCI scans against the corrected SCIsegV2 reference: zero-shot evaluation, 4 2D variants × 3 seeds (42/43/44), SCI 3D U-Net, biomarker tables/figures and demo cases.

The executed notebooks with outputs are included in `notebooks/`; PDF previews are in `docs/notebooks/` (`01_EndToEnd_Training.pdf`, `02_SCI_Adaptation.pdf`, and `Training_Notebooks_Combined.pdf`). Training uses AdamW, cosine learning-rate decay, Dice + cross-entropy losses, augmentation (flips, ±12° rotation, 0.9–1.1 scaling, ±6% translation, Gaussian noise), patient-level splits and seeds 42/43/44 for the repeated SCI splits. Full training takes about 3–5 hours on an RTX 3060/3070 GPU.

---

## 5. Trained model checkpoints

All 21 full-run best checkpoints are stored in `outputs/checkpoints/` (PyTorch `state_dict` `.pt` files):

- **Cord segmentation (3):** `full_cord2d_sg_t2_best.pt`, `full_cord2d_sg_t1_best.pt`, `full_cord3d_sg_t2_best.pt`
- **MS lesion segmentation (5):** `full_ms_unet2d_scratch_best.pt`, `full_ms_unet2d_cordpretrained_best.pt`, `full_ms_attention2d_best.pt`, `full_ms_multichannel2d_best.pt`, `full_ms_nnunet_style2d_best.pt`
- **SCI adaptation (12 × 2D + 1 × 3D):** `full_sci_{unet2d_scratch,unet2d_msinit,attention_msinit,multichannel_msinit}_seed{42,43,44}_best.pt` and `full_sci3d_seed42_best.pt`

The matching architecture definitions are in the setup/model cells of the two notebooks (class names `UNet2D`, `AttentionUNet2D`, `NNUNetStyle2D`, `UNet3D`). Load a checkpoint with `torch.load(path, map_location=device)` and the matching `in_ch` / `base` configuration (2D base width 24, 3D base width 16; multi-channel models use `in_ch=2`). Model hyperparameters, parameter counts, training time, latency and GPU memory are in `outputs/tables/full_resource_table.csv`.

The external SCIsegV2 baseline weights are not included (see Section 4).

---

## 6. Results files

- `outputs/tables/full_table_cord.csv`, `full_table_ms_lesion.csv`, `full_table_sci_adaptation.csv` — main accuracy tables.
- `outputs/tables/full_resource_table.csv` — params, training time, latency and peak GPU memory.
- `outputs/tables/full_biomarkers.csv` — per-subject lesion volume, lesion length and tissue-bridge widths.
- `outputs/tables/full_odc_mlp_results.csv`, `full_openneuro_qualitative.csv` — additional experiments.
- `outputs/figures/` — example segmentations, training curves, biomarker agreement, resource trade-off, ROC and OpenNeuro figures.
- `outputs/reports/full_results_summary.md` — compact summary of all final tables.
- `docs/SCI_Segmentation_Final_Report.pdf` (and `.docx`) — 9-page final project report covering data, models, training, results, discussion, limitations and the five required project characteristics.
- `presentation/SCI_Segmentation_Presentation.pdf` (and `.pptx`) — 12-slide summary of the project (optional supporting material for the final demonstration).

The Streamlit prototype in `streamlit_app.py` uses the precomputed demo files in `demo/` (`SCI_102_SCI_ProcData.npz`, `SCI_90_SCI_ProcData.npz`, `biomarkers_demo.csv`). Blue overlay = spinal cord, red = lesion; predicted masks are shown next to the SCIsegV2 reference.

---

## 7. References

1. E. Naga Karthik et al., “SCIseg: Automatic segmentation of intramedullary lesions in spinal cord injury on T2-weighted MRI scans,” *Radiology: Artificial Intelligence*, 7(1):e240005, 2025.
2. E. Naga Karthik et al., “SCIsegV2: A universal tool for segmentation of intramedullary lesions in spinal cord injury,” arXiv:2407.17265, 2024.
3. F. Isensee et al., “nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation,” *Nature Methods*, 18:203–211, 2021.
4. O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional networks for biomedical image segmentation,” MICCAI, 2015.
5. O. Oktay et al., “Attention U-Net: Learning where to look for the pancreas,” arXiv:1804.03999, 2018.
6. J. Cohen-Adad et al., “Open-access quantitative MRI data of the spinal cord and reproducibility across participants, sites and manufacturers,” *Scientific Data*, 8:219, 2021.
7. A. Sharafi and K. Koch, “Dataset of instrumented spinal cord T1/T2-weighted MRI scans,” Mendeley Data, v1, 2024.
8. L. Maier-Hein et al., “Metrics Reloaded: Recommendations for image analysis validation,” *Nature Methods*, 21:195–212, 2024.
9. B. De Leener et al., “Spinal Cord Toolbox: An open-source framework for processing spinal cord MRI data,” *NeuroImage*, 150:395–408, 2017.
