# TailCD (Inference Release)

**From Spectral Extremes to Local Decisions: Conditional Ranking Transfer for Unsupervised Hyperspectral Change Detection**

> **Note:** This repository currently provides the **inference-only** implementation and frozen 33-parameter MLP weights (`weights/<scene>.npz`) for reproducing TailCD predictions and quantitative metrics on the five benchmark scenes. Training code will be released separately.

---

## 1. Repository Structure

```text
TailCD/
├── infer.py              # Standalone TailCD inference & evaluation script (no training code)
├── requirements.txt      # Minimal Python dependencies
├── weights/              # Frozen 33-parameter MLP weights (full-window TailCD, seed 0)
│   ├── Farm.npz
│   ├── C390.npz          # Hermiston
│   ├── River.npz
│   ├── Bay_Area.npz
│   └── Santa_Barbara.npz
└── README.md
```

---

## 2. Environment Setup

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

Minimal dependencies:
- `numpy>=1.24`
- `scipy>=1.10`
- `scikit-image>=0.21`

---

## 3. Download Preprocessed Data

Download the preprocessed 16-group spectral means and evaluation masks (~104 MB total compressed, ~160 MB extracted) from Google Drive:

- **Google Drive folder (`TailCD_Data`):** [https://drive.google.com/drive/folders/1lcie2tlMqLlig2BfWzD8mVcOXesik1dI](https://drive.google.com/drive/folders/1lcie2tlMqLlig2BfWzD8mVcOXesik1dI)

Files in the folder:
- `TailCD_Hyperion.zip` (`Farm`, `C390`, `River` + labels)
- `TailCD_BayArea.zip` (`Bay_Area` + labels)
- `TailCD_SantaBarbara_T1.zip` (`Santa_Barbara/x.npy` + labels)
- `TailCD_SantaBarbara_T2.zip` (`Santa_Barbara/y.npy`)

Extract all four zip archives into the repository root so the layout matches:

```text
TailCD/
└── data/
    ├── Farm_bands.npz
    ├── C390_bands.npz
    ├── River_bands.npz
    ├── Bay_Area_bands.npz
    ├── Santa_Barbara/
    │   ├── x.npy
    │   └── y.npy
    └── labels/
        ├── Farm/{gt.npy, eval_mask.npy}
        ├── C390/{gt.npy, eval_mask.npy}
        ├── River/{gt.npy, eval_mask.npy}
        ├── Bay_Area/{gt.npy, eval_mask.npy}
        └── Santa_Barbara/{gt.npy, eval_mask.npy}
```

*(Note: `infer.py` also accepts `data/Santa_Barbara_bands.npz` directly.)*

---

## 4. Run Inference

### All five scenes (with evaluation)

```bash
python infer.py --data-dir data --weights-dir weights --out-dir outputs --eval
```

### Inference only (save binary masks & continuous scores without labels)

```bash
python infer.py --data-dir data --weights-dir weights --out-dir outputs
```

### Single scene

```bash
python infer.py --scenes River --eval
```

Outputs saved to `outputs/`:
- `<scene>_pred.npz`: binary change map (`pred`, `uint8`) and signed margin (`score`, `float32`)
- `summary.json`: quantitative metrics (with `--eval`) and scene statistics (`tau`, `l`, `h`, `delta`, `rho`, `gamma`, `bias`)

---

## 5. Reference Inference Results (Seed 0, Full-Window TailCD)

| Scene | Dataset Key | OA (%) | F1 (%) | $\kappa$ (%) | Precision (%) | Recall (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Farmland | `Farm` | 97.82 | 96.27 | 94.73 | 95.45 | 97.12 |
| Hermiston | `C390` | 98.68 | 94.81 | 94.05 | 95.43 | 94.20 |
| River | `River` | 96.35 | 81.07 | 79.07 | 73.85 | 89.85 |
| Bay Area | `Bay_Area` | 95.73 | 95.82 | 91.48 | 99.49 | 92.41 |
| Santa Barbara | `Santa_Barbara` | 98.01 | 97.46 | 95.83 | 98.00 | 96.93 |
| **Macro Mean** | — | — | **93.09** | — | — | — |

*(Note: Main paper tables report 10-seed averages; the macro mean F1 across seeds 0–9 is 93.069 ± 0.127%.)*
