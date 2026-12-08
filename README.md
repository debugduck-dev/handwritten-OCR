# InkMath — Handwritten Math OCR & Solver (PyTorch + OpenCV + SymPy)

An end-to-end handwritten math recognition and algebra solver built from scratch in **PyTorch**, paired with an interactive **FastAPI** web studio featuring a graph-paper drawing pad, photo upload with drag-to-crop, CNN tensor inspection, and active-learning fine-tuning on your own handwriting.

## Key Features (Stage 1.5)

* **19-Class Residual CNN (`MathSymbolCNN`, 399,955 params):** Trained from scratch on real MNIST digits (`0–9`) plus realistic Bezier-stroke handwritten operators (`+`, `-`, `×`, `÷`, `(`, `)`, `=`, `x`, `y`) — achieving **99.73% validation** and **99.81% test accuracy** on an NVIDIA RTX 5060 Laptop GPU.
* **Smart OpenCV Segmentation:**
  * Adaptive ink extraction for both digital canvas drawings and paper photos.
  * Multi-stroke grouping so `=` (two bars) and `÷` (bar + two dots) stay unified instead of splitting.
  * Automatic edge-clutter and stray-smudge removal on uncropped photos, plus interactive **drag-to-crop** in the browser.
  * **Tilt-aware multi-line clustering & per-symbol crop deskewing:** Estimates handwriting slant angle, deskews each symbol crop before `32×32` normalization, and groups multi-line steps top-to-bottom.
* **2D Superscripts & Symbolic Solving (`SymPy`):**
  * Baseline-relative superscript detection (`x²`, `y²`) and context-aware `×` vs `x` disambiguation.
  * Evaluates arithmetic, solves equations for `x` or `y`, factors polynomials (`12x²y - 18xy²` → `6xy(2x - 3y)`), auto-closes missing trailing `)`, and verifies multi-line algebra derivations (`Step Verified ✓`).
* **Human-in-the-Loop Active Learning:** Fix any misread label in the UI, save tiles to your personal handwriting folder, and run **5-epoch experience-replay fine-tuning** (`ml/finetune.py`) with hot weight reload.

## Training Diagnostics

| Learning Curves | Confusion Matrix |
| :---: | :---: |
| ![Training Curves](checkpoints/training_curves.png) | ![Confusion Matrix](checkpoints/confusion_matrix.png) |

## Project Structure

```text
├── ml/
│   ├── classes.py        # Canonical 19-class definitions & SymPy token mapping
│   ├── preprocess.py     # Shared aspect-preserving 32x32 normalizer (train + serve)
│   ├── dataset.py        # Real MNIST digits + Bezier-stroke operators + augmentations
│   ├── model.py          # From-scratch 3-stage Residual CNN (MathSymbolCNN)
│   ├── train.py          # CUDA training loop, cosine LR, curves & confusion matrix
│   └── finetune.py       # Experience-replay fine-tuning on user handwriting samples
├── pipeline/
│   ├── segmenter.py      # Ink extraction, clutter filter, tilt deskew & line clustering
│   ├── solver.py         # Superscript detector, ×/x disambiguation & SymPy solver
│   └── recognizer.py     # End-to-end inference wrapper with hot weight reload
├── app/
│   ├── server.py         # FastAPI backend (/api/recognize, /api/solve, /api/feedback, /api/finetune)
│   └── static/           # Graph-paper scratchpad, drag-cropper, CNN inspector & Model Lab
├── checkpoints/
│   ├── math_cnn.pt       # Pretrained 19-class weights (~1.6 MB) — ready to run!
│   └── metrics.json      # Saved training history & per-class test accuracy
└── tests/
    └── test_pipeline.py  # Automated solver, synthetic equation, and route tests
```

## Quickstart

Pretrained weights (`checkpoints/math_cnn.pt`) are included, so you can launch the web app immediately after installing dependencies.

```bash
# 1. Create a virtual environment and install dependencies (Python >= 3.11)
uv venv .venv
uv pip install --python .venv/bin/python -e .
# (On Windows PowerShell: .venv\Scripts\python.exe instead of .venv/bin/python)

# 2. Launch the web app
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### Optional: Rebuild Dataset, Retrain, or Run Tests

```bash
# Rebuild balanced 19-class dataset (downloads MNIST ~11 MB)
python -m ml.dataset

# Retrain MathSymbolCNN from scratch
python -m ml.train

# Run automated verification suite
python -m tests.test_pipeline
```
