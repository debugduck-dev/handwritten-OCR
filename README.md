# InkMath — Handwritten Math OCR & Solver (PyTorch + OpenCV + SymPy)

An end-to-end handwritten math recognition and algebra solver built from scratch in **PyTorch**, paired with an interactive **FastAPI** web studio featuring a graph-paper drawing pad, photo upload with drag-to-crop, CNN tensor inspection, and active-learning fine-tuning on your own handwriting.

## Key Features (Stage 1.8)

* **20-Class Residual CNN with Squeeze-and-Excitation (`MathSymbolCNN-SE`, 405,524 params):** Trained from scratch on real **MNIST** digits (`0–9`), real **HASYv2** handwritten math symbols, realistic Bezier-stroke operators (`+`, `-`, `×`, `÷`, `(`, `)`, `=`, `x`, `y`), plus a dedicated non-math clutter reject class (`noise`) — achieving **99.55% validation**, **99.64% overall test**, and **99.53% real-human test accuracy** (10,436 untouched real MNIST + HASYv2 samples) on an NVIDIA RTX 5060 Laptop GPU.
* **Calibrated Confidence, 5-View TTA & Syntax Beam Search:**
  * Post-training **L-BFGS Temperature Scaling** (`T = 0.66`, validation NLL reduced from `0.0548` to `0.0169`) for honest probabilities.
  * **5-view batched Test-Time Augmentation (TTA)** (`identity`, ±2px shifts, slight ±3° rotations) for more reliable real-photo inference.
  * **Syntax-guided Top-k Beam Search** rescores ambiguous symbol sequences per line using algebraic grammar priors (`=`, operator/operand cadence, balanced parentheses).
* **Smart OpenCV Segmentation:**
  * Adaptive ink extraction for both digital canvas drawings and paper photos (full-photo thresholding prior to crop slicing, `MORPH_OPEN` only to preserve tight `=` bars).
  * Multi-stroke grouping so `=` (two bars) and `÷` (bar + two dots) stay unified instead of splitting.
  * Automatic edge-clutter, pen-barrel, and stray-smudge removal on uncropped photos, plus interactive **drag-to-crop** in the browser.
  * **Tilt-aware multi-line clustering & per-symbol crop deskewing:** Estimates handwriting slant angle, deskews each symbol crop before `32×32` normalization, and groups multi-line steps top-to-bottom.
* **2D Superscripts & Symbolic Solving (`SymPy`):**
  * Baseline-relative superscript detection (`x²`, `y²`) and context-aware `×` vs `x` disambiguation.
  * Evaluates arithmetic, solves equations for `x` or `y`, factors polynomials (`12x²y - 18xy²` → `6xy(2x - 3y)`), auto-closes missing trailing `)`, and verifies multi-line algebra derivations (`Step Verified ✓`).
* **Human-in-the-Loop Active Learning:** Fix any misread label or superscript flag in the UI, save tiles to your personal handwriting folder, and run **5-epoch experience-replay fine-tuning** (`ml/finetune.py`) with hot weight reload.

## Training Diagnostics

| Learning Curves | Confusion Matrix |
| :---: | :---: |
| ![Training Curves](checkpoints/training_curves.png) | ![Confusion Matrix](checkpoints/confusion_matrix.png) |

## Project Structure

```text
├── ml/
│   ├── classes.py        # Canonical 20-class definitions (incl. noise) & SymPy token mapping
│   ├── preprocess.py     # Shared aspect-preserving 32x32 normalizer (train + serve)
│   ├── dataset.py        # Real MNIST + HASYv2 + Bezier strokes + clutter & elastic augmentations
│   ├── model.py          # From-scratch 3-stage Residual CNN with SE attention (MathSymbolCNN)
│   ├── train.py          # CUDA training loop, temperature scaling, curves & confusion matrix
│   └── finetune.py       # Experience-replay fine-tuning on user handwriting samples
├── pipeline/
│   ├── segmenter.py      # Ink extraction, clutter filter, per-symbol tilt deskew & line clustering
│   ├── solver.py         # Superscript detector, ×/x disambiguation, beam search & SymPy solver
│   └── recognizer.py     # End-to-end calibrated 5-view TTA + beam search inference wrapper
├── app/
│   ├── server.py         # FastAPI backend (/api/recognize, /api/solve, /api/feedback, /api/finetune)
│   └── static/           # Graph-paper scratchpad, drag-cropper, CNN inspector & Model Lab
├── checkpoints/
│   ├── math_cnn.pt       # Pretrained 20-class weights (~1.6 MB) — ready to run!
│   └── metrics.json      # Saved training history, calibration stats & per-class test accuracy
└── tests/
    └── test_pipeline.py  # Automated solver, beam search, synthetic equation, and route tests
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
# Rebuild balanced 20-class dataset (uses MNIST + optional HASYv2 in data/hasyv2/)
python -m ml.dataset

# Retrain MathSymbolCNN-SE from scratch + temperature calibration
python -m ml.train

# Run automated verification suite
python -m tests.test_pipeline
```
