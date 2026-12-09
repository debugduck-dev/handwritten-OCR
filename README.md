# InkMath — Stage 3 Calculus, Trig & 2D Handwritten Math Studio (PyTorch + OpenCV + SymPy)

An end-to-end handwritten math recognition and algebra solver built from scratch in **PyTorch**, pairing a **Stage 2 2D Vision-to-LaTeX Transformer** and a **Stage 1.8 20-Class Residual CNN** inside an interactive **FastAPI** web studio with a graph-paper drawing pad, live **KaTeX** rendering, photo upload with drag-to-crop, and active-learning fine-tuning.

## Dual-Engine Recognition Architecture

### Stage 3 — End-to-End 2D Calculus, Trig & Algebra Vision-to-LaTeX Transformer (Default)
* **Architecture (`Math2DTransformer`, 4,017,674 params):**
  * **Encoder:** Stride-2 stem + 3-stage Residual CNN with Squeeze-and-Excitation (`SEBlock`) mapping `(1, 96, 384)` normalized expressions into a **`12×48` (`576` visual tokens)** feature map preserving stacked fractions, definite integral limits (`\int_{0}^{\frac{\pi}{4}}`), dense touching exponents (`6x^{2}y^{2}`), and looped `2`s.
  * **2D Sinusoidal Positional Encoding:** Half of `d_model=256` encodes row (`y`), half encodes column (`x`), letting cross-attention distinguish numerator vs. denominator, upper vs. lower integral limits, and base vs. exponent.
  * **Decoder:** 3-layer causal Transformer Decoder (`nhead=8, ffn=768`) generating canonical **42-token LaTeX** (`0–9`, `a, b, c, d, x, y, z, \pi, \infty`, `+`, `-`, `\times`, `\cdot`, `\div`, `=`, `(`, `)`, `.`, `\frac`, `\sqrt`, `^`, `_`, `{`, `}`, `\int`, `\sin`, `\cos`, `\tan`, `\ln`) with **Beam Search (`beam_width=4`)**, European crossed `7`/`z` + looped `2` synthesis, and pencil-contrast extraction (`adaptive_c=10`).
* **Leak-Free Benchmark (1,200 Unseen Held-Out 2D Expressions, RTX 5060 `bfloat16`):**
  * **Test Token Accuracy:** `99.92%`
  * **Held-Out Exact ExpRate (`beam=4`):** **`98.92%`** (`sqrt: 100.0%`, `polynomial_power: 99.39%`, `calculus_trig: 99.33%`, `arithmetic: 98.96%`, `fraction: 98.34%`, `linear_eq: 98.20%`, `combined_2d: 97.65%`)
  * **SymPy Symbolic Equivalence Accuracy:** **`99.08%`** (`calculus_trig: 99.66%`)
* **Stage 2/3 Active Learning (`ml_stage2/finetune_2d.py`):** Fix any recognized LaTeX string inline, click **Save to My 2D Handwriting**, and run **5-epoch experience-replay fine-tuning** directly from the browser with live weight reload.
* **Zero-Dependency LaTeX → SymPy Calculus & Algebra Solver (`pipeline/latex_solver.py`):** Computes definite & indefinite integrals (`\int_{0}^{\pi}\sin x dx → 2`, `\int (2\cos 2x + \frac{6x}{3x^{2}+1}) dx → sin(2x) + log(3x^2+1) + C`), trig/log identities (`\sin^{2}x + \cos^{2}x = 1 → True`), fractional & radical equations, rational simplification, and polynomial factoring, all live-rendered in **KaTeX**.

### Stage 1.8 — 20-Class Symbol CNN + OpenCV Pipeline
* **20-Class Residual CNN (`MathSymbolCNN-SE`, 405,524 params):** Trained from scratch on real **MNIST** (`0–9`), real **HASYv2** handwritten symbols, Bezier operators (`+`, `-`, `×`, `÷`, `(`, `)`, `=`, `x`, `y`), and non-math clutter (`noise`) — achieving **99.55% val**, **99.64% overall test**, and **99.53% real-human test accuracy** (10,436 real test samples).
* **Calibrated Confidence, 5-View TTA & Syntax Beam Search:** Temperature Scaling (`T = 0.66`), 5-view batched TTA, and grammar-guided sequence rescoring.
* **Smart OpenCV Segmentation:** Full-photo adaptive thresholding, multi-stroke merging (`=`, `÷`), edge-clutter/smudge removal, tilt-aware multi-line clustering, per-symbol deskewing, and human-in-the-loop **experience-replay fine-tuning**.

## Training Diagnostics

| Stage 2 Learning Curves | Stage 2 Held-Out Beam Showcase |
| :---: | :---: |
| ![Stage 2 Curves](checkpoints/stage2_curves.png) | ![Stage 2 Predictions](checkpoints/stage2_predictions.png) |

| Stage 1.8 Learning Curves | Stage 1.8 Confusion Matrix |
| :---: | :---: |
| ![Training Curves](checkpoints/training_curves.png) | ![Confusion Matrix](checkpoints/confusion_matrix.png) |

## Project Structure

```text
├── ml_stage2/
│   ├── vocab.py          # Canonical 42-token Calculus/Trig/Algebra LaTeX vocabulary
│   ├── preprocess_2d.py  # Shared aspect-preserving 96x384 normalizer (train + serve)
│   ├── synth_2d.py       # Leak-free MNIST/HASYv2/Bezier 2D expression layout synthesizer
│   ├── model.py          # ResNet-SE (12x48) + 2D Sinusoidal PE + 3-Layer Transformer Decoder
│   ├── finetune_2d.py    # Experience-replay 2D active learning on user expressions
│   └── train.py          # RTX 5060 bfloat16 training, greedy ExpRate & beam test eval
├── ml/
│   ├── classes.py        # Canonical 20-class definitions (Stage 1.8) & SymPy mapping
│   ├── preprocess.py     # Shared 32x32 symbol normalizer
│   ├── dataset.py        # MNIST + HASYv2 + Bezier strokes + clutter & elastic augs
│   ├── model.py          # 3-stage Residual CNN with SE attention (MathSymbolCNN)
│   ├── train.py          # CUDA training loop & L-BFGS temperature scaling
│   └── finetune.py       # Experience-replay fine-tuning on user handwriting samples
├── pipeline/
│   ├── segmenter.py      # Ink extraction, clutter filter, deskew & line clustering
│   ├── solver.py         # Stage 1.8 superscript detector, ×/x disambiguation & SymPy solver
│   ├── recognizer.py     # Stage 1.8 calibrated 5-view TTA + beam search wrapper
│   ├── latex_solver.py   # Zero-dependency recursive LaTeX -> SymPy solver & equivalence check
│   └── recognizer_2d.py  # Stage 2 end-to-end 2D Transformer + clutter/deskew wrapper
├── app/
│   ├── server.py         # FastAPI backend (/api/recognize-2d, /api/solve-latex, /api/recognize, /api/finetune)
│   └── static/           # Graph-paper studio, Engine Switcher, KaTeX display & Model Lab
├── checkpoints/
│   ├── math_2d_transformer.pt  # Pretrained Stage 2 2D Transformer (~15 MB)
│   ├── math_cnn.pt             # Pretrained Stage 1.8 Symbol CNN (~1.6 MB)
│   ├── stage2_metrics.json     # Stage 2 held-out ExpRate, Symbolic Acc & category stats
│   └── metrics.json            # Stage 1.8 calibration & per-class test accuracy
└── tests/
    ├── test_stage2.py    # Automated Stage 2 vocab, solver, 2D recognition & route tests
    └── test_pipeline.py  # Automated Stage 1.8 solver, beam search & route tests
```

## Quickstart

Pretrained checkpoints (`checkpoints/math_2d_transformer.pt` and `checkpoints/math_cnn.pt`) are included, so you can launch the dual-engine web app immediately after installing dependencies.

```bash
# 1. Create a virtual environment and install dependencies (Python >= 3.11)
uv venv .venv
uv pip install --python .venv/bin/python -e .
# (On Windows PowerShell: .venv\Scripts\python.exe instead of .venv/bin/python)

# 2. Launch the web app
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### Optional: Retrain Models or Run Verification Suites

```bash
# Run Stage 2 verification suite (vocab, LaTeX solver, 2D Transformer & routes)
python -m tests.test_stage2

# Run Stage 1.8 verification suite
python -m tests.test_pipeline

# Generate Stage 2 sample grid + leak-free val/test cache
python -m ml_stage2.synth_2d

# Retrain Stage 2 2D Vision-to-LaTeX Transformer from scratch
python -m ml_stage2.train
```
