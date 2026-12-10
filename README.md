# InkMath — Handwritten Math Recognition & Solver

[![CI](https://github.com/debugduck-dev/handwritten-OCR/actions/workflows/ci.yml/badge.svg)](https://github.com/debugduck-dev/handwritten-OCR/actions/workflows/ci.yml)

Draw or photograph a math expression and InkMath reads it as LaTeX and solves it. The drawing-pad models are built from scratch in **PyTorch**: a **2D Vision-to-LaTeX Transformer** for whole expressions (fractions, roots, powers, integrals, trig) and a **20-class symbol CNN** for simple one-line equations. A **SymPy** solver and a **FastAPI** web studio (drawing pad, photo upload with crop, live **KaTeX** rendering) sit on top, and the models can be **fine-tuned on your own handwriting** from the browser.

The optional **Page Reader** tab reads a photo of a whole page of working, line by line, with the open model [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (Apache-2.0) running on your own GPU. See [Page Reader](#page-reader-optional).

## Results at a glance

All numbers come from `checkpoints/stage2_metrics.json` and `checkpoints/metrics.json` (Stage 3.5 checkpoint, RTX 5060 Laptop GPU).

| Model | Test set | Exact match | Token / symbol accuracy |
|---|---|---|---|
| 2D Transformer | **Real handwriting** — CROHME 2014/2016/2019, 947 expressions in the supported vocabulary | **18.8%** | 72.8% |
| 2D Transformer | Synthetic expressions — 1,200 unseen layouts built from held-out MNIST/HASYv2 glyphs | 97.0% | 99.8% |
| Symbol CNN | Isolated real handwritten symbols — MNIST + HASYv2 test, 10,436 samples | — | 99.5% |

**What this means:** the model is excellent on the kind of data it was trained on and weak on freely written real-world expressions; the gap between the first two rows is the main open problem (see [Known limitations](#known-limitations)). Fine-tuning on a handful of your own corrected expressions is how the app adapts to one person's handwriting today.

<details>
<summary>Per-category and per-year breakdown</summary>

| Synthetic category | Exact match |
|---|---|
| sqrt | 99.3% |
| combined 2D | 98.8% |
| polynomial / power | 98.8% |
| linear equation | 98.2% |
| calculus & trig | 97.3% |
| fraction | 95.0% |
| arithmetic | 92.7% |

| CROHME test year | Exact match |
|---|---|
| 2014 | 16.8% |
| 2016 | 17.6% |
| 2019 | 22.2% |

</details>

## How it works

```mermaid
flowchart LR
    A[Canvas drawing<br/>or photo] --> B[OpenCV cleanup<br/>threshold · clutter removal · deskew]
    B --> C{Engine}
    C -->|default| D[Normalize to 96×384]
    D --> E[ResNet-SE encoder<br/>12×48 visual tokens + 2D positional encoding]
    E --> F[3-layer Transformer decoder<br/>beam search → LaTeX]
    C -->|symbol mode| G[Segment symbols<br/>→ 32×32 tiles]
    G --> H[Symbol CNN + 5-view TTA<br/>grammar-guided beam search]
    F --> I[LaTeX → SymPy parser]
    H --> I
    I --> J[Solver worker process<br/>10 s limit]
    J --> K[Answer rendered with KaTeX]
```

### 2D Vision-to-LaTeX Transformer (default engine)
* **`Math2DTransformer`, 4.0 M parameters.** A stride-2 stem and 3-stage residual CNN with squeeze-and-excitation turns a `1×96×384` image into a `12×48` grid (576 visual tokens). Half of the 256-dim positional encoding describes the row and half the column, so attention can tell numerator from denominator and base from exponent. A 3-layer decoder generates a 42-token LaTeX vocabulary (`0–9`, `a b c d x y z`, `\pi \infty`, `+ - \times \cdot \div = ( ) .`, `\frac \sqrt ^ _ { }`, `\int \sin \cos \tan \ln`) with beam search (width 4).
* **Training data:** synthetic expressions composed from MNIST digits, HASYv2 symbols and Bézier-drawn operators, with strictly separated train/val/test glyph pools, mixed with 35% real CROHME training expressions.

### Symbol CNN (one-line equations)
* **`MathSymbolCNN-SE`, 405 K parameters**, trained on MNIST, HASYv2 and synthetic operators plus a `noise` class for smudges. Temperature-scaled confidence (T = 0.66), 5-view test-time augmentation and grammar-guided beam search over each line.

### Solver
* A small recursive-descent LaTeX → SymPy parser (`pipeline/latex_solver.py`) evaluates arithmetic, solves equations, factors polynomials, checks identities and multi-line derivations, and computes definite and indefinite integrals.
* Solves run in a separate worker process (`pipeline/safe_solve.py`) with a 10-second limit (time spent waiting behind another request's solve counts toward it), and recognition runs off the server's event loop, so a slow input never freezes the server. As a quick first filter, any written numeric exponent above 100 (e.g. `9^{9^{9^{9}}}`, or a long run of raised digits in symbol mode) is rejected before SymPy sees it; the time limit is the real guard.

### Learning from your handwriting
* Correct a result, save it, and fine-tune from the browser. Training mixes your samples with replayed synthetic data to avoid forgetting.
* Fine-tuned weights go to `checkpoints/*.finetuned.pt`, with a small `*.finetuned.json` sidecar holding the run count (both git-ignored); the pretrained checkpoints and their tracked metrics are never modified. **Delete both files to go back to the base model**; the running server switches back the next time the page is reloaded.
* A fine-tune is tied to the base checkpoint it started from (the sidecar stores its SHA-256). If the base model changes, for example after `git pull` or a retrain, the old fine-tune is ignored instead of hiding the new model.
* A run is discarded automatically if validation accuracy drops by more than 0.2 points (2D model, token accuracy) or 0.5 points (symbol CNN).

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). Pretrained checkpoints are included, so no training is needed to run the app. An NVIDIA GPU is optional; recognition takes well under a second on a GPU and a few seconds on CPU.

The model files are stored with [Git LFS](https://git-lfs.com/). Install it before cloning (`git lfs install`), or run `git lfs pull` inside a clone made without it; otherwise the app reports that the checkpoints are LFS pointers.

**Windows (PowerShell)**
```powershell
uv venv .venv
# NVIDIA GPU: install the CUDA build of PyTorch first (skip this line for CPU-only)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -e .
.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

**macOS / Linux**
```bash
uv venv .venv
# NVIDIA GPU on Linux: install the CUDA build first (skip on macOS or for CPU-only)
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000**.

To reproduce the exact tested environment (Windows, Python 3.13, CUDA 12.8), install from `requirements-lock.txt` as described at the top of that file.

## Page Reader (optional)

Needs an NVIDIA GPU (tested on 8 GB; uses about 4.5 GB), the CUDA build of PyTorch from the Quickstart, and a one-time download of about 9 GB:

```powershell
uv pip install --python .venv\Scripts\python.exe -e ".[page]"
.venv\Scripts\python.exe -m pipeline.page_reader --download
```

Start the server as usual and open the **Page Reader** tab. A page takes about 25 seconds on an RTX 5060 Laptop GPU; the first one also loads the model. Photos are read on the computer running the server, are not kept, and are never sent to another service.

* **Accuracy (provisional):** 71.6% of 148 lines exactly right on 13 notebook pages from one person's collection. The pages were hand-picked and the answer key has not been double-checked. On the same pages the 2D Transformer got 0%; it was built for single expressions.
* **"Check this"** marks lines where the model was unsure. On those pages it marked 57 of 158 output lines and caught 33 of the 53 wrong ones. The threshold was chosen on the same pages, so expect somewhat worse on new ones.
* **Known problems:** it sometimes corrects a student's mistake or fills in something missing (for example the second limit of an integral), and can be confident when it does; it can skip side working; it mixes up similar letters such as *x*, *a* and α.

## Configuration and running it for others

By default the app is a private local studio: anyone who can reach it can save samples and fine-tune. Before exposing it beyond `127.0.0.1`, set these environment variables:

| Variable | Default | Effect |
|---|---|---|
| `INKMATH_TRAINING_ENABLED` | `1` | `0` disables saving samples and fine-tuning (routes return 403, buttons are hidden). **Use `0` for a public demo.** |
| `INKMATH_ADMIN_TOKEN` | unset | When set, saving and fine-tuning require the header `X-Admin-Token` (printable ASCII). The browser asks for it once. |
| `INKMATH_MAX_UPLOAD_MB` | `10` | Largest accepted image upload. Larger request bodies are refused before they are read. |
| `INKMATH_MAX_IMAGE_MPIX` | `40` | Largest accepted image, in megapixels. Only PNG, JPEG, WebP and BMP are accepted, and the size is read from the header before decoding (guards against decompression bombs). |
| `INKMATH_RATE_LIMIT_PER_MIN` | `120` | POST requests allowed per client IP per minute (`0` turns the limit off). Live re-solving while you edit has its own allowance of the same size. |

The rate limit is kept in memory per server process; behind a load balancer with several workers, put a limit at the proxy as well. Behind a reverse proxy, run uvicorn with `--forwarded-allow-ips` set to the proxy's address so the limit applies per real client, not per proxy.

## Testing

```bash
uv pip install --python .venv/bin/python pytest httpx2 "ruff==0.17.6" pre-commit   # Windows: .venv\Scripts\python.exe
uv run --no-sync python -m pytest -m "not slow"   # ~30 s; needs only the committed checkpoints
uv run --no-sync python -m pytest                 # also runs end-to-end tests on rendered handwriting (needs data/, below)
uv run --no-sync ruff check .
```

`uv run --no-sync` runs the commands with the project's `.venv` without changing what is installed.

The suite covers the solver (including pathological inputs and the timeout worker), every API route, upload and body-size limits, training access control, the rate limiter, the fine-tune regression gate and checkpoint selection, preprocessing, and the LaTeX vocabulary. Tests marked `slow` need the MNIST and HASYv2 datasets under `data/` (see Retraining) and are skipped automatically when those are missing. CI runs lint and the fast tests on Python 3.11 and 3.13 for every push to `main` and every pull request.

Optional: `uv run --no-sync pre-commit install` runs the linter and fast tests before each commit.

## Retraining

```bash
python -m ml.dataset          # download MNIST and build the symbol dataset (~0.45 GB under data/ with HASYv2)
python -m ml.train            # retrain the symbol CNN
python -m ml_stage2.synth_2d  # build the fixed synthetic val/test sets
python -m ml_stage2.train --use-crohme --epochs 12 --epoch-size 16000 --lr 4e-4 --resume checkpoints/math_2d_transformer.pt
                              # fine-tune the 2D Transformer with 35% real CROHME data
                              # (downloads the ~0.8 GB CROHME set on first run)
```

**HASYv2 is a manual download.** MNIST and CROHME are fetched automatically, HASYv2 is not: download `HASYv2.tar.bz2` from <https://zenodo.org/records/259444> and extract it into `data/hasyv2/`, so that `data/hasyv2/hasy-data-labels.csv` exists, *before* running the commands above. Without it the symbol dataset is built from MNIST and synthetic strokes only (the script prints `HASYv2 not found on disk`), and retraining would replace the shipped model with a weaker one. If you add HASYv2 later, delete `data/*.npz` so the cached dataset is rebuilt.

**Stage 2 runs never touch the shipped model.** Each run writes its weights, metrics, per-epoch log and plots to `checkpoints/experiments/<run-name>/` (git-ignored; name it with `--run-name`, otherwise it is timestamped). To ship a better run, copy its `best.pt` over `checkpoints/math_2d_transformer.pt` and its `metrics.json` over `checkpoints/stage2_metrics.json`, then delete any `math_2d_transformer.finetuned.*` files. `--write-shipped` restores the old behaviour of writing the shipped files directly. `--no-symbolic` skips the slow SymPy check in the final evaluation (exact-match ExpRate is unaffected).

Without `--use-crohme` the model trains on synthetic data only, which makes real-handwriting accuracy worse. The shipped 2D model came from a chain of warm-started runs (each resumed from the previous one with `--resume`); the command above repeats the last step, so it continues from the current checkpoint rather than reproducing it from scratch.

Retraining a model deletes its old `.finetuned.pt` file (and sidecar), because fine-tuned weights belong to the previous base model.

## Training diagnostics

| 2D Transformer learning curves | 2D Transformer held-out predictions |
| :---: | :---: |
| ![Stage 2 Curves](checkpoints/stage2_curves.png) | ![Stage 2 Predictions](checkpoints/stage2_predictions.png) |

| Symbol CNN learning curves | Symbol CNN confusion matrix |
| :---: | :---: |
| ![Training Curves](checkpoints/training_curves.png) | ![Confusion Matrix](checkpoints/confusion_matrix.png) |

## Project structure

```text
├── app/
│   ├── server.py         # FastAPI routes
│   ├── security.py       # upload/size limits, rate limiting, training access control
│   └── static/           # drawing pad, engine switcher, KaTeX display, model lab
├── pipeline/
│   ├── recognizer_2d.py  # 2D Transformer inference + photo cleanup/deskew
│   ├── recognizer.py     # symbol CNN inference (calibration, TTA, beam search)
│   ├── page_reader.py    # whole-page reading with Qwen3.5-4B (optional)
│   ├── page_lines.py     # splits the page reader's answer into lines
│   ├── segmenter.py      # ink extraction, clutter filtering, line clustering
│   ├── latex_solver.py   # LaTeX → SymPy parser and solver
│   ├── solver.py         # symbol-sequence solver (superscripts, × vs x)
│   └── safe_solve.py     # runs solvers in a worker process with a time limit
├── ml_stage2/            # 2D Transformer: vocab, synthesis, CROHME loader, model, training, fine-tuning
├── ml/                   # symbol CNN: classes, dataset, model, training, fine-tuning
├── checkpoints/          # pretrained weights (*.pt), metrics and plots
├── tests/                # pytest suite (see Testing)
└── .github/workflows/    # CI
```

## Known limitations

* **Real handwriting accuracy is low (18.8% exact match on CROHME).** Most training data is synthetic, so the model is much better on clean, regular glyphs than on natural handwriting. More real training data, stronger augmentation and a larger encoder are the planned next steps.
* **Limited vocabulary:** 42 tokens. No Greek letters besides π, no matrices, limits, sums or multi-letter variables.
* **One expression at a time** on the Scratchpad (plus simple multi-line derivations). For whole pages use the Page Reader.
* The fine-tune tolerances (0.2 / 0.5 points) are fixed constants in `ml_stage2/finetune_2d.py` and `ml/finetune.py`.
* The rate limiter is in-memory and per process.

## License

MIT — see [LICENSE](LICENSE).
