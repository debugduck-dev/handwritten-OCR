r"""Downloader, LaTeX canonicalizer, and cache builder for real-human CROHME 2D math data.

Loads the public `Neeze/CROHME-full` Parquet splits (`train`, `2014`, `2016`, `2019`),
keeps strictly leak-free train vs held-out evaluation splits, filters to expressions
representable in InkMath's 42-token Stage 3 vocabulary (`len >= 2`), converts ink to
InkMath's `(96, 384)` white-on-black representation, and caches to `data/crohme_stage3_filtered.npz`.
"""

from __future__ import annotations

import os
import re
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pyarrow.parquet as pq

from ml.dataset import DATA_DIR
from ml_stage2.preprocess_2d import IMG_H, IMG_W, normalize_2d_expression
from ml_stage2.vocab import MAX_SEQ_LEN, PAD_ID, encode_tokens, latex_to_tokens, tokens_to_latex

if TYPE_CHECKING:
    from ml_stage2.synth_2d import Stage2FixedDataset

CROHME_CACHE_DIR = DATA_DIR / "crohme_cache"
CROHME_NPZ_PATH = DATA_DIR / "crohme_stage3_filtered.npz"

CROHME_PARQUET_URLS: dict[str, list[str]] = {
    "train": [
        "https://huggingface.co/api/datasets/Neeze/CROHME-full/parquet/default/train/0.parquet",
        "https://huggingface.co/api/datasets/Neeze/CROHME-full/parquet/default/train/1.parquet",
    ],
    "2014": [
        "https://huggingface.co/api/datasets/Neeze/CROHME-full/parquet/default/2014/0.parquet",
    ],
    "2016": [
        "https://huggingface.co/api/datasets/Neeze/CROHME-full/parquet/default/2016/0.parquet",
    ],
    "2019": [
        "https://huggingface.co/api/datasets/Neeze/CROHME-full/parquet/default/2019/0.parquet",
    ],
}

_STRIP_CMDS_RE = re.compile(r"\\(?:limits|left|right|displaystyle|textstyle|scriptstyle)\b")
_SPACING_CMD_RE = re.compile(r"\\[,;:! ]")


def canonicalize_crohme_latex(raw: str) -> list[str] | None:
    """Normalize a CROHME ground-truth LaTeX string into InkMath 42-token VOCAB tokens.

    Returns `None` if the expression is single-token, unbalanced, exceeds `MAX_SEQ_LEN`,
    or contains any symbol outside InkMath's 42-token Stage 3 vocabulary.
    """
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None

    s = _STRIP_CMDS_RE.sub(" ", s)
    s = _SPACING_CMD_RE.sub(" ", s)
    s = s.replace(r"\ast", r"\cdot ")
    s = s.replace(r"\mathrm", "")

    try:
        tokens = latex_to_tokens(s)
    except ValueError:
        return None

    if len(tokens) < 2:
        return None

    # Reject unbalanced braces/parentheses
    brace_depth = 0
    paren_depth = 0
    for tok in tokens:
        if tok == "{":
            brace_depth += 1
        elif tok == "}":
            brace_depth -= 1
            if brace_depth < 0:
                return None
        elif tok == "(":
            paren_depth += 1
        elif tok == ")":
            paren_depth -= 1
            if paren_depth < 0:
                return None
    if brace_depth != 0 or paren_depth != 0:
        return None

    try:
        ids = encode_tokens(tokens)
    except ValueError:
        return None

    if len(ids) > MAX_SEQ_LEN:
        return None
    return tokens


def preprocess_crohme_image(img_bytes: bytes) -> np.ndarray:
    """Decode CROHME PNG/JPEG bytes into a crisp `(96, 384)` uint8 white-on-black array."""
    buf = np.frombuffer(img_bytes, dtype=np.uint8)
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Failed to decode CROHME image bytes")

    # Convert dark-ink-on-light-canvas to white-on-black ink
    if float(gray.mean()) > 127.0:
        bg = float(np.percentile(gray, 95))
        inv = np.clip(bg - gray.astype(np.float32), 0.0, 255.0).astype(np.uint8)
    else:
        inv = gray

    # Suppress subtle compression haze
    inv = np.where(inv > 24, inv, 0).astype(np.uint8)
    ys, xs = np.where(inv > 20)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((IMG_H, IMG_W), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = inv[y0:y1, x0:x1]
    ch, cw = crop.shape
    scale = min(float(IMG_H - 12) / max(1, ch), float(IMG_W - 12) / max(1, cw))

    # CROHME renders thin strokes on large (e.g. 1366x768) canvases; thicken before heavy downsampling
    if scale < 0.45:
        k_sz = 3 if scale < 0.25 else 2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        crop = cv2.dilate(crop, kernel, iterations=1)

    return normalize_2d_expression(crop, pad=6, rng=None)


def _download_parquet_files() -> dict[str, list[Path]]:
    CROHME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_paths: dict[str, list[Path]] = {}
    for split, urls in CROHME_PARQUET_URLS.items():
        local_paths[split] = []
        for idx, url in enumerate(urls):
            dst = CROHME_CACHE_DIR / f"{split}_{idx}.parquet"
            if not dst.exists() or dst.stat().st_size == 0:
                tmp = dst.with_suffix(".parquet.tmp")
                print(f"[crohme] Downloading {split}/{idx}.parquet ...", flush=True)
                urllib.request.urlretrieve(url, tmp)
                os.replace(tmp, dst)
            local_paths[split].append(dst)
    return local_paths


def _extract_split(parquet_files: list[Path], split_name: str) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    imgs: list[np.ndarray] = []
    id_rows: list[np.ndarray] = []
    total_rows = 0

    for pf in parquet_files:
        table = pq.read_table(pf, columns=["image", "label"])
        labels = table["label"].to_pylist()
        images_col = table["image"].to_pylist()
        total_rows += len(labels)
        for img_entry, raw_label in zip(images_col, labels):
            tokens = canonicalize_crohme_latex(raw_label or "")
            if tokens is None:
                continue
            raw_bytes = img_entry.get("bytes") if isinstance(img_entry, dict) else None
            if not raw_bytes:
                continue
            norm = preprocess_crohme_image(raw_bytes)
            if int((norm > 25).sum()) < 20:
                continue
            ids = encode_tokens(tokens)
            padded = np.full(MAX_SEQ_LEN, PAD_ID, dtype=np.int16)
            padded[: len(ids)] = ids
            imgs.append(norm)
            id_rows.append(padded)

    print(f"[crohme] Split '{split_name}': kept {len(imgs)}/{total_rows} valid in-vocab 2D expressions", flush=True)
    return imgs, id_rows, total_rows


def build_or_load_crohme(force_rebuild: bool = False) -> tuple[np.ndarray, np.ndarray, "Stage2FixedDataset"]:
    """Download/cache CROHME-full and return `(train_images, train_ids, crohme_test_ds)`."""
    from ml_stage2.synth_2d import Stage2FixedDataset

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CROHME_NPZ_PATH.exists() and not force_rebuild:
        d = np.load(CROHME_NPZ_PATH, allow_pickle=False)
        test_ds = Stage2FixedDataset(d["test_images"], d["test_ids"], d["test_splits"])
        return d["train_images"], d["train_ids"], test_ds

    paths = _download_parquet_files()
    tr_imgs, tr_ids, _ = _extract_split(paths["train"], "train")

    te_imgs: list[np.ndarray] = []
    te_ids: list[np.ndarray] = []
    te_splits: list[str] = []
    for sp in ("2014", "2016", "2019"):
        sp_imgs, sp_ids, _ = _extract_split(paths[sp], sp)
        te_imgs.extend(sp_imgs)
        te_ids.extend(sp_ids)
        te_splits.extend([f"crohme_{sp}"] * len(sp_imgs))

    train_images = np.stack(tr_imgs, axis=0) if tr_imgs else np.zeros((0, IMG_H, IMG_W), dtype=np.uint8)
    train_ids = np.stack(tr_ids, axis=0) if tr_ids else np.zeros((0, MAX_SEQ_LEN), dtype=np.int16)
    test_images = np.stack(te_imgs, axis=0) if te_imgs else np.zeros((0, IMG_H, IMG_W), dtype=np.uint8)
    test_ids = np.stack(te_ids, axis=0) if te_ids else np.zeros((0, MAX_SEQ_LEN), dtype=np.int16)
    test_splits = np.array(te_splits)

    np.savez_compressed(
        CROHME_NPZ_PATH,
        train_images=train_images,
        train_ids=train_ids,
        test_images=test_images,
        test_ids=test_ids,
        test_splits=test_splits,
    )
    print(f"[crohme] Cached train={len(train_images)}, held-out test={len(test_images)} -> {CROHME_NPZ_PATH}", flush=True)
    return train_images, train_ids, Stage2FixedDataset(test_images, test_ids, test_splits)


if __name__ == "__main__":
    tr_imgs, tr_ids, test_ds = build_or_load_crohme(force_rebuild=True)
    from ml_stage2.vocab import decode_ids

    print(f"CROHME ready: train={tr_imgs.shape}, test={test_ds.images.shape}")
    for i in range(min(5, len(tr_imgs))):
        cov = float((tr_imgs[i] > 30).mean()) * 100.0
        ltx = tokens_to_latex(decode_ids(tr_ids[i].tolist()))
        print(f"  train[{i}] ink={cov:.2f}% | {ltx}")
