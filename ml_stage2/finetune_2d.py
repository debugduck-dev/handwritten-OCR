r"""Experience-replay active-learning fine-tuning for Stage 2 Math2DTransformer.

Lesson note — Avoiding Catastrophic Forgetting in Seq2Seq Fine-Tuning:
    If we fine-tuned Math2DTransformer exclusively on 1-5 saved user expressions,
    the decoder would quickly overfit and forget general LaTeX syntax or digits.
    Mixing oversampled, mildly jittered user 2D expressions with a fresh synthetic
    2D replay buffer keeps all 34 LaTeX tokens and 2D layouts sharp while adapting
    the CNN+Transformer to your personal handwriting (e.g., looped '2', pencil strokes).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ml.dataset import DATA_DIR
from ml.finetune import regression_gate_ok
from ml.finetune_state import base_changed_reason, load_finetune_source, read_finetune_state, save_finetuned
from ml_stage2.model import Math2DTransformer
from ml_stage2.preprocess_2d import IMG_H, IMG_W, image_2d_to_tensor, normalize_2d_expression
from ml_stage2.synth_2d import Stage2TrainDataset, build_glyph_banks, build_or_load_val_test
from ml_stage2.train import STAGE2_CKPT_PATH, STAGE2_FINETUNED_CKPT_PATH
from ml_stage2.vocab import BOS_ID, EOS_ID, MAX_SEQ_LEN, PAD_ID, VOCAB

# Reject a fine-tune run if validation token accuracy drops by more than this (absolute).
MAX_VAL_TOK_DROP = 0.002

USER_STAGE2_DIR: Path = DATA_DIR / "user_stage2_samples"


def load_user_stage2_samples() -> list[tuple[np.ndarray, list[int], str]]:
    """Load saved (96, 384) user 2D expression images and their canonical token IDs."""
    if not USER_STAGE2_DIR.exists():
        return []
    items: list[tuple[np.ndarray, list[int], str]] = []
    for json_path in sorted(USER_STAGE2_DIR.glob("*.json")):
        png_path = json_path.with_suffix(".png")
        if not png_path.exists():
            continue
        img = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (IMG_H, IMG_W):
            img = normalize_2d_expression(img)
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        enc_ids = [int(x) for x in meta.get("token_ids", [])]
        if len(enc_ids) < 3 or len(enc_ids) > MAX_SEQ_LEN:
            continue
        items.append((img, enc_ids, str(meta.get("latex", ""))))
    return items


def _jitter_user_2d_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle label-safe shift/rotation/thickness jitter to user 2D crops."""
    out = img.copy()
    angle = float(rng.uniform(-3.5, 3.5))
    m_rot = cv2.getRotationMatrix2D((IMG_W / 2.0, IMG_H / 2.0), angle, 1.0)
    m_rot[0, 2] += float(rng.uniform(-6.0, 6.0))
    m_rot[1, 2] += float(rng.uniform(-3.0, 3.0))
    out = cv2.warpAffine(out, m_rot, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR, borderValue=0)

    r = rng.random()
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    if r < 0.22:
        out = cv2.dilate(out, k2, iterations=1)
    elif r < 0.38:
        out = cv2.erode(out, k2, iterations=1)
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), float(rng.uniform(0.3, 0.7)))
    return normalize_2d_expression(out, pad=6, rng=rng)


def _pad_token_ids(ids: list[int]) -> torch.Tensor:
    arr = np.full(MAX_SEQ_LEN, PAD_ID, dtype=np.int64)
    arr[: len(ids)] = ids
    return torch.from_numpy(arr)


@torch.no_grad()
def _eval_user_exact(
    model: Math2DTransformer,
    samples: list[tuple[np.ndarray, list[int], str]],
    device: torch.device,
) -> float:
    model.eval()
    imgs = torch.stack([image_2d_to_tensor(s[0]) for s in samples], dim=0).to(device)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        preds = model.decode_greedy_batch(imgs, max_len=48)
    hits = 0
    for pred_ids, (_, gt_enc, _) in zip(preds, samples):
        gt_core = [tid for tid in gt_enc if tid not in (PAD_ID, BOS_ID, EOS_ID)]
        if pred_ids == gt_core:
            hits += 1
    return hits / max(1, len(samples))


@torch.no_grad()
def _eval_val_tok_slice(
    model: Math2DTransformer,
    device: torch.device,
    limit: int = 256,
) -> float:
    val_ds, _ = build_or_load_val_test()
    model.eval()
    n = min(limit, len(val_ds))
    imgs = torch.stack([val_ds[i][0] for i in range(n)], dim=0)
    tgts = torch.stack([val_ds[i][1] for i in range(n)], dim=0)
    correct, total = 0, 0
    for start in range(0, n, 64):
        b_img = imgs[start : start + 64].to(device)
        b_tgt = tgts[start : start + 64]
        max_t = max(2, int((b_tgt != PAD_ID).sum(dim=1).max().item()))
        b_tgt = b_tgt[:, :max_t].to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(b_img, b_tgt[:, :-1])
        preds = logits.argmax(dim=-1)
        mask = b_tgt[:, 1:] != PAD_ID
        correct += int(((preds == b_tgt[:, 1:]) & mask).sum().item())
        total += int(mask.sum().item())
    return correct / max(1, total)


def finetune_stage2_on_user_samples(
    epochs: int = 5,
    lr: float = 1.5e-4,
    replay_size: int = 160,
    seed: int = 123,
) -> dict:
    """Fine-tune Math2DTransformer on saved user 2D expressions with synthetic experience replay."""
    if not STAGE2_CKPT_PATH.exists():
        raise FileNotFoundError("Train Stage 2 first (`python -m ml_stage2.train`) before fine-tuning.")

    user_samples = load_user_stage2_samples()
    if not user_samples:
        raise ValueError("No saved Stage 2 user samples yet. Save a corrected expression first.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    # Continue from previous fine-tuned weights if they belong to the current base; the pretrained
    # base file is never written to.
    src = load_finetune_source(STAGE2_CKPT_PATH, STAGE2_FINETUNED_CKPT_PATH, device)
    ckpt = src.checkpoint
    grid_width = int(ckpt.get("grid_width", 24))
    vocab_list = ckpt.get("vocab", VOCAB)
    model = Math2DTransformer(
        vocab_size=len(vocab_list),
        d_model=int(ckpt.get("d_model", 256)),
        nhead=int(ckpt.get("nhead", 8)),
        num_decoder_layers=int(ckpt.get("num_decoder_layers", 3)),
        dim_feedforward=int(ckpt.get("dim_feedforward", 768)),
        grid_width=grid_width,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    user_exact_before = _eval_user_exact(model, user_samples, device)
    val_tok_before = _eval_val_tok_slice(model, device, limit=256)

    bank = build_glyph_banks(seed=42)
    replay_ds = Stage2TrainDataset(bank, epoch_size=replay_size, seed=7000)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    n_user_views = max(48, min(144, len(user_samples) * 16))
    for epoch in range(1, epochs + 1):
        replay_ds.set_epoch(epoch)
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []

        # Experience replay synthetic expressions
        for idx in range(replay_size):
            rx, ry = replay_ds[idx]
            xs.append(rx)
            ys.append(ry)

        # Oversampled & mildly jittered user 2D expressions
        for k in range(n_user_views):
            u_img, u_ids, _ = user_samples[k % len(user_samples)]
            jit = u_img if k < len(user_samples) else _jitter_user_2d_image(u_img, rng)
            xs.append(image_2d_to_tensor(jit))
            ys.append(_pad_token_ids(u_ids))

        mix_ds = TensorDataset(torch.stack(xs, dim=0), torch.stack(ys, dim=0))
        loader = DataLoader(mix_ds, batch_size=32, shuffle=True)

        model.train()
        for b_img, b_tgt in loader:
            b_img = b_img.to(device, non_blocking=True)
            max_t = max(2, int((b_tgt != PAD_ID).sum(dim=1).max().item()))
            b_tgt = b_tgt[:, :max_t].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(b_img, b_tgt[:, :-1])
                loss = criterion(logits.reshape(-1, len(vocab_list)), b_tgt[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    user_exact_after = _eval_user_exact(model, user_samples, device)
    val_tok_after = _eval_val_tok_slice(model, device, limit=256)

    stats = {
        "seconds": round(time.perf_counter() - t0, 2),
        "user_samples": len(user_samples),
        "replay_samples": replay_size,
        "epochs": epochs,
        "user_exact_before": round(user_exact_before, 4),
        "user_exact_after": round(user_exact_after, 4),
        "val_tok_acc_before": round(val_tok_before, 5),
        "val_tok_acc_after": round(val_tok_after, 5),
    }

    # Regression gate: keep the current weights if general accuracy dropped too much.
    reason = None
    if not regression_gate_ok(val_tok_before, val_tok_after, MAX_VAL_TOK_DROP):
        reason = (
            f"Validation token accuracy fell from {val_tok_before:.2%} to {val_tok_after:.2%} "
            f"(allowed drop {MAX_VAL_TOK_DROP:.2%}); the update was discarded."
        )
    reason = reason or base_changed_reason(STAGE2_CKPT_PATH, src.base_sha256)
    if reason:
        prev_state = read_finetune_state(STAGE2_FINETUNED_CKPT_PATH) if src.continued else None
        prev_runs = int((prev_state or {}).get("runs", 0))
        return {**stats, "accepted": False, "reason": reason, "finetuned_runs": prev_runs}

    # Atomic save plus a git-ignored sidecar with the run count (tracked metrics stay untouched).
    state = save_finetuned(
        {
            "model_state_dict": model.state_dict(),
            "vocab": vocab_list,
            "d_model": int(ckpt.get("d_model", 256)),
            "nhead": int(ckpt.get("nhead", 8)),
            "num_decoder_layers": int(ckpt.get("num_decoder_layers", 3)),
            "dim_feedforward": int(ckpt.get("dim_feedforward", 768)),
            "grid_width": grid_width,
            "best_val_expr_rate": ckpt.get("best_val_expr_rate"),
            "best_val_tok_acc": ckpt.get("best_val_tok_acc"),
            "finetuned": True,
        },
        STAGE2_FINETUNED_CKPT_PATH,
        src.base_sha256,
        stats,
        user_samples=len(user_samples),
        continued_from_finetune=src.continued,
    )
    return {**stats, "accepted": True, "finetuned_runs": state["runs"]}
