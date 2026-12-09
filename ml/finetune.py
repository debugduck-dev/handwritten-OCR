"""Fast fine-tuning on user-corrected handwriting samples (with Experience Replay).

Lesson note — Avoiding Catastrophic Forgetting:
    If you fine-tune a trained neural network ONLY on your 10 new drawings of '7'
    and '+', the weights shift aggressively toward those classes and forget all
    the other digits! Mixing your drawings with a balanced "replay" sample from
    the original dataset (plus a small learning rate) adapts the CNN to your
    handwriting while preserving its ~99% general accuracy.
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ml.classes import CLASSES, NUM_CLASSES
from ml.dataset import MathSymbolDataset, build_or_load_dataset, load_user_samples
from ml.finetune_state import base_changed_reason, load_finetune_source, save_finetuned
from ml.model import MathSymbolCNN
from ml.train import FINETUNED_MODEL_PATH, MODEL_PATH, evaluate

# Reject a fine-tune run if validation accuracy drops by more than this (absolute).
MAX_VAL_ACC_DROP = 0.005


def regression_gate_ok(before: float, after: float, max_drop: float) -> bool:
    """True if a fine-tune run kept general accuracy within `max_drop` (absolute) of where it started."""
    return after >= before - max_drop


def finetune_on_user_samples(
    epochs: int = 5,
    lr: float = 3e-4,
    replay_per_class: int = 180,
    seed: int = 123,
) -> dict:
    """Fine-tune the saved MathSymbolCNN checkpoint on saved user handwriting crops."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Base checkpoint not found at {MODEL_PATH}. Run ml/train.py first.")

    ux, uy = load_user_samples()
    if len(uy) == 0:
        raise ValueError("No saved user samples yet! Use 'Save Corrections' in the app first.")

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build a balanced replay slice from the base dataset
    data = build_or_load_dataset()
    x_base, y_base = data["x_train"], data["y_train"]
    replay_x, replay_y = [], []
    for cls_idx in range(NUM_CLASSES):
        idxs = np.where(y_base == cls_idx)[0]
        chosen = rng.choice(idxs, size=min(replay_per_class, len(idxs)), replace=False)
        replay_x.append(x_base[chosen])
        replay_y.append(y_base[chosen])

    # Oversample user drawings so they make up ~25-35% of each fine-tuning epoch
    total_replay = sum(len(a) for a in replay_y)
    repeats = max(2, min(40, int((total_replay * 0.35) / max(len(uy), 1))))
    x_mix = np.concatenate(replay_x + [np.tile(ux, (repeats, 1, 1))], axis=0)
    y_mix = np.concatenate(replay_y + [np.tile(uy, repeats)], axis=0)

    train_loader = DataLoader(MathSymbolDataset(x_mix, y_mix, augment=True), batch_size=128, shuffle=True)
    val_loader = DataLoader(MathSymbolDataset(data["x_val"], data["y_val"], augment=False), batch_size=512)
    user_loader = DataLoader(MathSymbolDataset(ux, uy, augment=False), batch_size=128)

    model = MathSymbolCNN(num_classes=NUM_CLASSES).to(device)
    # Continue from previous fine-tuned weights if they belong to the current base; the pretrained
    # base file is never written to.
    src = load_finetune_source(MODEL_PATH, FINETUNED_MODEL_PATH, device)
    try:
        model.load_state_dict(src.checkpoint["model_state_dict"])
    except (KeyError, RuntimeError):
        if not src.continued:
            raise
        # The old fine-tune does not fit this model any more: start again from the base.
        src = load_finetune_source(MODEL_PATH, FINETUNED_MODEL_PATH, device, allow_finetuned=False)
        model.load_state_dict(src.checkpoint["model_state_dict"])
    ckpt = src.checkpoint

    criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    _, user_acc_before, _, _ = evaluate(model, user_loader, criterion, device)
    _, val_acc_before, _, _ = evaluate(model, val_loader, criterion, device)

    for _ in range(epochs):
        model.train()
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()

    _, user_acc_after, _, _ = evaluate(model, user_loader, criterion, device)
    _, val_acc_after, _, _ = evaluate(model, val_loader, criterion, device)

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "seconds": elapsed,
        "user_samples": int(len(uy)),
        "user_acc_before": round(user_acc_before, 4),
        "user_acc_after": round(user_acc_after, 4),
        "val_acc_before": round(val_acc_before, 4),
        "val_acc_after": round(val_acc_after, 4),
    }

    # Regression gate: keep the current weights if general accuracy dropped too much.
    if not regression_gate_ok(val_acc_before, val_acc_after, MAX_VAL_ACC_DROP):
        return {
            **report,
            "accepted": False,
            "reason": (
                f"Validation accuracy fell from {val_acc_before:.2%} to {val_acc_after:.2%} "
                f"(allowed drop {MAX_VAL_ACC_DROP:.2%}); the update was discarded."
            ),
        }

    changed = base_changed_reason(MODEL_PATH, src.base_sha256)
    if changed:
        return {**report, "accepted": False, "reason": changed}

    # Atomically save the updated weights (preserving temperature calibration) plus a git-ignored
    # sidecar with the run count; the tracked metrics.json keeps describing the base model only.
    state = save_finetuned(
        {
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "val_acc": val_acc_after,
            "temperature": float(ckpt.get("temperature", 1.0)),
            "finetuned": True,
        },
        FINETUNED_MODEL_PATH,
        src.base_sha256,
        report,
        user_samples=int(len(uy)),
        continued_from_finetune=src.continued,
    )
    return {**report, "accepted": True, "finetuned_runs": state["runs"]}


if __name__ == "__main__":
    result = finetune_on_user_samples()
    print("[finetune] Complete:", json.dumps(result, indent=2))
