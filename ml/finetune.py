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
from ml.model import MathSymbolCNN
from ml.train import METRICS_PATH, MODEL_PATH, evaluate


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
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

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

    # Atomically save updated weights (preserving temperature calibration)
    tmp_path = MODEL_PATH.with_suffix(".pt.tmp")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "val_acc": val_acc_after,
            "temperature": float(ckpt.get("temperature", 1.0)),
            "finetuned": True,
        },
        tmp_path,
    )
    tmp_path.replace(MODEL_PATH)

    elapsed = round(time.perf_counter() - t0, 2)

    # Update metrics.json if present
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    else:
        metrics = {}
    metrics["best_val_acc"] = round(val_acc_after, 5)
    metrics["user_samples_used"] = int(len(uy))
    metrics["finetuned_runs"] = int(metrics.get("finetuned_runs", 0)) + 1
    metrics["last_finetune"] = {
        "seconds": elapsed,
        "user_samples": int(len(uy)),
        "user_acc_before": round(user_acc_before, 4),
        "user_acc_after": round(user_acc_after, 4),
        "val_acc_before": round(val_acc_before, 4),
        "val_acc_after": round(val_acc_after, 4),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics["last_finetune"]


if __name__ == "__main__":
    result = finetune_on_user_samples()
    print("[finetune] Complete:", json.dumps(result, indent=2))
