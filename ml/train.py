"""Training & evaluation loop for MathSymbolCNN (PyTorch + RTX CUDA).

Lesson note — The Core Supervised Learning Loop (per batch):
    1. Forward pass:   logits = model(images)
    2. Compute loss:   loss = criterion(logits, labels)
    3. Zero gradients: optimizer.zero_grad()
    4. Backprop:       loss.backward()        (computes dLoss / dWeight for every parameter)
    5. Weight update:  optimizer.step()       (nudges weights downhill via AdamW)

    We always split data into THREE sets:
      - Train set:      model learns weights from these images (with random augmentation).
      - Validation set: checked every epoch to pick the best checkpoint (NO weight updates).
      - Test set:       touched ONLY once at the very end for an honest final score.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from ml.classes import CLASS_TO_DISPLAY, CLASSES, NUM_CLASSES
from ml.dataset import MathSymbolDataset, build_or_load_dataset, load_user_samples
from ml.finetune_state import discard_finetuned
from ml.model import MathSymbolCNN

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
MODEL_PATH = CHECKPOINT_DIR / "math_cnn.pt"
# Fine-tuned weights live in a separate, git-ignored file so the pretrained base is never overwritten.
# Delete it to revert to the base model.
FINETUNED_MODEL_PATH = CHECKPOINT_DIR / "math_cnn.finetuned.pt"
METRICS_PATH = CHECKPOINT_DIR / "metrics.json"
CONFUSION_PATH = CHECKPOINT_DIR / "confusion_matrix.png"
CURVES_PATH = CHECKPOINT_DIR / "training_curves.png"


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate loss, accuracy, and collect all predictions/targets."""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)

        preds = logits.argmax(dim=1)
        bs = targets.size(0)
        total_loss += loss.item() * bs
        total_correct += (preds == targets).sum().item()
        total_samples += bs
        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    acc = total_correct / max(total_samples, 1)
    return avg_loss, acc, np.concatenate(all_preds), np.concatenate(all_targets)


@torch.no_grad()
def _collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list, targets_list = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits_list.append(model(images).detach().cpu())
        targets_list.append(targets.cpu())
    return torch.cat(logits_list, dim=0), torch.cat(targets_list, dim=0)


def fit_temperature(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float]:
    """Fit post-hoc Temperature Scaling scalar T on validation logits for calibrated confidence."""
    logits, targets = _collect_logits(model, val_loader, device)
    nll_before = float(F.cross_entropy(logits, targets).item())

    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=60)

    def _closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(0.25, 5.0)
        loss = F.cross_entropy(logits / temp, targets)
        loss.backward()
        return loss

    optimizer.step(_closure)
    temperature = float(torch.exp(log_temp).clamp(0.25, 5.0).item())
    nll_after = float(F.cross_entropy(logits / temperature, targets).item())
    return round(temperature, 4), round(nll_before, 4), round(nll_after, 4)


def save_plots(
    history: list[dict],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Save training/validation curves and a normalized confusion matrix heatmap."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Learning curves (Loss & Accuracy over epochs)
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", marker="o", linewidth=2)
    ax1.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", marker="s", linewidth=2)
    ax1.set_title("Cross-Entropy Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(epochs, [h["train_acc"] * 100 for h in history], label="Train Acc", marker="o", linewidth=2)
    ax2.plot(epochs, [h["val_acc"] * 100 for h in history], label="Val Acc", marker="s", linewidth=2)
    ax2.set_title("Classification Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(bottom=max(80, min(h["train_acc"] * 100 for h in history) - 2), top=100.2)
    ax2.grid(alpha=0.25)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(CURVES_PATH, dpi=130)
    plt.close(fig)

    # 2. Confusion matrix (shows exactly which symbol pairs get confused!)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    labels = [CLASS_TO_DISPLAY[c] for c in CLASSES]

    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted Symbol", fontsize=11)
    ax.set_ylabel("True Symbol", fontsize=11)
    ax.set_title("Test-Set Confusion Matrix (Row-Normalized)", fontsize=12)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            val = cm_norm[i, j]
            if val >= 0.005:
                txt = f"{val * 100:.1f}" if i == j else f"{cm[i, j]}"
                ax.text(
                    j,
                    i,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if val > 0.55 else "#1e293b",
                )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(CONFUSION_PATH, dpi=130)
    plt.close(fig)


def train_model(
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    include_user_samples: bool = True,
    seed: int = 42,
) -> dict:
    """Train MathSymbolCNN from scratch and save the best checkpoint + diagnostics."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[train] Device: {device} ({device_name})")

    data = build_or_load_dataset()
    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    x_test, y_test = data["x_test"], data["y_test"]

    user_count = 0
    if include_user_samples:
        ux, uy = load_user_samples()
        user_count = len(uy)
        if user_count > 0:
            # Repeat user handwriting slightly so it has noticeable weight in training
            repeats = max(1, min(15, 300 // max(user_count, 1)))
            x_train = np.concatenate([x_train, np.tile(ux, (repeats, 1, 1))], axis=0)
            y_train = np.concatenate([y_train, np.tile(uy, repeats)], axis=0)
            print(f"[train] Included {user_count} saved user handwriting samples (x{repeats}).")

    train_ds = MathSymbolDataset(x_train, y_train, augment=True)
    val_ds = MathSymbolDataset(x_val, y_val, augment=False)
    test_ds = MathSymbolDataset(x_test, y_test, augment=False)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0, pin_memory=pin)

    model = MathSymbolCNN(num_classes=NUM_CLASSES).to(device)
    print(f"[train] MathSymbolCNN parameters: {model.count_parameters():,}")

    # Label smoothing (0.05) improves probability calibration & prevents overconfidence
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    history: list[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            bs = targets.size(0)
            running_loss += loss.item() * bs
            running_correct += (logits.argmax(dim=1) == targets).sum().item()
            running_total += bs

        scheduler.step()
        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        ep_sec = time.perf_counter() - ep_start

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": CLASSES,
                    "val_acc": best_val_acc,
                    "epoch": epoch,
                },
                MODEL_PATH,
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 5),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 5),
                "lr": round(optimizer.param_groups[0]["lr"], 6),
                "seconds": round(ep_sec, 2),
            }
        )
        star = " *best*" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{epochs} ({ep_sec:4.1f}s) | "
            f"train loss {train_loss:.4f} acc {train_acc * 100:6.2f}% | "
            f"val loss {val_loss:.4f} acc {val_acc * 100:6.2f}%{star}",
            flush=True,
        )

    total_sec = time.perf_counter() - t_start

    # Load best checkpoint, calibrate temperature on validation set, and run final test evaluation
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])

    temperature, val_nll_before, val_nll_after = fit_temperature(model, val_loader, device)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "val_acc": best_val_acc,
            "epoch": ckpt.get("epoch", epochs),
            "temperature": temperature,
        },
        MODEL_PATH,
    )

    test_loss, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion, device)

    is_real_test = data.get("is_real_test")
    if is_real_test is not None and bool(np.any(is_real_test)):
        real_mask = np.asarray(is_real_test, dtype=bool)
        real_human_test_samples = int(real_mask.sum())
        real_human_test_acc = round(float((y_pred[real_mask] == y_true[real_mask]).mean()), 5)
    else:
        real_human_test_samples = 0
        real_human_test_acc = test_acc

    per_class_acc: dict[str, float] = {}
    for i, cls_name in enumerate(CLASSES):
        mask = y_true == i
        per_class_acc[cls_name] = round(float((y_pred[mask] == i).mean()), 4) if mask.any() else 0.0

    save_plots(history, y_true, y_pred)

    metrics = {
        "architecture": "MathSymbolCNN-SE (3-stage Residual + SE Attention + Quadrant Pooling)",
        "parameters": model.count_parameters(),
        "device": device_name,
        "classes": CLASSES,
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "test_samples": int(len(y_test)),
        "real_human_test_samples": real_human_test_samples,
        "real_human_test_acc": real_human_test_acc,
        "temperature": temperature,
        "val_nll_before": val_nll_before,
        "val_nll_after": val_nll_after,
        "user_samples_used": int(user_count),
        "epochs": epochs,
        "train_seconds": round(total_sec, 2),
        "best_val_acc": round(best_val_acc, 5),
        "test_loss": round(test_loss, 4),
        "test_acc": round(test_acc, 5),
        "per_class_acc": per_class_acc,
        "history": history,
        "finetuned_runs": 0,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\n[train] Done in {total_sec:.1f}s!")
    print(
        f"[train] Best Val Acc: {best_val_acc * 100:.2f}% | "
        f"Test Acc: {test_acc * 100:.2f}% | "
        f"Real-Human Test Acc ({real_human_test_samples:,}): {real_human_test_acc * 100:.2f}%"
    )
    print(f"[train] Temperature calibration: T={temperature:.4f} (val NLL {val_nll_before:.4f} -> {val_nll_after:.4f})")
    print(f"[train] Saved weights -> {MODEL_PATH}")
    if FINETUNED_MODEL_PATH.exists():
        # Old fine-tuned weights belong to the previous base model (and would be ignored anyway,
        # since their sidecar records the old base's hash); remove them and their sidecar.
        discard_finetuned(FINETUNED_MODEL_PATH)
        print(f"[train] Removed stale fine-tuned weights -> {FINETUNED_MODEL_PATH}")
    print(f"[train] Saved confusion matrix -> {CONFUSION_PATH}")
    return metrics


if __name__ == "__main__":
    train_model()
