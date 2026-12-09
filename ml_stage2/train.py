r"""CUDA training, beam-search evaluation, and diagnostic plotting for Stage 2 Math2DTransformer.

Lesson note — Teacher Forcing vs Autoregressive Inference:
    - During training (Teacher Forcing), we feed the ground-truth prefix
      `<bos>, t_1, ..., t_{n-1}` into the decoder in parallel using a causal
      triangular mask, predicting `t_1, ..., t_n, <eos>` in one fast GPU pass.
    - At test time, the model sees NO ground-truth tokens and must generate one
      token at a time using its own previous predictions + Beam Search.
    - That is why we report BOTH Teacher-Forced Token Accuracy AND true
      Expression Exact-Match Rate (ExpRate) + SymPy Symbolic Equivalence!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ml.finetune_state import discard_finetuned
from ml.train import CHECKPOINT_DIR
from ml_stage2.crohme_data import build_or_load_crohme
from ml_stage2.model import Math2DTransformer
from ml_stage2.preprocess_2d import image_2d_to_tensor, normalize_2d_expression
from ml_stage2.synth_2d import (
    CATEGORIES,
    Stage2FixedDataset,
    Stage2TrainDataset,
    _augment_expression_img,
    build_glyph_banks,
    build_or_load_val_test,
)
from ml_stage2.vocab import BOS_ID, EOS_ID, PAD_ID, VOCAB, VOCAB_SIZE, decode_ids, tokens_to_latex
from pipeline.latex_solver import are_latex_equivalent

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STAGE2_CKPT_PATH = CHECKPOINT_DIR / "math_2d_transformer.pt"
# Fine-tuned weights live in a separate, git-ignored file so the pretrained base is never overwritten.
# Delete it to revert to the base model.
STAGE2_FINETUNED_CKPT_PATH = CHECKPOINT_DIR / "math_2d_transformer.finetuned.pt"
STAGE2_METRICS_PATH = CHECKPOINT_DIR / "stage2_metrics.json"
STAGE2_CURVES_PATH = CHECKPOINT_DIR / "stage2_curves.png"
STAGE2_PREDICTIONS_PATH = CHECKPOINT_DIR / "stage2_predictions.png"
EXPERIMENTS_DIR = CHECKPOINT_DIR / "experiments"  # one folder per training run (git-ignored)


def _token_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
    preds = logits.argmax(dim=-1)
    mask = targets != PAD_ID
    correct = int(((preds == targets) & mask).sum().item())
    total = int(mask.sum().item())
    return correct, total


@torch.no_grad()
def evaluate_val(
    model: Math2DTransformer,
    val_loader: DataLoader,
    val_ds: Stage2FixedDataset,
    criterion: nn.Module,
    device: torch.device,
    expr_limit: int = 512,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    correct_toks = 0
    total_toks = 0
    use_bf16 = device.type == "cuda"

    for imgs, tgt_ids in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        max_t = max(2, int((tgt_ids != PAD_ID).sum(dim=1).max().item()))
        tgt_ids = tgt_ids[:, :max_t].to(device, non_blocking=True)
        tgt_in, tgt_out = tgt_ids[:, :-1], tgt_ids[:, 1:]
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(imgs, tgt_in)
            loss = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1))
        total_loss += float(loss.item())
        n_batches += 1
        c, t = _token_accuracy(logits, tgt_out)
        correct_toks += c
        total_toks += t

    # Fast batched greedy Expression Exact-Match Rate on subset of validation set
    limit = min(expr_limit, len(val_ds))
    exact_matches = 0
    for start in range(0, limit, 64):
        end = min(limit, start + 64)
        batch_imgs = torch.stack([val_ds[i][0] for i in range(start, end)], dim=0).to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred_seqs = model.decode_greedy_batch(batch_imgs, max_len=64)
        for offset, pred_ids in enumerate(pred_seqs):
            gt_ids = [
                int(x)
                for x in val_ds.token_ids[start + offset].tolist()
                if int(x) not in (PAD_ID, BOS_ID, EOS_ID)
            ]
            if pred_ids == gt_ids:
                exact_matches += 1

    return (
        total_loss / max(1, n_batches),
        correct_toks / max(1, total_toks),
        exact_matches / max(1, limit),
    )


def save_stage2_curves(history: list[dict], out_path: Path = STAGE2_CURVES_PATH) -> None:
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=140)
    fig.patch.set_facecolor("#f6f4ee")

    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train Loss", color="#18181b", linewidth=2)
    ax1.plot(epochs, [h["val_loss"] for h in history], label="Val Loss", color="#1d4ed8", linewidth=2)
    ax1.set_title("Cross-Entropy Loss (Label Smoothing 0.05)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.25)
    ax1.legend(frameon=False)

    ax2.plot(epochs, [h["train_tok_acc"] * 100 for h in history], label="Train Token Acc", color="#18181b", linewidth=1.8, linestyle="--")
    ax2.plot(epochs, [h["val_tok_acc"] * 100 for h in history], label="Val Token Acc", color="#1d4ed8", linewidth=2)
    ax2.plot(epochs, [h["val_expr_rate"] * 100 for h in history], label="Val Exact ExpRate (Greedy)", color="#15803d", linewidth=2.2)
    ax2.set_title("Token Accuracy vs Exact Expression Rate (%)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Percent (%)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_stage2_predictions_grid(records: list[dict], test_ds: Stage2FixedDataset, out_path: Path = STAGE2_PREDICTIONS_PATH) -> None:
    """Save a 12-tile visual showcase of held-out test images with GT vs Beam-Search Pred."""
    picked: list[dict] = []
    for cat in CATEGORIES:
        cat_items = [r for r in records if r["category"] == cat]
        if cat_items:
            picked.extend(cat_items[:2])
    picked = picked[:12]

    fig, axes = plt.subplots(4, 3, figsize=(14, 9.5), dpi=140)
    fig.patch.set_facecolor("#f6f4ee")

    for ax, rec in zip(axes.flat, picked):
        img = test_ds.images[rec["index"]]
        ax.imshow(255 - img, cmap="gray", vmin=0, vmax=255)
        ok = rec["symbolic_match"]
        color = "#15803d" if ok else "#b91c1c"
        status = "EXACT" if rec["exact_match"] else ("EQUIV" if ok else "MISS")
        ax.set_title(
            f"[{rec['category']}] {status}\nGT:   {rec['gt_latex']}\nPred: {rec['pred_latex']}",
            fontsize=8.3,
            fontfamily="monospace",
            color=color,
            pad=4,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(color)
            sp.set_linewidth(1.4)

    for ax in list(axes.flat)[len(picked):]:
        ax.axis("off")

    fig.suptitle("Stage 2 Held-Out Test Predictions (Beam Width = 4)", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


@torch.no_grad()
def evaluate_test_beam(
    model: Math2DTransformer,
    test_ds: Stage2FixedDataset,
    criterion: nn.Module,
    device: torch.device,
    beam_width: int = 4,
    symbolic: bool = True,
) -> tuple[dict, list[dict]]:
    """Run full held-out test evaluation (Teacher-Forced Token Acc + Beam ExpRate + SymPy Equivalence).

    symbolic=False skips the SymPy equivalence check (it dominates the run time on real data);
    symbolic accuracy is then reported equal to ExpRate.
    """
    model.eval()
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    use_bf16 = device.type == "cuda"

    correct_toks, total_toks = 0, 0
    for imgs, tgt_ids in test_loader:
        imgs = imgs.to(device, non_blocking=True)
        tgt_ids = tgt_ids.to(device, non_blocking=True)
        tgt_in, tgt_out = tgt_ids[:, :-1], tgt_ids[:, 1:]
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(imgs, tgt_in)
            _ = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1))
        c, t = _token_accuracy(logits, tgt_out)
        correct_toks += c
        total_toks += t

    records: list[dict] = []
    exact_hits = 0
    sym_hits = 0
    unique_cats = [str(c) for c in dict.fromkeys(test_ds.categories.tolist())]
    cat_order = [c for c in CATEGORIES if c in unique_cats] + [c for c in unique_cats if c not in CATEGORIES]
    cat_stats: dict[str, dict[str, int]] = {c: {"total": 0, "exact": 0, "sym": 0} for c in cat_order}

    for i in range(len(test_ds)):
        img_t, gt_t = test_ds[i]
        img_t = img_t.unsqueeze(0).to(device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
            pred_ids, _, _ = model.decode_beam(img_t, beam_width=beam_width, max_len=64)

        gt_ids = [int(x) for x in gt_t.tolist() if int(x) not in (PAD_ID, BOS_ID, EOS_ID)]
        pred_latex = tokens_to_latex(decode_ids(pred_ids))
        gt_latex = tokens_to_latex(decode_ids(gt_ids))
        cat = str(test_ds.categories[i])

        exact = pred_ids == gt_ids
        sym_ok = True if exact else (symbolic and are_latex_equivalent(pred_latex, gt_latex))
        exact_hits += int(exact)
        sym_hits += int(sym_ok)

        if cat in cat_stats:
            cat_stats[cat]["total"] += 1
            cat_stats[cat]["exact"] += int(exact)
            cat_stats[cat]["sym"] += int(sym_ok)

        records.append({
            "index": i,
            "category": cat,
            "gt_latex": gt_latex,
            "pred_latex": pred_latex,
            "exact_match": exact,
            "symbolic_match": sym_ok,
        })

    n = max(1, len(test_ds))
    per_cat = {
        cat: {
            "count": st["total"],
            "expr_rate": round(st["exact"] / max(1, st["total"]), 4),
            "symbolic_acc": round(st["sym"] / max(1, st["total"]), 4),
        }
        for cat, st in cat_stats.items()
    }
    summary = {
        "test_token_acc": round(correct_toks / max(1, total_toks), 5),
        "test_expr_rate": round(exact_hits / n, 5),
        "test_symbolic_acc": round(sym_hits / n, 5),
        "per_category": per_cat,
    }
    return summary, records


class MixedStage2TrainDataset(Dataset):
    """Mixes real human CROHME 2D expressions with on-the-fly synthetic math expressions."""

    def __init__(
        self,
        synth_ds: Stage2TrainDataset,
        crohme_imgs: np.ndarray,
        crohme_ids: np.ndarray,
        crohme_ratio: float = 0.35,
        seed: int = 100,
    ):
        self.synth_ds = synth_ds
        self.crohme_imgs = crohme_imgs
        self.crohme_ids = crohme_ids
        self.crohme_ratio = float(crohme_ratio) if len(crohme_imgs) > 0 else 0.0
        self.base_seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        self.synth_ds.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.synth_ds)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.base_seed + self._epoch * 2_000_003 + idx)
        if self.crohme_ratio > 0.0 and rng.random() < self.crohme_ratio:
            ci = int(rng.integers(0, len(self.crohme_imgs)))
            aug = _augment_expression_img(self.crohme_imgs[ci], rng)
            norm = normalize_2d_expression(aug, pad=6, rng=rng)
            return image_2d_to_tensor(norm), torch.from_numpy(self.crohme_ids[ci].astype(np.int64))
        return self.synth_ds[idx]


def train_stage2(
    epochs: int = 20,
    epoch_size: int = 14000,
    batch_size: int = 96,
    lr: float = 1e-3,
    num_workers: int = 0,
    val_expr_limit: int = 256,
    beam_width: int = 4,
    grid_width: int = 48,
    resume_path: str | None = None,
    use_crohme: bool = False,
    crohme_ratio: float = 0.35,
    seed: int = 42,
    out_dir: Path | None = None,
    symbolic_eval: bool = True,
) -> dict:
    """Train the 2D model.

    With `out_dir`, everything the run produces (best.pt, metrics.json, log.jsonl, plots) goes
    there and the shipped checkpoint is left alone. Without it (the old behaviour) the run writes
    the shipped files in checkpoints/ directly.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "best.pt"
        metrics_path = out_dir / "metrics.json"
        curves_path = out_dir / "curves.png"
        predictions_path = out_dir / "predictions.png"
        log_path: Path | None = out_dir / "log.jsonl"
        log_path.write_text("", encoding="utf-8")
        print(f"[stage2 train] Run folder: {out_dir} (the shipped model is not touched)", flush=True)
    else:
        ckpt_path, metrics_path = STAGE2_CKPT_PATH, STAGE2_METRICS_PATH
        curves_path, predictions_path, log_path = STAGE2_CURVES_PATH, STAGE2_PREDICTIONS_PATH, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[stage2 train] Device: {device} ({device_name})")

    bank = build_glyph_banks(seed=42)
    synth_train_ds = Stage2TrainDataset(bank, epoch_size=epoch_size, seed=100)
    val_ds, test_ds = build_or_load_val_test(bank)

    crohme_test_ds: Stage2FixedDataset | None = None
    crohme_train_count = 0
    if use_crohme:
        crohme_imgs, crohme_ids, crohme_test_ds = build_or_load_crohme()
        crohme_train_count = int(len(crohme_imgs))
        train_ds: Dataset = MixedStage2TrainDataset(
            synth_train_ds, crohme_imgs, crohme_ids, crohme_ratio=crohme_ratio, seed=seed + 500
        )
        print(
            f"[stage2 train] Real+Synthetic mix enabled: crohme_ratio={crohme_ratio:.2f} "
            f"(CROHME train={crohme_train_count}, held-out test={len(crohme_test_ds)})",
            flush=True,
        )
    else:
        train_ds = synth_train_ds

    dl_kwargs = {
        "batch_size": batch_size,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        dl_kwargs.update({"num_workers": num_workers, "persistent_workers": True})

    train_loader = DataLoader(train_ds, shuffle=True, **dl_kwargs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))

    model = Math2DTransformer(grid_width=grid_width).to(device)
    if resume_path:
        ckpt_in = torch.load(resume_path, map_location=device, weights_only=True)
        src_sd = ckpt_in["model_state_dict"]
        dst_sd = model.state_dict()
        old_v = int(src_sd["tok_emb.weight"].shape[0])
        if old_v == model.vocab_size:
            model.load_state_dict(src_sd, strict=True)
            print(f"[stage2 train] Warm-started from {resume_path} -> 12x{grid_width} grid ({12 * grid_width} tokens)", flush=True)
        else:
            # Transfer all encoder/decoder weights + first old_v embedding/head rows for vocab expansion
            for key, val in src_sd.items():
                if key in dst_sd and dst_sd[key].shape == val.shape:
                    dst_sd[key].copy_(val)
                elif key in ("tok_emb.weight", "lm_head.weight") and val.shape[0] <= dst_sd[key].shape[0]:
                    dst_sd[key][: val.shape[0]].copy_(val)
                elif key == "lm_head.bias" and val.shape[0] <= dst_sd[key].shape[0]:
                    dst_sd[key][: val.shape[0]].copy_(val)
            model.load_state_dict(dst_sd, strict=True)
            print(
                f"[stage2 train] Warm-started with vocab expansion ({old_v} -> {model.vocab_size} tokens) "
                f"from {resume_path} -> 12x{grid_width} grid",
                flush=True,
            )
    print(f"[stage2 train] Math2DTransformer params: {model.count_parameters():,}")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, betas=(0.9, 0.98))

    warmup_epochs = min(2, max(1, epochs // 10))

    def _lr_lambda(ep_idx: int) -> float:
        if epochs <= 1:
            return 1.0
        if ep_idx < warmup_epochs:
            return 0.15 + 0.85 * ((ep_idx + 1) / warmup_epochs)
        progress = (ep_idx - warmup_epochs) / max(1, epochs - warmup_epochs)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = 2e-5 / lr
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    use_bf16 = device.type == "cuda"
    best_score = (-1.0, -1.0)
    history: list[dict] = []
    t_all = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        train_ds.set_epoch(epoch)
        model.train()
        tr_loss = 0.0
        n_batches = 0
        tr_corr, tr_tot = 0, 0

        for imgs, tgt_ids in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            max_t = max(2, int((tgt_ids != PAD_ID).sum(dim=1).max().item()))
            tgt_ids = tgt_ids[:, :max_t].to(device, non_blocking=True)
            tgt_in, tgt_out = tgt_ids[:, :-1], tgt_ids[:, 1:]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(imgs, tgt_in)
                loss = criterion(logits.reshape(-1, VOCAB_SIZE), tgt_out.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss += float(loss.item())
            n_batches += 1
            c, t = _token_accuracy(logits, tgt_out)
            tr_corr += c
            tr_tot += t

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        val_loss, val_tok_acc, val_expr_rate = evaluate_val(
            model, val_loader, val_ds, criterion, device, expr_limit=val_expr_limit
        )
        ep_sec = time.perf_counter() - t_ep
        tr_tok_acc = tr_corr / max(1, tr_tot)

        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss / max(1, n_batches), 4),
            "train_tok_acc": round(tr_tok_acc, 5),
            "val_loss": round(val_loss, 4),
            "val_tok_acc": round(val_tok_acc, 5),
            "val_expr_rate": round(val_expr_rate, 5),
            "lr": round(current_lr, 6),
            "seconds": round(ep_sec, 2),
        }
        history.append(row)
        if log_path is not None:  # one line per epoch, so a crash keeps the history
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

        score = (val_expr_rate, val_tok_acc)
        marker = ""
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocab": VOCAB,
                    "d_model": 256,
                    "nhead": 8,
                    "num_decoder_layers": 3,
                    "dim_feedforward": 768,
                    "grid_width": grid_width,
                    "best_val_expr_rate": val_expr_rate,
                    "best_val_tok_acc": val_tok_acc,
                    "epoch": epoch,
                },
                ckpt_path,
            )
            marker = "  [saved best]"

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"tr_loss={row['train_loss']:.4f} tr_tok={tr_tok_acc*100:.2f}% | "
            f"val_loss={val_loss:.4f} val_tok={val_tok_acc*100:.2f}% "
            f"val_expr={val_expr_rate*100:.2f}% | {ep_sec:.1f}s{marker}",
            flush=True,
        )

    total_sec = time.perf_counter() - t_all
    save_stage2_curves(history, curves_path)

    # Old fine-tuned weights belong to the previous base model. They would be ignored anyway (their
    # sidecar records the old base's hash), but remove them once this run has written a new base.
    if out_dir is None and history and STAGE2_FINETUNED_CKPT_PATH.exists():
        discard_finetuned(STAGE2_FINETUNED_CKPT_PATH)
        print(f"[stage2] Removed stale fine-tuned weights -> {STAGE2_FINETUNED_CKPT_PATH}", flush=True)

    # Load best checkpoint and run full beam-search evaluation on held-out test set
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    t_eval = time.perf_counter()
    test_summary, test_records = evaluate_test_beam(
        model, test_ds, criterion, device, beam_width=beam_width, symbolic=symbolic_eval
    )
    eval_sec = time.perf_counter() - t_eval
    save_stage2_predictions_grid(test_records, test_ds, predictions_path)

    metrics = {
        "architecture": f"ResNet-SE (12×{grid_width} Grid) + 2D Sinusoidal PE + 3-Layer Transformer Decoder",
        "parameters": model.count_parameters(),
        "device": device_name,
        "vocab_size": VOCAB_SIZE,
        "input_shape": [1, 96, 384],
        "grid_width": grid_width,
        "visual_tokens": 12 * grid_width,
        "epoch_samples": epoch_size,
        "use_crohme": use_crohme,
        "crohme_ratio": crohme_ratio if use_crohme else 0.0,
        "crohme_train_samples": crohme_train_count,
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "epochs": epochs,
        "best_epoch": int(ckpt.get("epoch", 0)),
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "resume_from": str(resume_path) if resume_path else None,
        "beam_width": beam_width,
        "train_seconds": round(total_sec, 1),
        "test_eval_seconds": round(eval_sec, 1),
        "best_val_expr_rate": round(best_score[0], 5),
        "best_val_tok_acc": round(best_score[1], 5),
        **test_summary,
        "history": history,
    }

    if crohme_test_ds is not None and len(crohme_test_ds) > 0:
        t_cr = time.perf_counter()
        cr_summary, _ = evaluate_test_beam(
            model, crohme_test_ds, criterion, device, beam_width=beam_width, symbolic=symbolic_eval
        )
        cr_sec = time.perf_counter() - t_cr
        metrics["crohme_test_samples"] = len(crohme_test_ds)
        metrics["crohme_test_token_acc"] = cr_summary["test_token_acc"]
        metrics["crohme_test_expr_rate"] = cr_summary["test_expr_rate"]
        metrics["crohme_test_symbolic_acc"] = cr_summary["test_symbolic_acc"]
        metrics["crohme_per_split"] = cr_summary["per_category"]
        metrics["crohme_eval_seconds"] = round(cr_sec, 1)
        print(
            f"[stage2 done] Held-out CROHME ({len(crohme_test_ds)} real expressions): "
            f"Token Acc={cr_summary['test_token_acc']*100:.2f}% | "
            f"ExpRate={cr_summary['test_expr_rate']*100:.2f}% | "
            f"Symbolic={cr_summary['test_symbolic_acc']*100:.2f}% | "
            f"per_split={json.dumps(cr_summary['per_category'])}",
            flush=True,
        )

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"\n[stage2 done] Trained in {total_sec:.1f}s | "
        f"Test Token Acc: {metrics['test_token_acc']*100:.2f}% | "
        f"Test Exact ExpRate (beam={beam_width}): {metrics['test_expr_rate']*100:.2f}% | "
        f"Test Symbolic Acc: {metrics['test_symbolic_acc']*100:.2f}%"
    )
    print(f"[stage2 done] Per-category: {json.dumps(metrics['per_category'])}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--epoch-size", type=int, default=14000)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--val-expr-limit", type=int, default=256)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--grid-width", type=int, default=48, choices=[24, 48])
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--use-crohme", action="store_true")
    parser.add_argument("--crohme-ratio", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--run-name", type=str, default=None,
        help="write this run to checkpoints/experiments/<name>/ (default: a timestamped name)",
    )
    parser.add_argument(
        "--write-shipped", action="store_true",
        help="old behaviour: overwrite the shipped checkpoints/math_2d_transformer.pt and its metrics",
    )
    parser.add_argument("--no-symbolic", action="store_true", help="skip the slow SymPy equivalence check in evaluation")
    args = parser.parse_args()
    if args.write_shipped and args.run_name:
        parser.error("--run-name and --write-shipped are mutually exclusive")
    run_dir = None
    if not args.write_shipped:
        run_dir = EXPERIMENTS_DIR / (args.run_name or time.strftime("run-%Y%m%d-%H%M%S"))

    train_stage2(
        epochs=args.epochs,
        epoch_size=args.epoch_size,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.workers,
        val_expr_limit=args.val_expr_limit,
        beam_width=args.beam_width,
        grid_width=args.grid_width,
        resume_path=args.resume,
        use_crohme=args.use_crohme,
        crohme_ratio=args.crohme_ratio,
        seed=args.seed,
        out_dir=run_dir,
        symbolic_eval=not args.no_symbolic,
    )
