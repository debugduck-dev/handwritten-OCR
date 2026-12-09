r"""Stage 2 End-to-End 2D Vision-to-LaTeX Encoder-Decoder (ResNet-SE + 2D PE + Transformer Decoder).

Lesson note — Why Vision-to-LaTeX Beats Sliding-Window CNNs on 2D Math:
    1. 12x24 Spatial Grid (288 visual tokens): A stride-2 stem plus two pooling
       stages maps (96, 384) -> (12, 24), preserving full vertical resolution for
       stacked fractions (\frac) and exponents (x^{2}) while keeping Transformer
       cross-attention fast.
    2. 2D Sinusoidal Positional Encoding: Half the channels encode row (y), half
       encode column (x), letting attention tell "numerator above bar" apart from
       "denominator below bar".
    3. Cross-Attention Decoder: At each autoregressive step, the Transformer
       attends directly to the exact 2D image region needed to emit the next
       LaTeX token (`\frac`, `{`, numerator, `}`, `{`, denominator, `}`).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.model import ConvResidualBlock, SEBlock
from ml_stage2.vocab import BOS_ID, EOS_ID, ID_TO_TOKEN, MAX_SEQ_LEN, PAD_ID, VOCAB_SIZE


class ResidualStageNoPool(nn.Module):
    """Two 3x3 convolutions with BatchNorm, SE attention, and residual skip without downsampling."""

    def __init__(self, in_ch: int, out_ch: int, dropout2d: float = 0.10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch, reduction=8)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.drop = nn.Dropout2d(dropout2d) if dropout2d > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        out = self.act(out + identity)
        return self.drop(out)


class PositionalEncoding2D(nn.Module):
    """Fixed 2D sinusoidal positional encoding (d_model/2 for row y, d_model/2 for col x)."""

    def __init__(self, d_model: int = 256, height: int = 12, width: int = 48):
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError("d_model must be divisible by 4 for 2D sinusoidal PE")

        half_d = d_model // 2
        div_term = torch.exp(torch.arange(0, half_d, 2, dtype=torch.float32) * (-math.log(10000.0) / half_d))

        pos_y = torch.arange(height, dtype=torch.float32).unsqueeze(1)  # (H, 1)
        pos_x = torch.arange(width, dtype=torch.float32).unsqueeze(1)   # (W, 1)

        pe_y = torch.zeros(height, half_d)
        pe_y[:, 0::2] = torch.sin(pos_y * div_term)
        pe_y[:, 1::2] = torch.cos(pos_y * div_term)

        pe_x = torch.zeros(width, half_d)
        pe_x[:, 0::2] = torch.sin(pos_x * div_term)
        pe_x[:, 1::2] = torch.cos(pos_x * div_term)

        pe_2d = torch.zeros(height, width, d_model)
        pe_2d[:, :, :half_d] = pe_y.unsqueeze(1).expand(height, width, half_d)
        pe_2d[:, :, half_d:] = pe_x.unsqueeze(0).expand(height, width, half_d)

        self.register_buffer("pe", pe_2d.reshape(1, height * width, d_model), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens + self.pe[:, : tokens.size(1), :].to(tokens.dtype)


class PositionalEncoding1D(nn.Module):
    """Standard 1D sinusoidal positional encoding for decoder target sequences."""

    def __init__(self, d_model: int = 256, max_len: int = MAX_SEQ_LEN):
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :].to(x.dtype)


class ResNetSE2DEncoder(nn.Module):
    """ResNet-SE CNN encoder: (B, 1, 96, 384) -> (B, 12*grid_width, 256) with 2D positional encoding."""

    def __init__(self, d_model: int = 256, grid_width: int = 48):
        super().__init__()
        if grid_width not in (24, 48):
            raise ValueError(f"Unsupported grid_width={grid_width}; expected 24 or 48.")
        self.grid_width = grid_width
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )  # -> 48x192
        self.stage1 = ConvResidualBlock(32, 64, dropout2d=0.05)          # -> 24x96
        self.stage2 = ConvResidualBlock(64, 128, dropout2d=0.10)         # -> 12x48
        self.stage3 = ResidualStageNoPool(128, d_model, dropout2d=0.10)  # -> 12x48
        self.pool_w = nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)) if grid_width == 24 else nn.Identity()
        self.pos2d = PositionalEncoding2D(d_model=d_model, height=12, width=grid_width)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(0.10)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feat = self.stem(images)
        feat = self.stage1(feat)
        feat = self.stage2(feat)
        feat = self.stage3(feat)
        feat = self.pool_w(feat)
        b, c, h, w = feat.shape
        tokens = feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        tokens = self.pos2d(tokens)
        return self.drop(self.norm(tokens))


class Math2DTransformer(nn.Module):
    """End-to-end 2D image-to-LaTeX Transformer encoder-decoder."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 256,
        nhead: int = 8,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 768,
        dropout: float = 0.10,
        grid_width: int = 48,
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.grid_width = grid_width
        self.encoder = ResNetSE2DEncoder(d_model=d_model, grid_width=grid_width)

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos1d = PositionalEncoding1D(d_model=d_model, max_len=MAX_SEQ_LEN)
        self.emb_drop = nn.Dropout(dropout)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers, norm=nn.LayerNorm(d_model))
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.encoder(images)

    def decode_step_logits(self, memory: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        """Forward target tokens through causal Transformer decoder and return logits (B, T, V)."""
        t = tgt_ids.size(1)
        tgt = self.tok_emb(tgt_ids) * math.sqrt(self.d_model)
        tgt = self.emb_drop(self.pos1d(tgt))

        causal_mask = torch.triu(
            torch.ones((t, t), device=tgt_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        pad_mask = tgt_ids == PAD_ID
        dec_out = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=pad_mask,
        )
        return self.lm_head(dec_out)

    def forward(self, images: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        memory = self.encode(images)
        return self.decode_step_logits(memory, tgt_ids)

    @torch.no_grad()
    def decode_greedy_batch(self, images: torch.Tensor, max_len: int = 56) -> list[list[int]]:
        """Fast batched greedy decoding for validation ExpRate checks."""
        memory = self.encode(images)
        b = images.size(0)
        ys = torch.full((b, 1), BOS_ID, dtype=torch.long, device=images.device)
        finished = torch.zeros(b, dtype=torch.bool, device=images.device)

        for _ in range(max_len):
            logits = self.decode_step_logits(memory, ys)[:, -1, :]
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, PAD_ID), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == EOS_ID)
            if bool(finished.all()):
                break

        results: list[list[int]] = []
        for row in ys[:, 1:].tolist():
            seq: list[int] = []
            for tid in row:
                if tid == EOS_ID:
                    break
                if tid != PAD_ID:
                    seq.append(tid)
            results.append(seq)
        return results

    @torch.no_grad()
    def decode_beam(
        self,
        image: torch.Tensor,
        beam_width: int = 4,
        max_len: int = 56,
        length_penalty: float = 0.6,
    ) -> tuple[list[int], list[float], list[list[dict]]]:
        """Beam search decoding for one image tensor (1, 1, 96, 384).

        Returns:
            (best_token_ids, per_step_probs, per_step_top3_candidates)
        """
        if image.ndim == 3:
            image = image.unsqueeze(0)
        memory = self.encode(image)  # (1, 576, 256)

        # Each beam: (score_logprob, token_ids, probs, top3_list, ended)
        beams: list[tuple[float, list[int], list[float], list[list[dict]], bool]] = [
            (0.0, [BOS_ID], [], [], False)
        ]

        for _ in range(max_len):
            active = [b for b in beams if not b[4]]
            if not active:
                break

            completed = [b for b in beams if b[4]]
            max_t = max(len(b[1]) for b in active)
            seq_batch = torch.full((len(active), max_t), PAD_ID, dtype=torch.long, device=image.device)
            for idx, b in enumerate(active):
                seq_batch[idx, : len(b[1])] = torch.tensor(b[1], dtype=torch.long, device=image.device)

            mem_exp = memory.expand(len(active), -1, -1)
            logits = self.decode_step_logits(mem_exp, seq_batch)

            new_beams: list[tuple[float, list[int], list[float], list[list[dict]], bool]] = list(completed)
            for idx, (score, seq, probs, top3s, _) in enumerate(active):
                last_pos = len(seq) - 1
                step_logits = logits[idx, last_pos, :]
                step_log_probs = F.log_softmax(step_logits, dim=-1)
                step_probs = torch.exp(step_log_probs)

                top_vals, top_ids = torch.topk(step_log_probs, k=min(beam_width, self.vocab_size))
                top3_cands = [
                    {
                        "token": ID_TO_TOKEN[int(top_ids[k].item())],
                        "confidence": round(float(step_probs[int(top_ids[k].item())].item()), 4),
                    }
                    for k in range(min(3, len(top_ids)))
                ]

                for k in range(len(top_ids)):
                    tid = int(top_ids[k].item())
                    if tid in (PAD_ID, BOS_ID):
                        continue
                    lp = float(top_vals[k].item())
                    p = float(step_probs[tid].item())
                    ended = tid == EOS_ID
                    new_beams.append((
                        score + lp,
                        seq + [tid],
                        probs if ended else probs + [p],
                        top3s if ended else top3s + [top3_cands],
                        ended,
                    ))

            def _norm_score(b_item: tuple[float, list[int], list[float], list[list[dict]], bool]) -> float:
                length = max(1, len(b_item[1]) - 1)
                return b_item[0] / ((5.0 + length) / 6.0) ** length_penalty

            new_beams.sort(key=_norm_score, reverse=True)
            beams = new_beams[:beam_width]
            if all(b[4] for b in beams):
                break

        best = max(
            beams,
            key=lambda b_item: b_item[0] / ((5.0 + max(1, len(b_item[1]) - 1)) / 6.0) ** length_penalty,
        )
        out_ids = [tid for tid in best[1][1:] if tid not in (PAD_ID, BOS_ID, EOS_ID)]
        return out_ids, best[2][: len(out_ids)], best[3][: len(out_ids)]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Math2DTransformer().to(device)
    img = torch.randn(2, 1, 96, 384, device=device)
    tgt = torch.tensor([[1, 27, 30, 13, 31, 30, 5, 31, 2], [1, 4, 19, 5, 2, 0, 0, 0, 0]], device=device)
    with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model(img, tgt)
        loss = out.mean()
    loss.backward()
    model.eval()
    greedy = model.decode_greedy_batch(img, max_len=12)
    beam_ids, beam_confs, _ = model.decode_beam(img[0:1], beam_width=4, max_len=12)
    print(
        f"Math2DTransformer device={device} | params={model.count_parameters():,} | "
        f"logits={tuple(out.shape)} | greedy_lens={[len(g) for g in greedy]} | beam_len={len(beam_ids)}"
    )
