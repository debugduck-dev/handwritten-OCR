"""Read a photo of a whole page of handwritten working with Qwen3.5-4B, on this computer's own GPU.

Optional: needs ``pip install -e ".[page]"``, an NVIDIA GPU with about 8 GB, and one download (~9 GB):

    python -m pipeline.page_reader --download

Photos are never uploaded or saved. Once the model is downloaded, reading a page works offline.
"""

from __future__ import annotations

import importlib.util
import io
import os
import sys
import threading
import time

import torch
from PIL import Image, ImageOps

from pipeline.page_lines import parse_page

MODEL_ID = "Qwen/Qwen3.5-4B"  # Apache-2.0
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # the version that was tested
MODEL_FILES = ["*.json", "*.safetensors", "*.jinja", "*.txt"]
MAX_SIDE = 1600  # px
MAX_NEW_TOKENS = 1500
# On 13 test pages this marked 57 of 158 lines and caught 33 of the 53 wrong ones. It does not catch
# mistakes the model silently corrects: it is confident about those.
UNSURE_BELOW = 0.7
PROMPT = (
    "Transcribe the handwritten maths on this page as LaTeX, exactly as written, one output line per "
    "handwritten line. Do not correct, simplify or solve it. The working may contain mistakes or be unfinished: "
    "copy wrong steps as they are, and leave out anything that is not on the paper, such as a missing bracket or a "
    "missing limit. Output only the LaTeX lines."
)


class PageReaderUnavailable(RuntimeError):
    """The page reader cannot run here; the message says what to do."""


def _open_photo(image_bytes: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(image_bytes)) as im:
            photo = ImageOps.exif_transpose(im).convert("RGB")  # phones store the rotation separately
    except Exception as exc:  # noqa: BLE001 - Pillow raises many types on damaged files
        raise ValueError("Could not read this image.") from exc
    photo.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return photo


class PageReader:
    """Loads the model on first use and reads one page at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._processor = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def problem(self) -> str | None:
        """Why the reader cannot run here, or None if it can."""
        if self.loaded:
            return None
        if any(importlib.util.find_spec(p) is None for p in ("transformers", "accelerate", "bitsandbytes")):
            return 'The page reader is not installed. Run: uv pip install -e ".[page]"'
        if not torch.cuda.is_available():
            return "The page reader needs an NVIDIA GPU."
        from huggingface_hub import snapshot_download

        try:
            snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=MODEL_FILES, local_files_only=True)
        except Exception:  # noqa: BLE001 - not downloaded, or only partly
            return "The page reading model is not downloaded. Run: python -m pipeline.page_reader --download"
        return None

    def _load(self) -> None:
        if problem := self.problem():
            raise PageReaderUnavailable(problem)
        os.environ.setdefault("USE_HUB_KERNELS", "NO")  # else transformers fetches extra code from the internet
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        processor = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
        # 4-bit weights fit in 8 GB; the image part keeps full precision.
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["visual", "lm_head"],
        )
        model = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
            quantization_config=quantization,
        )
        self._processor, self._model = processor, model.eval()

    def _generate(self, photo: Image.Image) -> tuple[str, list[tuple[int, int, float]], bool]:
        """Return the raw answer, (start, end, probability) per token, and whether it hit the length limit."""
        content = [{"type": "image", "image": photo}, {"type": "text", "text": PROMPT}]
        inputs = self._processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        ).to(self._model.device)
        inputs.pop("token_type_ids", None)

        top_probs: list[torch.Tensor] = []

        def record(_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
            top_probs.append(scores[0].float().softmax(-1).max())  # greedy decoding picks exactly this token
            return scores

        with torch.inference_mode():
            output = self._model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, logits_processor=[record]
            )
        ids = output[0][inputs["input_ids"].shape[1] :].tolist()
        probs = torch.stack(top_probs).tolist()
        tokenizer = self._processor.tokenizer
        # A character can span several tokens, so measure the text decoded so far rather than each token.
        ends = [len(tokenizer.decode(ids[: k + 1], skip_special_tokens=True)) for k in range(len(ids))]
        spans = [(a, b, p) for a, b, p in zip([0, *ends], ends, probs)]
        return tokenizer.decode(ids, skip_special_tokens=True), spans, len(ids) >= MAX_NEW_TOKENS

    def read(self, image_bytes: bytes) -> dict:
        photo = _open_photo(image_bytes)
        with self._lock:
            try:
                if not self.loaded:
                    self._load()
                started = time.perf_counter()
                text, spans, cut_off = self._generate(photo)
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                raise PageReaderUnavailable(
                    "Not enough GPU memory. Close other programs that use the GPU and try again."
                ) from exc
            seconds = time.perf_counter() - started
        lines = [
            {
                "latex": line.latex,
                "kind": line.kind,
                "label": line.label,
                "confidence": None if line.confidence is None else round(line.confidence, 3),
                "unsure": line.confidence is not None and line.confidence < UNSURE_BELOW,
            }
            for line in parse_page(text, spans)
        ]
        return {"lines": lines, "cut_off": cut_off, "seconds": round(seconds, 1), "model": MODEL_ID, "raw": text}


if __name__ == "__main__":
    if sys.argv[1:] != ["--download"]:
        sys.exit("Usage: python -m pipeline.page_reader --download")
    from huggingface_hub import snapshot_download

    print(f"Downloading {MODEL_ID} (about 9 GB)...")
    print("Saved to", snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=MODEL_FILES))
