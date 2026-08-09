"""
LLM backend supporting Hugging Face Transformers and llama.cpp GGUF models.

Supports text-only and vision+text processing modes.
Default model: Manojb/Qwen3.5-4B-UD-Q4_K_XL.gguf (Apache 2.0, ~2.9GB RAM)
"""

from __future__ import annotations

import gc
import logging
from pathlib import Path
from typing import Any

from PIL import Image as PILImage

from src.llm.base import LLMBackend, ModelInfo
from src.llm.prompts import (
    build_text_prompt,
    build_vision_prompt,
)

log = logging.getLogger(__name__)

# ── Available models ─────────────────────────────────────────────

_MODELS: list[ModelInfo] = [
    ModelInfo(
        model_id="Manojb/Qwen3.5-4B-UD-Q4_K_XL.gguf",
        display_name="Qwen 3.5 4B GGUF (recommended)",
        size_gb=2.9,
        supports_vision=False,
        description="Fast, lightweight 4B GGUF model optimized for CPU execution. "
                    "Low memory footprint (~2.9 GB RAM).",
    ),
    ModelInfo(
        model_id="google/gemma-4-E4B-it",
        display_name="Gemma 4 E4B (Vision / Multimodal)",
        size_gb=15.0,
        supports_vision=True,
        description="Multimodal vision-language model. Supports image and text input.",
    ),
]


class TransformersBackend(LLMBackend):
    """LLM backend using llama.cpp for GGUF models or HF Transformers."""

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._model_id: str | None = None
        self._is_gguf: bool = False

    # ── LLMBackend interface ─────────────────────────────────────

    def load_model(self, model_id: str) -> None:
        if self._engine is not None and self._model_id == model_id:
            log.debug("Model '%s' already loaded", model_id)
            return

        self.unload()

        from src.models.downloader import ModelDownloader

        local_path = ModelDownloader.get_local_path(model_id)
        target = str(local_path) if local_path else model_id

        log.info("Loading model '%s' (target=%s)", model_id, target)

        # 1. Check if model is a GGUF model file or directory with GGUF
        gguf_file = self._find_gguf_file(target)

        if gguf_file:
            self._load_gguf(model_id, gguf_file)
        else:
            self._load_transformers(model_id, target)

    def _find_gguf_file(self, target: str) -> Path | None:
        p = Path(target)
        if p.is_file() and p.name.endswith(".gguf"):
            return p
        if p.is_dir():
            ggufs = list(p.glob("*.gguf"))
            if ggufs:
                return ggufs[0]
        return None

    def _load_gguf(self, model_id: str, gguf_path: Path) -> None:
        try:
            from llama_cpp import Llama
        except ImportError:
            raise RuntimeError(
                "llama-cpp-python is not installed. "
                "Install with: pip install llama-cpp-python"
            )

        log.info("Loading GGUF model from %s", gguf_path)
        try:
            self._engine = Llama(
                model_path=str(gguf_path),
                n_ctx=4096,
                n_threads=4,
                verbose=False,
            )
            self._model_id = model_id
            self._is_gguf = True
            log.info("GGUF model '%s' loaded successfully", model_id)
        except Exception as exc:
            self._engine = None
            self._model_id = None
            raise RuntimeError(f"Failed to load GGUF model '{model_id}': {exc}") from exc

    def _load_transformers(self, model_id: str, target: str) -> None:
        _check_dependencies()
        import torch
        from transformers import pipeline

        dtype = torch.bfloat16

        try:
            self._engine = pipeline(
                task="image-text-to-text",
                model=target,
                device="cpu",
                dtype=dtype,
            )
            self._model_id = model_id
            self._is_gguf = False
            log.info("Transformers model '%s' loaded successfully", model_id)
        except Exception as exc:
            self._engine = None
            self._model_id = None
            err_msg = str(exc)
            if "model.safetensors" in err_msg or "pytorch_model.bin" in err_msg:
                raise RuntimeError(
                    f"Model weights for '{model_id}' are missing in local directory ({target}).\n\n"
                    "Please download model weights into the model folder or use Tools → Model Manager."
                ) from exc
            raise RuntimeError(f"Failed to load model '{model_id}': {exc}") from exc

    def process_text(self, ocr_text: str, instruction: str) -> str:
        if self._engine is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        messages = build_text_prompt(ocr_text, instruction)
        log.info("Processing text with LLM (%s)", "GGUF" if self._is_gguf else "Transformers")

        try:
            if self._is_gguf:
                res = self._engine.create_chat_completion(
                    messages=messages,
                    max_tokens=2048,
                    temperature=0.2,
                )
                return res["choices"][0]["message"]["content"].strip()
            else:
                result = self._engine(
                    text=_format_chat(messages),
                    max_new_tokens=4096,
                )
                return _extract_response(result)
        except Exception as exc:
            raise RuntimeError(f"LLM inference failed: {exc}") from exc

    def process_with_image(
        self,
        image: PILImage.Image,
        ocr_text: str,
        instruction: str,
    ) -> str:
        if self._engine is None:
            raise RuntimeError("No model loaded. Call load_model() first.")

        if self._is_gguf:
            # GGUF text model fallback to text prompt if non-vision
            log.info("GGUF model processing in text-only mode")
            return self.process_text(ocr_text, instruction)

        image = _prepare_image(image)
        messages = build_vision_prompt(ocr_text, instruction)
        log.info("Processing with Vision LLM")

        try:
            prompt_text = _format_chat(messages)
            result = self._engine(
                text=prompt_text,
                images=[image],
                max_new_tokens=4096,
            )
            return _extract_response(result)
        except Exception as exc:
            raise RuntimeError(f"LLM vision inference failed: {exc}") from exc

    def is_loaded(self) -> bool:
        return self._engine is not None

    def unload(self) -> None:
        if self._engine is not None:
            log.info("Unloading model '%s'", self._model_id)
            del self._engine
            self._engine = None
            self._model_id = None
            self._is_gguf = False
            gc.collect()

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def available_models(self) -> list[ModelInfo]:
        return list(_MODELS)

    def current_model_id(self) -> str | None:
        return self._model_id


# ── Helpers ──────────────────────────────────────────────────────

def _check_dependencies() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        raise RuntimeError("PyTorch is not installed.")
    try:
        import transformers  # noqa: F401
    except ImportError:
        raise RuntimeError("Transformers is not installed.")


def _format_chat(messages: list[dict]) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            parts.append(f"<start_of_turn>system\n{content}<end_of_turn>")
        elif role == "user":
            parts.append(f"<start_of_turn>user\n{content}<end_of_turn>")
        elif role == "assistant":
            parts.append(f"<start_of_turn>model\n{content}<end_of_turn>")
    parts.append("<start_of_turn>model\n")
    return "\n".join(parts)


def _extract_response(result: Any) -> str:
    if isinstance(result, list) and result:
        item = result[0]
        if isinstance(item, dict):
            return item.get("generated_text", str(item))
        return str(item)
    if isinstance(result, dict):
        return result.get("generated_text", str(result))
    return str(result)


def _prepare_image(image: PILImage.Image, max_dim: int = 1024) -> PILImage.Image:
    w, h = image.size
    if w <= max_dim and h <= max_dim:
        return image
    scale = min(max_dim / w, max_dim / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return image.resize((new_w, new_h), PILImage.Resampling.LANCZOS)


def is_transformers_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False
