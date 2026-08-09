"""
Model downloader and local path resolution.

Resolves local model paths (project `models/llm/` directory and user cache)
and handles optional background model downloads.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal

from src.utils.paths import AppPaths

log = logging.getLogger(__name__)

# Root models directory in project workspace
_PROJECT_LLM_DIR = Path(__file__).resolve().parents[2] / "models" / "llm"


def _is_valid_model_dir(dir_path: Path) -> bool:
    """Return True if dir_path contains model weight files (*.gguf, *.safetensors, *.bin, etc.)."""
    if not dir_path.exists() or not dir_path.is_dir():
        return False
    if any(dir_path.glob("*.gguf")):
        return True
    if not (dir_path / "config.json").exists():
        return False

    weight_indicators = [
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ]
    if any((dir_path / w).exists() for w in weight_indicators):
        return True

    return any(dir_path.glob("*.safetensors")) or any(dir_path.glob("*.bin"))


class ModelDownloader(QObject):
    """Manages local model resolution and Hugging Face downloads."""

    # Signals
    progress = pyqtSignal(str, int)   # (model_id, percent 0-100)
    finished = pyqtSignal(str)        # model_id
    error = pyqtSignal(str, str)      # (model_id, error_message)

    def download_llm(self, model_id: str) -> Path:
        """Download an LLM model to the local cache directory."""
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            msg = ("huggingface_hub is not installed. "
                   "Install with: pip install huggingface_hub")
            log.error(msg)
            self.error.emit(model_id, msg)
            raise RuntimeError(msg)

        cache_dir = AppPaths.llm_models_dir()
        log.info("Downloading model '%s' to %s", model_id, cache_dir)

        self.progress.emit(model_id, 0)

        try:
            local_path = snapshot_download(
                repo_id=model_id,
                cache_dir=str(cache_dir),
                resume_download=True,
            )
            self.progress.emit(model_id, 100)
            self.finished.emit(model_id)
            log.info("Model '%s' downloaded to: %s", model_id, local_path)
            return Path(local_path)

        except Exception as exc:
            msg = f"Failed to download '{model_id}': {exc}"
            log.error(msg)
            self.error.emit(model_id, msg)
            raise RuntimeError(msg) from exc

    @staticmethod
    def get_local_path(model_id: str) -> Path | None:
        """Return Path to local model directory if present and complete, else None."""
        short_name = model_id.split("/")[-1].replace(".gguf", "").lower()

        # Check candidate directory names in project repository models/llm/
        candidates = [
            _PROJECT_LLM_DIR / model_id.split("/")[-1],
            _PROJECT_LLM_DIR / short_name,
            _PROJECT_LLM_DIR / "qwen3.5-4b-ud-q4_k_xl",
            AppPaths.llm_models_dir() / model_id.split("/")[-1],
            AppPaths.llm_models_dir() / short_name,
        ]

        for path in candidates:
            if _is_valid_model_dir(path):
                return path

        # Check HuggingFace hub cache
        try:
            from huggingface_hub import try_to_load_from_cache
            # For GGUF repositories
            filename = model_id.split("/")[-1] if model_id.endswith(".gguf") else "config.json"
            result = try_to_load_from_cache(
                repo_id=model_id,
                filename=filename,
                cache_dir=str(AppPaths.llm_models_dir()),
            )
            if result and Path(result).exists():
                parent = Path(result).parent
                if _is_valid_model_dir(parent):
                    return parent
        except Exception as exc:
            log.debug("No HuggingFace cache entry for '%s': %s", model_id, exc)

        return None

    @classmethod
    def is_model_cached(cls, model_id: str) -> bool:
        """Check if a model exists locally with complete weight files."""
        return cls.get_local_path(model_id) is not None
