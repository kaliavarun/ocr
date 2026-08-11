"""
LLM backend that calls any OpenAI-compatible chat completions API.

Designed to work with local OpenAI-compatible servers such as:
- llama.cpp / llama-server
- LM Studio
- Ollama
- vLLM

It can also be configured for the OpenAI API.

For local servers, no real API key is required. The OpenAI Python
SDK requires a non-empty value, so a local placeholder is supplied.
"""

from __future__ import annotations

import base64
import io
import logging
from dataclasses import dataclass

from PIL import Image as PILImage

from src.llm.prompts import build_text_prompt, build_vision_prompt

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

# llama.cpp's OpenAI-compatible API is normally exposed under /v1.
DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"

# llama.cpp does not require a real API key by default.
# The OpenAI SDK requires a non-empty value, so this is only a placeholder.
DEFAULT_API_KEY = "local"

# Change this to the model/alias exposed by your llama.cpp server.
#
# You can check it with:
#   curl http://127.0.0.1:8081/v1/models
#
DEFAULT_MODEL = "local-model"

_MAX_IMAGE_DIM = 1024
_MAX_OUTPUT_TOKENS = 16000


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class APIConfig:
    """Connection details for an OpenAI-compatible endpoint."""

    api_key: str = DEFAULT_API_KEY
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL

    def is_configured(self) -> bool:
        """Return True when the endpoint and model are configured."""
        return bool(self.base_url and self.model)


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------

class OpenAICompatBackend:
    """Client for an OpenAI-compatible chat completions endpoint."""

    def __init__(self, config: APIConfig | None = None) -> None:
        self._client = None
        self._config = config or APIConfig()

    def configure(self, config: APIConfig) -> None:
        """Update connection settings and reset the cached client."""
        self._config = config
        self._client = None

    @property
    def config(self) -> APIConfig:
        """Return the current API configuration."""
        return self._config

    # -----------------------------------------------------------------------
    # Client
    # -----------------------------------------------------------------------

    def _get_client(self):
        """
        Create and cache the OpenAI-compatible client.

        IMPORTANT:
        Always pass base_url.

        The previous implementation skipped base_url when it matched
        DEFAULT_BASE_URL. That caused the OpenAI SDK to connect to the real
        OpenAI API instead of the local llama.cpp server.
        """
        from openai import OpenAI

        if self._client is None:
            api_key = self._config.api_key.strip()

            # The OpenAI Python SDK requires a non-empty API key even for
            # local OpenAI-compatible servers that don't authenticate.
            if not api_key:
                api_key = DEFAULT_API_KEY

            base_url = self._config.base_url.strip().rstrip("/")

            if not base_url:
                raise RuntimeError(
                    "AI API base URL is empty. "
                    "Configure the llama.cpp/OpenAI-compatible server URL."
                )

            log.info("Initializing OpenAI-compatible client")
            log.info("Base URL: %s", base_url)
            log.info("Model: %s", self._config.model)

            self._client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                timeout=120.0,
            )

        return self._client

    # -----------------------------------------------------------------------
    # Processing
    # -----------------------------------------------------------------------

    def process_text(self, ocr_text: str, instruction: str) -> str:
        """Send OCR text and instruction to the API."""
        self._require_config()

        messages = build_text_prompt(
            ocr_text,
            instruction,
        )

        log.info(
            "Calling %s at %s (text-only)",
            self._config.model,
            self._config.base_url,
        )

        return self._chat(messages)

    def process_with_image(
        self,
        image: PILImage.Image,
        ocr_text: str,
        instruction: str,
    ) -> str:
        """Send OCR text and a resized image to the API."""

        self._require_config()

        image = _prepare_image(image)
        data_url = _to_data_url(image)

        messages = build_vision_prompt(
            ocr_text,
            instruction,
            data_url,
        )

        log.info(
            "Calling %s at %s (vision+text)",
            self._config.model,
            self._config.base_url,
        )

        return self._chat(messages)

    # -----------------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------------

    def _require_config(self) -> None:
        """Validate configuration before making an API request."""

        if not self._config.is_configured():
            raise RuntimeError(
                "AI API is not configured. Set the base URL and model "
                "name in Settings before using AI processing."
            )

    def _chat(self, messages: list[dict]) -> str:
        """Send a chat completion request."""

        try:
            client = self._get_client()

            response = client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                max_tokens=_MAX_OUTPUT_TOKENS,
                temperature=0.2,
            )

        except Exception as exc:
            log.error(
                "AI API request failed: %s",
                exc,
                exc_info=True,
            )

            raise RuntimeError(
                f"AI API request failed: {exc}"
            ) from exc

        if not response.choices:
            raise RuntimeError(
                "AI API returned no choices."
            )

        message = response.choices[0].message
        content = message.content

        if content is None:
            raise RuntimeError(
                "AI API returned an empty response."
            )

        return content.strip()


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _prepare_image(
    image: PILImage.Image,
    max_dim: int = _MAX_IMAGE_DIM,
) -> PILImage.Image:
    """
    Downscale images larger than max_dim for API transmission.

    The original image is returned unchanged when it already fits within
    the configured dimensions.
    """

    width, height = image.size

    if width <= max_dim and height <= max_dim:
        return image

    scale = min(
        max_dim / width,
        max_dim / height,
    )

    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    return image.resize(
        (new_width, new_height),
        PILImage.Resampling.LANCZOS,
    )


def _to_data_url(image: PILImage.Image) -> str:
    """Encode a PIL image as a base64 PNG data URL."""

    buffer = io.BytesIO()

    # PNG works well for OCR/vision because it preserves text edges.
    image.save(
        buffer,
        format="PNG",
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/png;base64,{encoded}"
