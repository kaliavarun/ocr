# Model Directory Documentation

This directory is reserved for local development models.

## Storage

**OCR models (PP-OCRv6)** are auto-managed by the PaddleOCR library:
downloaded on first use and cached in `~/.paddleocr/` (or OS equivalent).
They are not redistributed with the repository.

## AI Layer

The optional AI layer does **not** use local models. It calls an
OpenAI-compatible chat completions endpoint that the user configures
in **Settings → AI API** (base URL, API key, model name).

Large binary model files are excluded from Git via `.gitignore`.