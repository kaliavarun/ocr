# Model Directory Documentation

This directory contains metadata and local development models for OCR Studio.

## Storage Philosophy

1. **OCR Models (PP-OCRv6)**:
   - Auto-managed by the PaddleOCR library.
   - Downloaded on first run and cached in `~/.paddleocr/` (or OS equivalent).

2. **Local Vision-Language Models (Gemma 4)**:
   - Downloaded on-demand via the application's Model Manager.
   - Cached in the platform-specific user application data directory:
     - **macOS**: `~/Library/Application Support/OCR Studio/models/llm/`
     - **Linux**: `~/.local/share/ocr-studio/models/llm/`
     - **Windows**: `%APPDATA%\OCR Studio\models\llm\`

Large binary model files are excluded from Git via `.gitignore`.
