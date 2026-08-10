# Model Directory

OCR models are **bundled with the repository** so that a fresh clone works
without any model downloads.

## Storage

**OCR models (PP-OCR)** are committed under `models/paddleocr/official_models/`
in the Git repository. The PaddleOCR / PaddleX library is configured (via the
`PADDLE_PDX_CACHE_HOME` environment variable, set in `src/utils/paths.py`) to
read from this directory exclusively. Models are never stored in the user's
home directory (`~/.paddlex`).

### Bundled models

| Model | Purpose |
|---|---|
| `PP-OCRv4_mobile_det` | Text detection (English) |
| `en_PP-OCRv4_mobile_rec` | Text recognition (English) |
| `PP-LCNet_x1_0_doc_ori` | Document image orientation classification |
| `PP-LCNet_x1_0_textline_ori` | Text-line orientation classification |
| `UVDoc` | Text image unwarping (document distortion correction) |
| `PP-OCRv5_server_det` / `PP-OCRv5_server_rec` | Multilingual detection & recognition (PP-OCRv5) |
| `PP-OCRv6_medium_det` | PP-OCRv6 detection model (reserved) |

## AI Layer

The optional AI layer does **not** use local models. It calls an
OpenAI-compatible chat completions endpoint that the user configures
in **Settings → AI API** (base URL, API key, model name).
