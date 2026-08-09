# Third-Party Licenses

OCR Studio uses the following third-party libraries and services.
Each has its own license terms, documented below.

---

## Application Code

**OCR Studio** is licensed under the **MIT License**.
See [LICENSE](./LICENSE) for the full text.

---

## Libraries

### PaddleOCR

- **Project**: [PaddlePaddle/PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- **License**: Apache License 2.0
- **Usage**: Primary OCR engine for text detection and recognition.

### PaddlePaddle

- **Project**: [PaddlePaddle/Paddle](https://github.com/PaddlePaddle/Paddle)
- **License**: Apache License 2.0
- **Usage**: Deep learning framework underlying PaddleOCR.

### PyQt6

- **Project**: [Riverbank Computing](https://www.riverbankcomputing.com/software/pyqt/)
- **License**: GNU General Public License v3 (GPLv3) or Riverbank Commercial License
- **Usage**: GUI framework.
- **Note**: PyQt6 is available under GPLv3 for open-source projects. Commercial
  use requires a commercial license from Riverbank Computing. The GPLv3 license
  applies to OCR Studio's use of PyQt6 when distributed as open-source software.
  If you intend to distribute OCR Studio under a non-GPL-compatible license,
  you must obtain a commercial PyQt6 license.

### Pillow (PIL Fork)

- **Project**: [python-pillow/Pillow](https://github.com/python-pillow/Pillow)
- **License**: Historical Permission Notice and Disclaimer (HPND)
- **Usage**: Image loading, format conversion, and preprocessing.

### OpenAI Python SDK

- **Project**: [openai/openai-python](https://github.com/openai/openai-python)
- **License**: Apache License 2.0
- **Usage**: Optional. Client library for the AI processing layer, which talks
  to an OpenAI-compatible chat completions API (any endpoint you configure).

---

## Models

### PaddleOCR PP-OCRv6 Models

- **Source**: Automatically downloaded by the PaddleOCR library from
  [PaddlePaddle model repositories](https://github.com/PaddlePaddle/PaddleOCR).
- **License**: Apache License 2.0
- **Note**: Models are downloaded on first use and cached locally. They are
  not redistributed with this application.

---

## Services

### OpenAI-Compatible AI API (optional)

- **Usage**: The optional AI processing layer sends OCR text (and optionally a
  downscaled copy of the image) to an OpenAI-compatible chat completions
  endpoint of the user's choosing — OpenAI, LM Studio, Ollama, vLLM, or any
  other compatible server.
- **Note**: This exits local-first operation and is enabled only when the user
  explicitly configures an endpoint in Settings and clicks **Process with AI**.
  The license terms of the provider and model served by that endpoint apply to
  any use of it. No AI call is ever made during plain OCR operation.

---

## Summary Table

| Component | License | Required |
|---|---|---|
| OCR Studio (this app) | MIT | — |
| PaddleOCR | Apache 2.0 | Yes |
| PaddlePaddle | Apache 2.0 | Yes |
| PyQt6 | GPLv3 / Commercial | Yes |
| Pillow | HPND | Yes |
| OpenAI Python SDK | Apache 2.0 | Optional (AI) |
| PP-OCRv6 models | Apache 2.0 | Yes (downloaded) |