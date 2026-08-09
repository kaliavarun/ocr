# Third-Party Licenses

OCR Studio uses the following third-party libraries and models.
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

### PyTorch

- **Project**: [pytorch/pytorch](https://github.com/pytorch/pytorch)
- **License**: BSD-3-Clause License
- **Usage**: Optional. Deep learning framework for LLM inference.
- **Note**: Only required when using the optional AI processing features.

### Hugging Face Transformers

- **Project**: [huggingface/transformers](https://github.com/huggingface/transformers)
- **License**: Apache License 2.0
- **Usage**: Optional. Model loading and inference for local LLM processing.

### Pillow (PIL Fork)

- **Project**: [python-pillow/Pillow](https://github.com/python-pillow/Pillow)
- **License**: Historical Permission Notice and Disclaimer (HPND)
- **Usage**: Image loading, format conversion, and preprocessing.

### huggingface_hub

- **Project**: [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub)
- **License**: Apache License 2.0
- **Usage**: Optional. Model downloading from Hugging Face Hub.

---

## Models

### PaddleOCR PP-OCRv6 Models

- **Source**: Automatically downloaded by the PaddleOCR library from
  [PaddlePaddle model repositories](https://github.com/PaddlePaddle/PaddleOCR).
- **License**: Apache License 2.0
- **Note**: Models are downloaded on first use and cached locally. They are
  not redistributed with this application.

### Google Gemma 4 E4B / 12B

- **Source**: [Hugging Face Hub](https://huggingface.co/google/gemma-4-E4B-it)
- **License**: Apache License 2.0
- **Note**: Gemma 4 models are released under the Apache 2.0 license. Users
  must accept the model license terms on Hugging Face before downloading.
  Models are downloaded on first use and are not redistributed with this
  application. Earlier Gemma 3 models use a different, more restrictive
  Google Terms of Use license — refer to the specific model card if using
  Gemma 3 variants.

---

## Summary Table

| Component | License | Required |
|---|---|---|
| OCR Studio (this app) | MIT | — |
| PaddleOCR | Apache 2.0 | Yes |
| PaddlePaddle | Apache 2.0 | Yes |
| PyQt6 | GPLv3 / Commercial | Yes |
| Pillow | HPND | Yes |
| PyTorch | BSD-3-Clause | Optional (AI) |
| Transformers | Apache 2.0 | Optional (AI) |
| huggingface_hub | Apache 2.0 | Optional (AI) |
| PP-OCRv6 models | Apache 2.0 | Yes (downloaded) |
| Gemma 4 models | Apache 2.0 | Optional (downloaded) |
