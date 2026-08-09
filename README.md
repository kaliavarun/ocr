# OCR Studio

A cross-platform, local-first, privacy-focused desktop OCR and document-processing application built with **Python 3.12** and **PyQt6**.

Designed strictly for **CPU-only operation** across all operating systems (macOS, Windows, and Linux). Powered by **PaddleOCR (PP-OCRv6)** for fast, offline text recognition across 50+ languages, with an optional local AI layer using **Google Gemma 4** for text restructuring, formatting, extraction, and translation.

---

## Features

- 🔒 **100% Local & Offline**: Your images and documents never leave your computer. No cloud APIs, no telemetry, no analytics.
- 💻 **Strictly CPU-Only Baseline**: Designed to run reliably on standard CPU hardware without GPU or CUDA dependencies across all operating systems.
- 🌍 **Multilingual OCR**: Native support for **English**, **French**, **Dutch**, Simplified/Traditional Chinese, Japanese, and 46+ other Latin-script languages out-of-the-box via PP-OCRv6's unified model.
- 🖼️ **Flexible Image Input**:
  - Drag & drop image files directly into the application window
  - Paste image directly from system clipboard (`Ctrl+V` / `Cmd+V`)
  - Open image files via file chooser dialog (`Ctrl+O` / `Cmd+O`)
  - Supports PNG, JPEG, WEBP, TIFF, BMP, and GIF (first frame)
- 🔍 **Interactive Image Viewer**: Zoom in/out, fit-to-window, 100% view, mouse-wheel zoom, and click-and-drag panning built on `QGraphicsView`.
- ✏️ **Editable OCR Output**: Extracted text appears in a rich text editor. Copy to clipboard or export directly as TXT, Markdown (`.md`), or JSON (`.json`).
- 🤖 **Optional Local AI Layer**: Process OCR results using local Vision-Language Models on CPU (default: **Gemma 4 E4B** via Hugging Face Transformers).
- 💬 **Custom AI Instructions**: Ask local AI to "Format as clean Markdown", "Extract invoice details as JSON", "Translate to English", or "Correct OCR typos".
- 📦 **Built-in Model Manager**: Automatically detects installed models and provides progress-enabled downloads for missing LLM weights.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────┐
│                         PyQt6 GUI                            │
│           (MainWindow / ImageViewer / OCRPanel)              │
└──────────────┬───────────────────────────────┬───────────────┘
               │                               │
       (Worker Threads)                (Worker Threads)
               ▼                               ▼
    ┌─────────────────────┐         ┌─────────────────────┐
    │  PaddleOCRBackend   │         │ TransformersBackend │
    │    (PP-OCRv6 CPU)   │         │ (Gemma 4 E4B CPU)   │
    └──────────┬──────────┘         └──────────┬──────────┘
               │                               │
               ▼                               ▼
        Structured OCR               Formatted / Structured
         Result & BBoxes                     Output
```

---

## Installation

### Prerequisites

- Python 3.11 or 3.12 (Python 3.12 recommended)
- `pip` package manager

### 1. macOS (Apple Silicon / Intel)

```bash
# Clone repository
git clone https://github.com/your-org/ocr-studio.git
cd ocr-studio

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install application dependencies (CPU)
pip install -r requirements.txt
```

### 2. Windows x86-64

```powershell
# Clone repository
git clone https://github.com/your-org/ocr-studio.git
cd ocr-studio

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install application dependencies (CPU)
pip install -r requirements.txt
```

### 3. Linux (Ubuntu / Debian / Mint)

```bash
# Install system Qt & GL dependencies (Ubuntu 24.04 noble / Mint zena)
sudo apt-get update
sudo apt-get install -y libxcb-cursor0 libxkbcommon-x11-0 libgl1

# Clone repository
git clone https://github.com/your-org/ocr-studio.git
cd ocr-studio

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install application dependencies (CPU)
pip install -r requirements.txt
```

---

## Quick Start

Run the application:

```bash
python app.py
```

### Usage Workflow

1. **Load Image**: Click **Upload Image**, press `Ctrl+V` to paste an image from clipboard, or drag-and-drop an image file onto the window.
2. **Select Language**: Choose your OCR language from the dropdown (e.g. English, French, Dutch).
3. **Run OCR**: Click **Run OCR**. Recognized text appears in the right pane along with confidence metrics.
4. **Edit / Export**: Edit the extracted text directly, then click **Copy**, **Save TXT**, **Save Markdown**, or **Save JSON**.
5. **(Optional) Process with Local AI**:
   - Type a custom prompt in the **AI Instructions** box (e.g. *"Convert this invoice into a structured JSON object"*).
   - Click **Process with AI**. The local LLM will reformat and refine the OCR output on CPU.

---

## Model Management & Offline Operation

- **OCR Models**: PaddleOCR automatically downloads the unified PP-OCRv6 weights on first use and caches them locally in `~/.paddleocr/`.
- **AI Models**: Optional Vision-Language Models (Gemma 4 E4B / 12B) can be downloaded via **Tools → Model Manager**.
- **Offline Operation**: Once models are downloaded, OCR Studio runs **100% offline** with zero internet connection required.

---

## Third-Party Licenses

- **OCR Studio Code**: [MIT License](./LICENSE)
- **PaddleOCR & PaddlePaddle**: Apache 2.0
- **Google Gemma 4**: Apache 2.0
- **PyQt6**: GPLv3 / Commercial
- **PyTorch & Transformers**: BSD-3-Clause / Apache 2.0

See [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md) for full licensing details.
