# OCR Studio

A cross-platform, local-first, privacy-focused desktop OCR and document-processing application built with **Python 3.12** and **PyQt6**.

OCR runs **100% locally** with **PaddleOCR (PP-OCRv6)** — fast, offline text recognition across 50+ languages (English, French, Dutch, and more) — on standard CPU hardware. An optional AI layer can send the OCR result to any **OpenAI-compatible API** you configure (OpenAI, LM Studio, Ollama, vLLM, ...) for restructuring, formatting, extraction, or translation.

---

## Features

- 🔒 **Local OCR, Private by Default**: Document images are processed locally by PaddleOCR. Nothing is uploaded during OCR — no telemetry, no analytics.
- 💻 **CPU-Only Baseline**: Runs reliably on standard CPU hardware across macOS, Windows, and Linux without GPU/CUDA dependencies.
- 🌍 **Multilingual OCR**: Native support for **English**, **French**, **Dutch**, Simplified/Traditional Chinese, Japanese, and 46+ other Latin-script languages via PP-OCRv6's unified model.
- 🖼️ **Flexible Image Input**:
  - Drag & drop image files directly into the application window
  - Paste image directly from system clipboard (`Ctrl+V` / `Cmd+V`)
  - Open image files via file chooser dialog (`Ctrl+O` / `Cmd+O`)
  - Supports PNG, JPEG, WEBP, TIFF, BMP, and GIF (first frame)
- 🔍 **Interactive Image Viewer**: Zoom in/out, fit-to-window, 100% view, mouse-wheel zoom, and click-and-drag panning built on `QGraphicsView`.
- ✏️ **Editable OCR Output**: Extracted text appears in an editor. Copy to clipboard or export directly as TXT, Markdown (`.md`), or JSON (`.json`).
- 🤖 **Optional AI Layer (OpenAI-compatible API)**: Send the OCR result (and optionally the image) to any configured OpenAI-compatible endpoint with custom instructions.
- 💬 **Custom AI Instructions**: "Format as clean Markdown", "Extract invoice details as JSON", "Translate to English", "Correct obvious OCR errors" and more.
- ⚙️ **API Configuration in Settings**: Base URL, API key, and model name are configured in the Settings dialog and persisted locally.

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
    ┌─────────────────────┐         ┌─────────────────────────┐
    │  PaddleOCRBackend   │         │  OpenAICompatBackend    │
    │    (PP-OCRv6 CPU)   │         │ (any OpenAI-compatible  │
    └──────────┬──────────┘         │        API endpoint)    │
               │                     └────────────┬────────────┘
               ▼                                  ▼
        Structured OCR                   Formatted / Structured
         Result & BBoxes                    Output (via API)
```

The AI call only ever runs **after** local OCR has produced text — OCR output
is the input to the AI request.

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
5. **(Optional) Process with AI**:
   - Open **Settings** and configure the **AI API** section (base URL, API key, model name) for your OpenAI-compatible endpoint.
   - Type a custom prompt in the **AI Instructions** box (e.g. *"Convert this invoice into a structured JSON object"*).
   - Click **Process with AI**. The OCR result is sent to the configured endpoint and the response replaces the editor content.

---

## Models & Data

- **OCR Models**: PaddleOCR automatically downloads the unified PP-OCRv6 weights on first use and caches them locally in `~/.paddleocr/` (or OS equivalent).
- **App Data**: Logs are stored in the platform-appropriate application data directory:
  - **macOS**: `~/Library/Application Support/OCR Studio/`
  - **Linux**: `~/.local/share/ocr-studio/` (XDG_DATA_HOME)
  - **Windows**: `%APPDATA%\OCR Studio\`
- **AI Configuration**: Stored via Qt `QSettings` (API key is never logged).

### Offline Operation

- Plain OCR operation is **100% offline** — no network calls are ever made during OCR.
- The only network activity in the application is (a) PaddleOCR's automatic model download on first use and (b) the AI request you explicitly trigger via **Process with AI**.

### Privacy Notes

- Images are never uploaded except when you explicitly enable "Include image (Vision mode)" and press **Process with AI** — the image is then sent to your configured endpoint.
- No telemetry, no analytics, no usage reporting.

---

## Hardware Acceleration

- **CPU**: The default and fully supported path on all platforms.
- The AI layer runs on whichever server you point the OpenAI-compatible endpoint at — hardware acceleration there is handled by that server, not by this application.

---

## Troubleshooting

- **OCR models fail to download on first run**: Ensure an internet connection for the initial PaddleOCR model download; afterwards OCR works offline.
- **"AI API is not configured"**: Open **Settings → AI API** and set your base URL, API key (if required), and model name.
- **AI request errors**: The full error is shown in a dialog and logged to the app log file. Verify your endpoint URL, key, and that the model name matches what your server exposes. Local endpoints such as LM Studio, Ollama, or vLLM usually accept an **empty API key** — the app sends a placeholder key that the server ignores.

---

## License

- **OCR Studio Code**: [MIT License](./LICENSE)
- **PaddleOCR & PaddlePaddle**: Apache 2.0
- **PyQt6**: GPLv3 / Commercial
- **OpenAI Python SDK**: Apache 2.0

See [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md) for full licensing details.