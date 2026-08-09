# Contributing to OCR Studio

Thank you for your interest in contributing to OCR Studio!

## Getting Started

1. Fork the repository.
2. Create a virtual environment:
   ```bash
   python3.12 -m venv venv
   source venv/bin/activate  # Linux/macOS
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the application:
   ```bash
   python app.py
   ```

## Development Guidelines

### Code Style

- Follow PEP 8 conventions.
- Use type hints where practical.
- Use `ruff` for linting: `ruff check src/ tests/ app.py`
- Keep imports organized: standard library, third-party, local.

### Architecture

- **GUI code** belongs in `src/gui/`. Do not import PaddleOCR or Transformers directly in GUI modules.
- **OCR logic** belongs in `src/ocr/`. Use the `OCRBackend` abstraction.
- **LLM logic** belongs in `src/llm/`. Use the `LLMBackend` abstraction.
- **Heavy computation** must run off the GUI thread using workers in `src/workers/`.

### Testing

- Run tests: `python -m pytest tests/ -v`
- Mock expensive ML inference in tests. Do not require model downloads for unit tests.
- Add tests for new functionality.

### Pull Requests

1. Create a feature branch from `main`.
2. Write clear commit messages.
3. Ensure all tests pass.
4. Ensure linting passes.
5. Update documentation if needed.
6. Submit a pull request with a clear description.

## Reporting Issues

- Use GitHub Issues.
- Include your OS, Python version, and relevant error logs.
- For OCR quality issues, include a sample image if possible (redact sensitive content).

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
