"""
Prompt construction for LLM-based document processing.

Separates system instructions, OCR content, and user instructions
into distinct roles to avoid confusion and reduce hallucination.

Messages are built in the OpenAI Chat Completions format so they can
be sent to any OpenAI-compatible API endpoint.
"""

from __future__ import annotations

SYSTEM_PROMPT = """\
You are a precise document-processing assistant.

You will receive OCR-extracted text from a scanned document or image.
The OCR text may contain recognition errors (mis-read characters,
missing whitespace, broken words).

Rules:
- Faithfully process the OCR text according to the user's instruction.
- Do NOT invent or fabricate information that is not present in the source.
- If the user asks you to correct OCR errors, fix only obvious mistakes
  without changing the factual meaning.
- If the user asks for structured output (JSON, Markdown, CSV, etc.),
  return ONLY the requested format with no additional commentary.
- Preserve the original language of the document unless the user
  explicitly asks for translation.
"""

VISION_SYSTEM_PROMPT = """\
You are a precise document-processing assistant with vision capabilities.

You will receive:
1. The original document image.
2. OCR-extracted text from that image (which may contain recognition errors).

Use the image to resolve ambiguities in the OCR text, understand layout,
and improve accuracy.

Rules:
- Faithfully process the content according to the user's instruction.
- Do NOT invent or fabricate information not visible in the document.
- If the user asks you to correct OCR errors, use the image as ground
  truth but do not change the factual meaning.
- If the user asks for structured output (JSON, Markdown, CSV, etc.),
  return ONLY the requested format with no additional commentary.
- Preserve the original language of the document unless the user
  explicitly asks for translation.
"""

DEFAULT_INSTRUCTION = "Clean up any obvious OCR errors and return the text."


def _user_text(ocr_text: str, instruction: str) -> str:
    instruction = instruction.strip() or DEFAULT_INSTRUCTION
    return f"## OCR Text\n\n{ocr_text}\n\n## Instruction\n\n{instruction}"


def build_text_prompt(ocr_text: str, instruction: str) -> list[dict]:
    """Build Chat Completions messages for text-only processing."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_text(ocr_text, instruction)},
    ]


def build_vision_prompt(
    ocr_text: str,
    instruction: str,
    image_data_url: str,
) -> list[dict]:
    """Build Chat Completions messages for vision + text processing.

    The image is embedded in the first user message as a data URL
    (``data:image/...;base64,...``) which OpenAI-compatible endpoints
    accept via the ``image_url`` content part.
    """
    return [
        {"role": "system", "content": VISION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _user_text(ocr_text, instruction)},
                {
                    "type": "image_url",
                    "image_url": {"url": image_data_url},
                },
            ],
        },
    ]
