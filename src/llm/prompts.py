"""
Prompt construction for LLM-based document processing.

Separates system instructions, OCR content, and user instructions
into distinct roles to avoid confusion and reduce hallucination.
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


def build_text_prompt(ocr_text: str, instruction: str) -> list[dict[str, str]]:
    """Build a message list for text-only LLM processing.

    Returns a list of role/content dicts compatible with the
    Transformers chat template format.
    """
    instruction = instruction.strip()
    if not instruction:
        instruction = "Clean up any obvious OCR errors and return the text."

    user_content = (
        f"## OCR Text\n\n{ocr_text}\n\n"
        f"## Instruction\n\n{instruction}"
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_vision_prompt(ocr_text: str, instruction: str) -> list[dict]:
    """Build a message list for vision + text LLM processing.

    The image must be inserted into the first user message by the
    backend (since image representation varies by framework).
    This function returns the text portions; the backend is responsible
    for inserting the image in the appropriate format.
    """
    instruction = instruction.strip()
    if not instruction:
        instruction = "Clean up any obvious OCR errors and return the text."

    user_text = (
        f"## OCR Text\n\n{ocr_text}\n\n"
        f"## Instruction\n\n{instruction}"
    )

    return [
        {"role": "system", "content": VISION_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]
