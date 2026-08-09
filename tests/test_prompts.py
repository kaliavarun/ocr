"""Unit tests for prompt construction and system instruction formatting."""

from src.llm.prompts import (
    SYSTEM_PROMPT,
    VISION_SYSTEM_PROMPT,
    build_text_prompt,
    build_vision_prompt,
)


def test_build_text_prompt_basic():
    ocr_text = "Invoice #12345\nTotal: $100.00"
    instruction = "Format as JSON"

    messages = build_text_prompt(ocr_text, instruction)
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["role"] == "user"
    assert "Invoice #12345" in messages[1]["content"]
    assert "Format as JSON" in messages[1]["content"]


def test_build_text_prompt_empty_instruction():
    ocr_text = "Sample text"
    messages = build_text_prompt(ocr_text, "   ")
    assert "Clean up any obvious OCR errors" in messages[1]["content"]


def test_build_vision_prompt():
    ocr_text = "Receipt items..."
    instruction = "Extract itemized list"

    messages = build_vision_prompt(ocr_text, instruction)
    assert len(messages) == 2
    assert messages[0]["content"] == VISION_SYSTEM_PROMPT
    assert "Receipt items..." in messages[1]["content"]
