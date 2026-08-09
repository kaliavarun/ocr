"""Unit tests for model registry and manager lookups."""

from src.models.manager import ModelManager, ModelStatus
from src.models.registry import ModelRegistry


def test_model_registry_entries():
    all_models = ModelRegistry.all_models()
    assert len(all_models) >= 3

    ocr_models = ModelRegistry.ocr_models()
    assert len(ocr_models) >= 1
    assert ocr_models[0].category == "ocr"

    llm_models = ModelRegistry.llm_models()
    assert len(llm_models) >= 2
    assert llm_models[0].category == "llm"


def test_model_registry_get():
    qwen = ModelRegistry.get("Manojb/Qwen3.5-4B-UD-Q4_K_XL.gguf")
    assert qwen is not None
    assert "Qwen 3.5 4B" in qwen.display_name

    gemma = ModelRegistry.get("google/gemma-4-E4B-it")
    assert gemma is not None
    assert gemma.supports_vision is True

    non_existent = ModelRegistry.get("invalid/model")
    assert non_existent is None


def test_model_manager_initialization():
    manager = ModelManager()
    states = manager.all_model_states()
    assert len(states) >= 3

    # PaddleOCR model should always report installed
    ocr_state = manager.get_state("paddleocr-ppv6-unified")
    assert ocr_state is not None
    assert ocr_state.status == ModelStatus.INSTALLED
