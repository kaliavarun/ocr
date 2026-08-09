"""Unit tests for platform-appropriate application paths."""


from src.utils.paths import AppPaths


def test_app_paths_resolution(tmp_path):
    # Override root for testing
    AppPaths.set_root(tmp_path)

    assert AppPaths.root() == tmp_path
    assert AppPaths.models_dir() == tmp_path / "models"
    assert AppPaths.paddleocr_models_dir() == tmp_path / "models" / "paddleocr"
    assert AppPaths.llm_models_dir() == tmp_path / "models" / "llm"
    assert AppPaths.logs_dir() == tmp_path / "logs"
    assert AppPaths.log_file() == tmp_path / "logs" / "app.log"

    # Reset root
    AppPaths._root = None
