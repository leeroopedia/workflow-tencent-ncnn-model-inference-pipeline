"""Tests for model loader path validation."""

import pytest

from src.net.model_loader import ModelLoader


class TestModelLoader:
    def test_missing_param_file_raises(self):
        loader = ModelLoader("/nonexistent/model.param", "/nonexistent/model.bin")
        with pytest.raises(FileNotFoundError, match="Param file not found"):
            loader.validate_paths()

    def test_missing_bin_file_raises(self, tmp_path):
        param = tmp_path / "model.param"
        param.write_text("dummy")
        loader = ModelLoader(str(param), "/nonexistent/model.bin")
        with pytest.raises(FileNotFoundError, match="Bin file not found"):
            loader.validate_paths()

    def test_valid_paths_pass(self, tmp_path):
        param = tmp_path / "model.param"
        param.write_text("dummy")
        binf = tmp_path / "model.bin"
        binf.write_bytes(b"\x00")
        loader = ModelLoader(str(param), str(binf))
        loader.validate_paths()  # Should not raise
