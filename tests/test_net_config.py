"""Tests for Net configuration."""

import pytest

from src.net.net_config import NetConfig


class TestNetConfig:
    def test_default_values(self):
        config = NetConfig()
        assert config.num_threads is None
        assert config.use_vulkan_compute is False
        assert config.lightmode is True
        assert config.use_fp16_storage is True
        assert config.use_packing_layout is True
        assert config.use_int8_inference is True

    def test_custom_values(self):
        config = NetConfig(
            num_threads=2,
            use_vulkan_compute=False,
            lightmode=False,
        )
        assert config.num_threads == 2
        assert config.lightmode is False
