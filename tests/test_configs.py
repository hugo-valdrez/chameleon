"""Tests for unet/configs.py — DEVICE auto-detect + env-var override + PIN_MEMORY."""

from __future__ import annotations

import importlib
import sys

import pytest


@pytest.fixture
def reload_configs(monkeypatch):
    """Reload the configs module so DEVICE re-evaluates against the patched
    environment. Returns a function callable as reload_configs(device_env=...)."""
    def _reload(*, device_env: str | None = None,
                cuda_available: bool | None = None,
                mps_available: bool | None = None):
        if device_env is not None:
            monkeypatch.setenv("DEVICE", device_env)
        else:
            monkeypatch.delenv("DEVICE", raising=False)

        import torch
        if cuda_available is not None:
            monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
        if mps_available is not None:
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_available)

        # Drop cached configs so the module-level code re-runs with the patched env.
        sys.modules.pop("configs", None)
        return importlib.import_module("configs")
    return _reload


class TestDeviceOverride:
    def test_env_var_forces_cpu(self, reload_configs):
        cfg = reload_configs(device_env="cpu", cuda_available=True, mps_available=True)
        assert cfg.DEVICE == "cpu"

    def test_env_var_forces_cuda_even_if_unavailable(self, reload_configs):
        """The env var is an explicit user override; we honor it even if the
        backend would normally not be selected. PyTorch itself will complain
        downstream if the backend is truly missing."""
        cfg = reload_configs(device_env="cuda", cuda_available=False, mps_available=False)
        assert cfg.DEVICE == "cuda"

    def test_env_var_forces_mps(self, reload_configs):
        cfg = reload_configs(device_env="mps", cuda_available=False, mps_available=False)
        assert cfg.DEVICE == "mps"


class TestDeviceAutoDetect:
    def test_prefers_cuda_when_available(self, reload_configs):
        cfg = reload_configs(cuda_available=True, mps_available=True)
        assert cfg.DEVICE == "cuda"

    def test_falls_back_to_mps_when_no_cuda(self, reload_configs):
        cfg = reload_configs(cuda_available=False, mps_available=True)
        assert cfg.DEVICE == "mps"

    def test_falls_back_to_cpu_when_no_gpu(self, reload_configs):
        cfg = reload_configs(cuda_available=False, mps_available=False)
        assert cfg.DEVICE == "cpu"


class TestPinMemory:
    @pytest.mark.parametrize("device, expected_pin", [
        ("cuda", True),
        # MPS does not implement pinned memory — PyTorch emits a UserWarning
        # and ignores the flag. Keep it False to suppress the noise.
        ("mps", False),
        ("cpu", False),
    ])
    def test_pin_memory_follows_device(self, reload_configs, device, expected_pin):
        cfg = reload_configs(device_env=device, cuda_available=True, mps_available=True)
        assert cfg.PIN_MEMORY is expected_pin
