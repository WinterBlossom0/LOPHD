"""No real CUDA calls or checkpoints are required."""

from unittest.mock import Mock

import pytest
import torch

from lophd import runtime


def test_wsl_rejected_before_cuda(monkeypatch):
    monkeypatch.setattr(runtime.platform, "release", lambda: "6.18-microsoft-standard-WSL2")
    monkeypatch.setenv("LIGHTNING_JOB_ID", "fake-job")
    monkeypatch.setattr(runtime.Path, "is_dir", lambda self: True)
    mem = Mock()
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem)
    with pytest.raises(SystemExit, match="Local training"):
        runtime.configure_gpu()
    mem.assert_not_called()


def test_unknown_worker_rejected(monkeypatch):
    monkeypatch.delenv("LIGHTNING_JOB_ID", raising=False)
    with pytest.raises(SystemExit, match="Local training"):
        runtime.require_worker()


def test_remote_budget(monkeypatch):
    monkeypatch.setattr(runtime, "require_worker", lambda: None)
    setter = Mock()
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", setter)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (95 * 10**9, 96 * 10**9))
    runtime.configure_gpu()
    setter.assert_called_once_with(11 / 96, device=0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (8 * 10**9, 16 * 10**9))
    with pytest.raises(SystemExit, match="Insufficient"):
        runtime.configure_gpu()
