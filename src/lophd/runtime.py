"""GPU jobs are restricted to remote Lightning workers. Analysis stays CPU-only."""

import os
import platform
from pathlib import Path


def require_worker() -> None:
    kernel = platform.release().lower()
    if (
        platform.system() != "Linux"
        or "microsoft" in kernel
        or "wsl" in kernel
        or "WSL_DISTRO_NAME" in os.environ
        or "WSL_INTEROP" in os.environ
        or Path("/dev/dxg").exists()
        or not os.environ.get("LIGHTNING_JOB_ID")
        or not Path("/teamspace").is_dir()
    ):
        raise SystemExit("Local training is disabled. A remote Lightning job is required.")


def configure_gpu() -> None:
    require_worker()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.use_deterministic_algorithms(True)

    # Reserve 2 GB beyond the allocator for CUDA libraries and system overhead.
    free, total = torch.cuda.mem_get_info()
    budget = min(free, 12_000_000_000 - (total - free))
    if budget < 7_000_000_000:
        raise SystemExit("Insufficient free memory under the GPU budget.")
    torch.cuda.set_per_process_memory_fraction(budget / total, device=0)
