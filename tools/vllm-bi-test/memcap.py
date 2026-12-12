"""pytest plugin: caps this process's CUDA memory, so the tests running beside
Confidential AI on the same GPU fail with an OOM of their own instead of
taking the headroom CAI's engines may need. Cap in GiB: QWEN4_TEST_GPU_GIB."""

import os

import torch


def pytest_configure(config):
    if not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory
    cap = float(os.environ.get("QWEN4_TEST_GPU_GIB", "3")) * (1 << 30)
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total), 0)
    print(f"memcap: this process may allocate at most {cap / (1 << 30):.1f} GiB of CUDA memory")
