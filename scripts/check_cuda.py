"""Check whether the current Python/PyTorch installation can use CUDA."""

from __future__ import annotations

import sys

import torch


def main() -> int:
    """Print PyTorch/CUDA status and fail when CUDA is unavailable."""
    print(f"torch={torch.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("CUDA nao esta disponivel para o PyTorch deste Python.", file=sys.stderr)
        return 1
    print(f"device={torch.cuda.get_device_name(0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
