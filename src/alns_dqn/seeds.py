"""Utility helpers for reproducible seeding and runtime tuning.

This module centralizes seed setup for NumPy/Torch plus CPU thread controls
used during ALNS/DQN experiments.
"""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch

from .config import SEED


def _resolve_threads(omp_num_threads: Optional[int]) -> Optional[int]:
    """Resolve desired thread count; non-positive values map to auto."""
    if omp_num_threads is None:
        return None
    if int(omp_num_threads) <= 0:
        cpu = os.cpu_count() or 2
        return max(1, cpu - 1)
    return max(1, int(omp_num_threads))


def set_global_determinism(
    seed: int = SEED,
    deterministic: bool = True,
    omp_num_threads: Optional[int] = 1,
    cudnn_benchmark: Optional[bool] = None,
) -> None:
    """Configure seeds plus deterministic/performance runtime flags.

    Args:
        seed: Seed value applied to Python, NumPy and Torch.
        deterministic: If True, enforce deterministic torch algorithms.
        omp_num_threads: CPU threads for OMP/MKL/Torch. ``None`` keeps current
            environment value; values <= 0 map to auto (cpu_count - 1).
        cudnn_benchmark: Optional cudnn benchmark override. ``None`` defaults to
            ``not deterministic``.
    """
    threads = _resolve_threads(omp_num_threads)

    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    else:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)

    if threads is not None:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)
        os.environ["NUMEXPR_NUM_THREADS"] = str(threads)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(bool(deterministic))

    if threads is not None:
        torch.set_num_threads(int(threads))

    try:
        import torch.backends.cudnn as cudnn

        cudnn.deterministic = bool(deterministic)
        cudnn.benchmark = (not deterministic) if cudnn_benchmark is None else bool(cudnn_benchmark)
    except Exception:
        pass


def set_performance_mode(seed: int = SEED, omp_num_threads: Optional[int] = 0) -> None:
    """Configure runtime for speed-focused execution."""
    set_global_determinism(
        seed=seed,
        deterministic=False,
        omp_num_threads=omp_num_threads,
        cudnn_benchmark=True,
    )


set_global_determinism(SEED)
