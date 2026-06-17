"""
Shared Utilities
=================
Functions used across multiple modules.
"""

from __future__ import annotations


def has_gpu() -> bool:
    """Check if CUDA GPU is available."""
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False
