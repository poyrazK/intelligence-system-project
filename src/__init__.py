"""Core modules for Project #24 Dual-Domain Audio Intelligence System."""

import os

# Prevent macOS dual-libomp deadlock/segfault between xgboost and torch wheels.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import xgboost  # noqa: F401
import torch

torch.set_num_threads(1)
