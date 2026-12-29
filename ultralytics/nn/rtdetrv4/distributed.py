"""Small distributed helpers used by the imported RT-DETRv4 and EdgeCrafter criteria."""

import torch


def is_dist_available_and_initialized() -> bool:
    """Return whether torch.distributed is ready for collective operations."""
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def is_dist_avail_and_initialized() -> bool:
    """EdgeCrafter-compatible alias."""
    return is_dist_available_and_initialized()


def get_world_size() -> int:
    """Return the active distributed world size, or one in single-process mode."""
    return torch.distributed.get_world_size() if is_dist_available_and_initialized() else 1
