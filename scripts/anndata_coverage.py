"""Recover observed coordinates from the compact metadata of an AnnData join."""

import numpy as np


def observed_mask(data, max_bytes=64 * 1024 * 1024):
    """Return a boolean observations-by-variables array. True means measured."""
    rows, cols = data.shape
    if max_bytes < 0 or rows * cols > max_bytes:
        raise ValueError("observed mask exceeds its uncompressed byte limit")
    metadata = data.uns["kira_concat"]
    policy = metadata["fill_policy"]
    if policy in ("reject", "zero"):
        return np.ones(data.shape, dtype=bool)
    if policy != "missing":
        raise ValueError(f"unknown fill policy {policy!r}")
    axis = metadata["stacked_axis"]
    if axis == "obs":
        source = np.asarray(data.obs["kira_source"], dtype=object)
        shared = cols
    elif axis == "var":
        source = np.asarray(data.var["kira_source"], dtype=object)
        shared = rows
    else:
        raise ValueError(f"unknown stacked axis {axis!r}")
    if not all(isinstance(item, str) and item in ("left", "right") for item in source):
        raise ValueError("kira_source must identify left or right for every stacked coordinate")
    left, right = (np.asarray(metadata[side]) for side in ("left", "right"))
    if any(vector.shape != (shared,) or vector.dtype != np.bool_ for vector in (left, right)):
        raise ValueError("coverage flags must be boolean vectors matching the shared axis")
    by_source = np.where((source == "left")[:, None], left[None, :], right[None, :])
    return by_source if axis == "obs" else by_source.T
