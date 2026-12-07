# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Sample COCO foreground runs directly on the native torchvision resize grid."""

from functools import lru_cache
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional


@lru_cache(maxsize=128)
def _source_indices(length: int, output: int, vertical: bool) -> NDArray[np.int64]:
    """Get the source pixel indices used by the installed CPU boolean-mask resize kernel."""
    # Torchvision casts boolean masks to float32 for nearest resizing. Resizing coordinate
    # values along each axis also preserves its rounding at integer boundaries.
    positions = torch.arange(length, dtype=torch.float32)
    if vertical:
        positions = positions[:, None]
        size = [output, 1]
    else:
        positions = positions[None, :]
        size = [1, output]
    return np.asarray(functional.resize(tv_tensors.Mask(positions), size).numpy(), dtype=np.int64).ravel()


def _run_ends(counts: str | bytes, pixels: int) -> NDArray[np.int64]:
    """Decode the COCO signed 5-bit, two-runs-back differential counts into exclusive offsets."""
    encoded = counts.encode("ascii") if isinstance(counts, str) else counts
    runs: list[int] = []
    value = shift = total = 0
    for byte in encoded:
        code = byte - 48
        if not 0 <= code <= 63 or shift > 60:
            raise ValueError("Invalid compressed COCO mask count")
        value |= (code & 31) << shift
        shift += 5
        if code & 32:
            continue
        if code & 16:
            value -= 1 << shift
        if len(runs) >= 3:
            value += runs[-2]
        total += value
        if value < 0 or total > pixels:
            raise ValueError("Compressed COCO mask count exceeds its canvas")
        runs.append(value)
        value = shift = 0
    if shift or total != pixels:
        raise ValueError("Compressed COCO mask does not cover its declared canvas")
    return np.cumsum(runs, dtype=np.int64)


def resize_compressed_masks(
    segmentations: list[dict[str, Any]], source_hw: tuple[int, int], output_hw: tuple[int, int]
) -> torch.Tensor:
    """Generate boolean instance masks at the first native resize, without a full-size decode.

    Args:
        segmentations: Compressed COCO RLE masks in target instance order.
        source_hw: Original COCO canvas height and width.
        output_hw: Height and width already selected by the native transform.

    Returns:
        A boolean tensor of shape (instances, output height, output width).
    """
    height, width = source_hw
    rows = _source_indices(height, output_hw[0], True)
    columns = _source_indices(width, output_hw[1], False)
    masks = np.zeros((len(segmentations), *output_hw), dtype=np.bool_)
    for mask, segmentation in zip(masks, segmentations):
        ends = _run_ends(segmentation["counts"], height * width)
        if len(ends) == 1:
            continue
        # COCO counts run down columns, starting with background. Only visit columns
        # between the first and last possible foreground pixel (the last run may be background).
        stop = ends[-1] if len(ends) % 2 == 0 else ends[-2]
        left, right = np.searchsorted(columns, (ends[0] // height, (stop - 1) // height + 1))
        offsets = rows[:, None] + height * columns[None, left:right]
        mask[:, left:right] = np.searchsorted(ends, offsets, side="right") & 1
    return torch.from_numpy(masks)
