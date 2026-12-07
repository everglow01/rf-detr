# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Pixel equivalence of compressed COCO masks at the first native resize."""

import numpy as np
import pycocotools.mask as coco_mask
import pytest
import torch
from PIL import Image

from rfdetr.datasets._rle_resize import resize_compressed_masks
from rfdetr.datasets._torchvision import Resize
from rfdetr.datasets.coco import ConvertCoco


class TestCompressedResize:
    @pytest.mark.parametrize("out_hw", [(79, 31), (8, 12), (47, 61), (1, 1)])
    def test_matches_native_boolean_resize(self, out_hw: tuple[int, int]) -> None:
        """Check holes, separated runs, the final pixel, empty/full masks and text/byte counts."""
        h, w = 47, 61
        original = np.zeros((4, h, w), dtype=np.uint8)
        original[1] = 1
        original[2, 0, 0] = original[2, -1, -1] = 1
        original[2, 9:25, 18:21] = 1
        original[3] = np.random.default_rng(25).integers(0, 2, (h, w))
        rles = [coco_mask.encode(np.asfortranarray(mask)) for mask in original]
        rles[2]["counts"] = rles[2]["counts"].decode("ascii")
        _, target = Resize(out_hw)(Image.new("RGB", (w, h)), {"masks": torch.from_numpy(original).bool()})
        actual = resize_compressed_masks(rles, (h, w), out_hw)
        assert actual.dtype == torch.bool
        assert torch.equal(actual, target["masks"])
        assert resize_compressed_masks([], (h, w), out_hw).shape == (0, *out_hw)

    def test_box_filter_and_mixed_annotation_fallback(self) -> None:
        """Filter degenerate boxes in the same order and preserve mask rows in a mixed-format image."""
        img = Image.new("RGB", (11, 13))
        rle = coco_mask.encode(np.asfortranarray(np.ones((13, 11), np.uint8)))
        keep = {"category_id": 1, "area": 25, "bbox": [2, 1, 5, 5], "segmentation": rle}
        empty_box = dict(keep, bbox=[5, 2, 0, 0])
        prepare = ConvertCoco(include_masks=True)
        prepare.defer_rle_masks = True
        _, deferred = prepare(img, {"image_id": 1, "annotations": [empty_box, keep]})
        assert "masks" not in deferred
        _, target = Resize((7, 8))(img, deferred)
        assert target["masks"].shape == (1, 7, 8)
        assert target["masks"].all()
        assert "_coco_rle_masks" not in target
        _, mixed = prepare(img, {"image_id": 1, "annotations": [keep, dict(keep, segmentation=[])]})
        assert mixed["masks"].shape == (2, 13, 11)
        assert not mixed["masks"][1].any()
