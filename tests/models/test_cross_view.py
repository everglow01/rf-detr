# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Regression checks for crop-only, category-selective full-view distillation."""

import torch
from PIL import Image

from rfdetr.datasets._torchvision import crop
from rfdetr.models.criterion import SetCriterion


def test_crop_retention_follows_mask_and_box_filter() -> None:
    mask = torch.zeros(3, 10, 10, dtype=torch.bool)
    mask[0, :, :2] = True
    mask[1, 4:6, :] = True
    mask[2, :, 8:] = True
    target = {
        "masks": mask,
        "boxes": torch.tensor([[0.0, 0, 2, 10], [0, 4, 10, 6], [8, 0, 10, 10]]),
        "view_teacher": torch.tensor([0.0, 0.9, 0.7]),
        "view_retained": torch.full((3,), -1.0),
    }
    image = Image.new("RGB", (10, 10))
    _, unchanged = crop(image, target, 0, 0, 10, 10)
    assert unchanged["view_retained"].tolist() == [-1.0, -1.0, -1.0]
    image, cut = crop(image, target, 0, 2, 10, 8)
    torch.testing.assert_close(cut["view_retained"], torch.tensor([0.8, 1.0]))
    _, cut2 = crop(image, cut, 0, 1, 10, 7)
    torch.testing.assert_close(cut2["view_retained"], torch.tensor([0.7, 1.0]))
    torch.testing.assert_close(cut2["view_teacher"], torch.tensor([0.9, 0.7]))


def test_only_low_scoring_good_visible_crop_receives_gradient() -> None:
    criterion = SetCriterion.__new__(SetCriterion)
    torch.nn.Module.__init__(criterion)
    criterion.mask_quality_chunk_size = 4
    logits = torch.zeros(1, 6, 3)
    logits[0, 4, 1] = 4.0
    logits.requires_grad_()
    masks = torch.ones(1, 6, 3, 3)
    masks[:, 3] = -1
    outputs = {"pred_logits": logits, "pred_masks": masks, "mask_padding": torch.zeros(1, 3, 3, dtype=torch.bool)}
    target = {
        "masks": torch.ones(6, 3, 3, dtype=torch.bool),
        "labels": torch.ones(6, dtype=torch.long),
        "view_teacher": torch.tensor([0.9, 0.9, 0.9, 0.9, 0.9, 0.0]),
        "view_retained": torch.tensor([0.8, -1.0, 0.7, 1.0, 1.0, 1.0]),
    }
    ids = torch.arange(6)
    result = criterion.loss_cross_view(outputs, [target], [(ids, ids)])
    assert result["cross_view_matches"].item() == 1
    result["loss_cross_view"].backward()
    assert logits.grad.nonzero().tolist() == [[0, 0, 1]]
    assert logits.grad[0, 0, 1] < 0
    target["view_teacher"].zero_()
    empty = criterion.loss_cross_view(outputs, [target], [(ids, ids)])
    assert empty["loss_cross_view"].requires_grad and empty["loss_cross_view"].item() == 0
