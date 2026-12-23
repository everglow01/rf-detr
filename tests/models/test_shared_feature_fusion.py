# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CPU coverage for the optional shared P4 fusion path."""

import pytest
import torch

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRSegSmallConfig, SegmentationTrainConfig
from rfdetr.models.backbone.projector import MultiScaleProjector
from rfdetr.models.lwdetr import build_model
from rfdetr.training.param_groups import get_param_dict


@pytest.mark.parametrize("override", [{"out_feature_indexes": [3, 9, 12]}, {"projector_scale": ["P3"]}])
def test_shared_fusion_requires_both_stages_and_p4(override: dict) -> None:
    """Fail early when the requested inputs or destination are absent."""
    with pytest.raises(ValueError, match="shared_feature_fusion requires"):
        RFDETRSegSmallConfig(shared_feature_fusion=True, device="cpu", **override)


def test_shared_fusion_identity_and_gradients() -> None:
    """Enabling N3 alone preserves the original P4 until the residual projection opens."""
    config = RFDETRSegSmallConfig(device="cpu")
    assert not config.shared_feature_fusion
    config.shared_feature_fusion = True
    args = _namespace_from_configs(config, SegmentationTrainConfig(dataset_dir="."))
    args.force_no_pretrain = True
    model = build_model(args)
    backbone = model.backbone[0]
    fusion = backbone.projector.shared_feature_fusion
    assert fusion is not None and sum(p.numel() for p in fusion.parameters()) == 21_152
    assert args.ia_bce_loss and backbone.cross_attn_projector is None and model.transformer.spatial_adapter is None
    groups = get_param_dict(args, model)
    for param in fusion.parameters():
        assert [g["lr"] for g in groups for p in g["params"] if p is param] == [args.lr]

    levels = [torch.randn(1, 384, 4, 6, requires_grad=True) for _ in range(4)]
    shared = torch.randn(1, 256, 4, 6)
    initial = fusion(shared, levels)
    assert torch.equal(initial, shared)
    initial.square().mean().backward()
    assert torch.count_nonzero(fusion.output.weight.grad)
    assert not torch.count_nonzero(fusion.detail[0].weight.grad)
    assert not torch.count_nonzero(fusion.gate.weight.grad)

    with torch.no_grad():
        fusion.output.weight.fill_(0.01)
    fusion.zero_grad(set_to_none=True)
    result = fusion(shared, levels)
    expected = shared + fusion.output(fusion.detail(levels[1]) * (0.5 + fusion.gate(levels[3]).sigmoid()))
    torch.testing.assert_close(result, expected)
    result.square().mean().backward()
    for param in fusion.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all() and torch.count_nonzero(param.grad)
    assert torch.count_nonzero(levels[1].grad) and torch.count_nonzero(levels[3].grad)
    assert levels[0].grad is None and levels[2].grad is None


def test_fusion_changes_only_p4_and_uses_stage_numbers() -> None:
    """A different set of encoder taps must not shift the source or the target level."""
    settings = dict(in_channels=[8, 8, 8], out_channels=16, scale_factors=[2.0, 1.0, 0.5])
    base = MultiScaleProjector(**settings).eval()
    fused = MultiScaleProjector(**settings, fusion_stages=[6, 9, 12]).eval()
    assert base.shared_feature_fusion is None
    fused.load_state_dict(base.state_dict(), strict=False)
    levels = [torch.randn(1, 8, 4, 6) for _ in range(3)]
    with torch.no_grad():
        original = base(levels)
        fusion = fused.shared_feature_fusion
        assert fusion is not None
        fusion.output.weight.fill_(0.01)
        actual = fused(levels)
        residual = fusion.output(fusion.detail(levels[0]) * (0.5 + fusion.gate(levels[2]).sigmoid()))
    assert torch.equal(original[0], actual[0]) and torch.equal(original[2], actual[2])
    assert not torch.equal(original[1], actual[1])
    torch.testing.assert_close(actual[1], original[1] + residual)
