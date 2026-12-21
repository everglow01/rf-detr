# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CPU checks for the optional decoder spatial adapter."""

import pytest
import torch

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRSegSmallConfig, SegmentationTrainConfig
from rfdetr.models.lwdetr import build_model
from rfdetr.models.transformer import build_transformer
from rfdetr.training.param_groups import get_param_dict
from tests.models._transformer_support import single_level_two_stage_transformer


def test_adapter_defaults_off() -> None:
    """An existing configuration must not add any adapter parameters."""
    config = RFDETRSegSmallConfig(device="cpu")
    args = _namespace_from_configs(config, SegmentationTrainConfig(dataset_dir="."))
    assert not args.decoder_spatial_adapter
    args.num_feature_levels = len(config.projector_scale)
    assert build_transformer(args).spatial_adapter is None


@pytest.mark.parametrize("option", ["dual_projector", "dual_projector_kp_only"])
def test_adapter_rejects_dual_projection(option: str) -> None:
    """An N2 run must not silently use N1 or send features to the keypoint path."""
    with pytest.raises(ValueError, match="incompatible with dual_projector"):
        RFDETRSegSmallConfig(decoder_spatial_adapter=True, **{option: True})


def test_adapter_requires_decoder() -> None:
    """A decoder-free model cannot consume the extra features."""
    with pytest.raises(ValueError, match="at least one decoder layer"):
        RFDETRSegSmallConfig(decoder_spatial_adapter=True, dec_layers=0)


def test_adapter_uses_projector_learning_rate() -> None:
    """N2 must use the projector rate even though its inputs are routed inside the transformer."""
    config = RFDETRSegSmallConfig(decoder_spatial_adapter=True, device="cpu")
    args = _namespace_from_configs(config, SegmentationTrainConfig(dataset_dir="."))
    args.force_no_pretrain = True
    model = build_model(args)
    adapter = model.transformer.spatial_adapter
    assert adapter is not None
    groups = get_param_dict(args, model)
    for param in adapter.parameters():
        assert [g["lr"] for g in groups for p in g["params"] if p is param] == [args.lr]


def test_adapter_config_and_gradients() -> None:
    """Check the initial identity and the two stages of gradient flow through the residual."""
    config = RFDETRSegSmallConfig(decoder_spatial_adapter=True, device="cpu")
    args = _namespace_from_configs(config, SegmentationTrainConfig(dataset_dir="."))
    args.num_feature_levels = len(config.projector_scale)
    adapter = build_transformer(args).spatial_adapter
    assert adapter is not None
    assert sum(p.numel() for p in adapter.parameters()) == 33_344

    src = torch.randn(1, 256, 8, 8, requires_grad=True)
    adapted = src + adapter(src)
    assert torch.equal(adapted, src)
    adapted.square().mean().backward()
    assert torch.count_nonzero(adapter[-1].weight.grad)
    assert not torch.count_nonzero(adapter[0].weight.grad)

    with torch.no_grad():
        adapter[-1].weight.add_(adapter[-1].weight.grad, alpha=-1.0)
    adapter.zero_grad(set_to_none=True)
    (src + adapter(src)).square().mean().backward()
    for p in adapter.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)


def test_adapter_only_changes_decoder_memory() -> None:
    """The original projection still drives proposal selection after the adapter becomes active."""
    transformer = single_level_two_stage_transformer(16, 3, decoder_spatial_adapter=True).eval()
    src = torch.randn(1, 16, 4, 4)
    masks = [torch.zeros(1, 4, 4, dtype=torch.bool)]
    inputs = ([src], masks, [torch.randn_like(src)], torch.rand(3, 4), torch.randn(3, 16))
    seen: list[torch.Tensor] = []
    transformer.decoder.register_forward_pre_hook(lambda _module, args: seen.append(args[1]))
    with torch.no_grad():
        original = transformer(*inputs)
        assert torch.equal(seen[0], src.flatten(2).transpose(1, 2))
        adapter = transformer.spatial_adapter
        assert adapter is not None
        adapter[-1].weight.normal_(std=0.1)
        updated = transformer(*inputs)
        assert not torch.equal(seen[0], seen[1])
        assert torch.equal(seen[1], (src + adapter(src)).flatten(2).transpose(1, 2))
        for i in (2, 3):
            assert torch.equal(original[i], updated[i])
