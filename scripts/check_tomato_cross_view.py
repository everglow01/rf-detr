# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Gate a cross-view run on native-output parity and actual gradients on augmented training data."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from rfdetr.datasets.coco import CocoDetection
from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.tensors import make_collate_fn
from scripts.diagnose_tomato_e1 import configurations


def seed(n: int) -> None:
    random.seed(n)
    torch.manual_seed(n)
    np.random.seed(n)


def check(args: argparse.Namespace) -> None:
    """Exercise actual crops, one-to-one matches, RF-DETR losses, and shared gradients."""
    mc, tc = configurations(args)
    mc.pretrain_weights = None
    tc.dataset_dir = str(args.dataset)
    tc.cross_view_teacher_cache = str(args.cache)
    tc.cross_view_loss_coef = 0.1
    data = RFDETRDataModule(mc, tc)
    data.setup("fit")
    dataset = data._dataset_train
    assert isinstance(dataset, CocoDetection)
    mod = RFDETRModelModule(mc, tc, load_encoder_weights=False).cuda().train()
    mod.model.load_state_dict(torch.load(args.checkpoint, weights_only=False, map_location="cpu")["model"], strict=True)
    base_tc = tc.model_copy(update={"cross_view_loss_coef": 0.0, "cross_view_teacher_cache": None})
    base = RFDETRModelModule(mc, base_tc, load_encoder_weights=False).cuda().train()
    base.model.load_state_dict(mod.model.state_dict())
    assert "loss_cross_view" not in base.criterion.weight_dict
    assert "loss_cross_view" in mod.criterion.weight_dict
    collate = make_collate_fn(mc.patch_size * mc.num_windows, pack=False)
    for n in range(min(len(dataset), 1000)):
        seed(42 + n)
        image, tgt = dataset[n]
        if not ((tgt["view_retained"] >= 0.8) & (tgt["view_teacher"] >= 0.6)).any():
            continue
        batch, targets = collate([(image, tgt)])
        batch = batch.to("cuda")
        targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
        seed(1000 + n)
        raw = mod.model(batch, targets)
        loss = mod.criterion(raw, targets)
        if not loss["cross_view_matches"].item():
            continue
        seed(1000 + n)
        with torch.no_grad():
            base_raw = base.model(batch, targets)
            old = base.criterion(base_raw, targets)
        for k in ("pred_logits", "pred_boxes"):
            torch.testing.assert_close(base_raw[k], raw[k], rtol=0, atol=0)
        m0, m1 = base_raw["pred_masks"], raw["pred_masks"]
        if isinstance(m0, dict):
            for key, plane in m0.items():
                torch.testing.assert_close(plane, m1[key], rtol=0, atol=0)
        else:
            torch.testing.assert_close(m0, m1, rtol=0, atol=0)
        for k in old:
            torch.testing.assert_close(old[k], loss[k], rtol=0, atol=0)
        loss["loss_cross_view"].backward()
        norms = {
            name: sum(
                p.grad.detach().float().square().sum().item()
                for key, p in mod.model.named_parameters()
                if name in key and p.grad is not None
            )
            ** 0.5
            for name in ("class_embed", "transformer.decoder", "backbone")
        }
        assert all(np.isfinite(v) and v > 0 for v in norms.values()), norms
        result = {
            "image_id": int(tgt["image_id"].item()),
            "native_loss_terms_equal": len(old),
            "matched_queries": int(loss["cross_view_matches"].item()),
            "loss": float(loss["loss_cross_view"].detach()),
            "gradient_l2": norms,
        }
        args.output.write_text(json.dumps(result, indent=2))
        print("CROSS_VIEW_REAL_BATCH", result, flush=True)
        return
    raise RuntimeError("No supervised crop found in the real-batch probe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "checkpoint", "dataset", "cache", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    check(parser.parse_args())
