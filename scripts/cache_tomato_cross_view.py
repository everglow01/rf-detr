# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Cache reliable full-view stem scores by COCO training annotation ID for crop distillation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from PIL import Image
from pycocotools.coco import COCO

from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.training.module_model import RFDETRModelModule
from rfdetr.utilities.tensors import make_collate_fn
from scripts.diagnose_tomato_e1 import configurations


@torch.inference_mode()
def cache_scores(args: argparse.Namespace) -> None:
    """Match native final-layer stem predictions to training GT once on the full 480-pixel view."""
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = args.dataset / "train"
    annotation = folder / "_annotations.coco.json"
    coco = COCO(str(annotation))
    mc, tc = configurations(args)
    mc.pretrain_weights = None
    tc.dataset_dir = str(args.dataset)
    mod = RFDETRModelModule(mc, tc, load_encoder_weights=False).eval()
    mod.model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"], strict=True)
    mod = mod.requires_grad_(False).cuda()
    transform = make_coco_transforms_square_div_64(
        "val_speed", 480, patch_size=mc.patch_size, num_windows=mc.num_windows
    )
    collate = make_collate_fn(mc.patch_size * mc.num_windows, pack=False)
    scores = {}
    n_stems = 0
    ids = sorted(coco.getImgIds(catIds=[args.class_id]))
    for n, iid in enumerate(ids, 1):
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[iid], catIds=[args.class_id], iscrowd=False))
        n_stems += len(anns)
        with Image.open(folder / coco.imgs[iid]["file_name"]) as image:
            x, _ = transform(image.convert("RGB"), None)
        (batch,) = collate([(x,)])
        raw = mod.model(batch.to("cuda"))
        conf, labels, queries = mod.postprocess._select_topk(raw["pred_logits"])
        keep = (labels[0] == args.class_id) & (conf[0] >= 0.6)
        if keep.any() and anns:
            gt = np.stack(
                [
                    np.asarray(Image.fromarray(coco.annToMask(a)).resize((480, 480), Image.Resampling.NEAREST))
                    for a in anns
                ]
            )
            y = torch.as_tensor(gt, device="cuda").reshape(len(anns), -1).float()
            pred = raw["pred_masks"][0, queries[0, keep]].reshape(-1, 1, *raw["pred_masks"].shape[-2:])
            pred = (
                (functional.interpolate(pred.float(), (480, 480), mode="bilinear", align_corners=False)[:, 0] > 0)
                .flatten(1)
                .float()
            )
            inter = pred @ y.T
            iou = (inter / (pred.sum(1)[:, None] + y.sum(1) - inter).clamp_min(1)).cpu().numpy()
            for prob, overlaps in zip(conf[0, keep].tolist(), iou, strict=True):
                for k in np.argsort(-overlaps, kind="stable"):
                    if overlaps[k] < 0.5:
                        break
                    aid = anns[k]["id"]
                    if aid not in scores:
                        scores[aid] = prob
                        break
        if n % 100 == 0:
            print(f"full views {n}/{len(ids)}, reliable stems {len(scores)}/{n_stems}", flush=True)
    if not scores:
        raise ValueError("No reliable teacher stems")
    data = {
        "train_sha256": hashlib.sha256(annotation.read_bytes()).hexdigest(),
        "class_id": args.class_id,
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "full_images": len(ids),
        "total_stems": n_stems,
        "scores": scores,
    }
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    temporary.replace(args.output)
    print(f"TEACHER_READY {len(scores)}/{n_stems} stems", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "config", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--class-id", type=int, default=1)
    cache_scores(parser.parse_args())
