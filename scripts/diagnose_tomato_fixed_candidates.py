# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Extract frozen native tomato candidates and evidence for paired score diagnostics."""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as functional
from pycocotools import mask as coco
from skimage.morphology import skeletonize  # type: ignore[import-not-found]

from rfdetr.training.module_data import RFDETRDataModule
from rfdetr.training.module_model import RFDETRModelModule
from scripts.diagnose_tomato_e1 import configurations
from scripts.evaluate_tomato_points import farthest

Row = dict[str, Any]
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "output/output1"
CHECKSUM = "310251e50db12254df384a9da8291c16435ff14e69c902b46eb796cad3c60983"


def read_gzip(path: Path) -> Any:
    """Read a compressed JSON archive."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def fruit_layout(box: np.ndarray, fruits: list[tuple[int, float, np.ndarray]], query: int) -> np.ndarray:
    """Describe the three nearest distinct predicted fruits relative to the stem box."""
    slots = np.zeros((3, 6))
    neighbors = sorted((np.linalg.norm(b[:2] - box[:2]), q, s, b) for q, s, b in fruits if q != query)
    chosen: list[np.ndarray] = []
    for dist, _, score, b in neighbors:
        lo, hi = b[:2] - b[2:] / 2, b[:2] + b[2:] / 2
        duplicate = False
        for old in chosen:
            inter = np.maximum(0, np.minimum(hi, old[:2] + old[2:] / 2) - np.maximum(lo, old[:2] - old[2:] / 2)).prod()
            duplicate |= inter > 0.7 * (b[2:].prod() + old[2:].prod() - inter)
        if duplicate:
            continue
        slots[len(chosen)] = [
            *(b[:2] - box[:2]),
            dist,
            np.log((b[2:].prod() + 1e-6) / (box[2:].prod() + 1e-6)),
            score,
            1,
        ]
        chosen.append(b)
        if len(chosen) == len(slots):
            break
    return slots.ravel()


def path_sites(mask: np.ndarray, seed: int) -> list[tuple[int, int]]:
    """Pick two tips, two interior sites and two seeded random sites on the same skeleton path."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return []
    component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    nodes = set(zip(*np.nonzero(skeletonize(labels == component)), strict=True))
    if not nodes:
        return []
    start = farthest(nodes, min(nodes))[0]
    end, distances, parents = farthest(nodes, start)
    path = [end]
    while path[-1] != start:
        path.append(parents[path[-1]])
    if len(path) < 2:
        return []
    rng = np.random.default_rng(seed)
    return [
        start,
        end,
        *(min(path, key=lambda p: abs(distances[p] - f * distances[end])) for f in (0.4, 0.6)),
        *(path[k] for k in rng.choice(len(path), 2, replace=False)),
    ]


def contours(mask: np.ndarray) -> list:
    """Export exact integer outline vertices for visual review."""
    curves, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    return [c[:, 0, :].tolist() for c in curves if len(c)]


def evidence(raw: Row, hooks: Row, qs: list[int], image_id: int) -> dict[str, list]:
    """Read query appearance, fruit geometry and equal-area local patches without changing predictions."""
    boxes = raw["pred_boxes"][0].float().cpu().numpy()
    fruit_scores = raw["pred_logits"][0, :, [0, 2]].sigmoid().amax(-1).float().cpu().numpy()
    fruits = [(int(q), float(fruit_scores[q]), boxes[q]) for q in np.flatnonzero(fruit_scores >= 0.30)]
    hs = hooks["query"][-1, 0].float()
    self_features = torch.cat((hs.reshape(len(hs), 16, -1).mean(-1), raw["pred_boxes"][0].float()), dim=-1)
    spatial = hooks["spatial"][0].float()
    height, width = spatial.shape[-2:]
    grid = (
        functional.avg_pool2d(spatial.reshape(16, -1, height, width).mean(1)[None], 7, 1, 3, count_include_pad=False)[0]
        .cpu()
        .numpy()
    )
    mask = (raw["pred_masks"][0, qs] > 0).cpu().numpy()
    assert mask.shape[-2:] == (height, width)
    result: dict[str, list] = {
        "self": self_features[qs].cpu().tolist(),
        "fruit": [],
        "tips": [],
        "middle": [],
        "random": [],
    }
    for q, m in zip(qs, mask, strict=True):
        result["fruit"].append(fruit_layout(boxes[q], fruits, q).tolist())
        sites = path_sites(m, image_id * 65536 + q)
        for i, key in enumerate(("tips", "middle", "random")):
            v = np.zeros(33, dtype=np.float32)
            if sites:
                p, r = sites[2 * i : 2 * i + 2]
                a, b = grid[:, p[0], p[1]], grid[:, r[0], r[1]]
                v[:16], v[16:32], v[-1] = (a + b) / 2, abs(a - b), 1
            result[key].append(v.tolist())
    return result


@torch.inference_mode()
def extract(output: Path) -> None:
    """Replay validation first, then training images in validation geometry for offline probe labels."""
    output.mkdir(parents=True, exist_ok=False)
    base = RESULTS / "baseline-seg-small-v1-seed42"
    weights = base / "training/checkpoint_best_ema.pth"
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == CHECKSUM
    previous = read_gzip(RESULTS / "baseline100-resolution-frozen-20261120-v1/mature-instances.json.gz")
    archive = {r["i"]: r for r in previous["baseline-best_480"]}
    config, train = configurations(argparse.Namespace(config=base / "training.yaml", checkpoint=weights, output=output))
    train.batch_size = train.eval_batch_size = 1
    train.num_workers = 2
    train.amp_dtype = None
    torch.manual_seed(42)
    cv2.setNumThreads(0)
    model = RFDETRModelModule(config, train, load_encoder_weights=False).cuda().eval()
    data = RFDETRDataModule(config.model_copy(update={"resolution": 480}), train)
    data.setup("fit")
    hooks: Row = {}
    model.model.class_embed.register_forward_pre_hook(lambda _, args: hooks.update(query=args[0]))

    # The final decoder projection is first in eval; optional encoder projections must not replace it.
    def keep_first(module: Any, inputs: Any, value: torch.Tensor) -> None:
        hooks.setdefault("spatial", value)

    model.model.segmentation_head.spatial_features_proj.register_forward_hook(keep_first)
    for split in ("valid", "train"):
        if split == "train":
            data._dataset_train._transforms = data._dataset_val._transforms
            data._dataset_val = data._dataset_train
        annotations = json.loads(
            (ROOT / f"data/0/TOMATO.v7i.rfdetr-keypoints-v1/{split}/_annotations.coco.json").read_bytes()
        )
        images = {r["id"]: r for r in annotations["images"]}
        gt: dict[int, list] = defaultdict(list)
        for g in annotations["annotations"]:
            if g["category_id"] == 1:
                gt[g["image_id"]].append(g)
        review: list[Row] = []
        seen: set[int] = set()
        with gzip.open(output / f"{split}.jsonl.gz", "wt", encoding="utf-8") as stream:
            for samples, targets in data.val_dataloader():
                i = int(targets[0]["image_id"].item())
                assert i not in seen and tuple(samples.tensors.shape[-2:]) == (480, 480)
                seen.add(i)
                x = samples.to("cuda")
                hooks.clear()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw = model.model(x)
                    native = model.postprocess(raw, targets[0]["orig_size"].reshape(1, 2).cuda())[0]
                    _, labels, queries = model.postprocess._select_topk(raw["pred_logits"])
                    stem = labels[0] == 1
                    qs = queries[0, stem].tolist()
                    assert torch.equal(labels[0], native["labels"])
                    positives = []
                    if split == "train":
                        target = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in targets[0].items()}
                        raw["mask_padding"] = x.mask
                        torch.manual_seed(41000 + i)
                        pred, target_idx = model.criterion.matcher(raw, [target], group_detr=1)[0]
                        positives = pred.cpu()[target["labels"].cpu()[target_idx.cpu()] == 1].tolist()
                masks = native["masks"][stem, 0].cpu().numpy()
                encoded = coco.encode(np.asfortranarray(masks.transpose(1, 2, 0).astype(np.uint8))) if qs else []
                segs = [g["segmentation"] for g in gt[i]]
                ious = coco.iou(encoded, segs, [0] * len(segs)) if qs and segs else np.zeros((len(qs), len(segs)))
                row = dict(
                    i=i,
                    ids=[g["id"] for g in gt[i]],
                    q=qs,
                    s=native["scores"][stem].float().tolist(),
                    area=[int(coco.area(m)) for m in encoded],
                    iou=ious.tolist(),
                    positives=positives,
                    file=images[i]["file_name"],
                )
                if split == "valid":
                    assert all(row[k] == archive[i][k] for k in ("ids", "q", "s", "area", "iou")), i
                    available = list(range(len(segs)))
                    for j, score in enumerate(row["s"]):
                        if score < 0.30:
                            break
                        k = max(available, key=ious[j].__getitem__, default=None)
                        if k is not None and ious[j, k] >= 0.50:
                            available.remove(k)
                        else:
                            review.append(
                                dict(
                                    i=i,
                                    q=qs[j],
                                    score=score,
                                    iou=row["iou"][j],
                                    file=row["file"],
                                    prediction=contours(masks[j]),
                                    truth=[contours(coco.decode(s)) for s in segs],
                                )
                            )
                row.update(evidence(raw, hooks, qs, i))
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                if len(seen) % 100 == 0:
                    print(split, len(seen), flush=True)
        assert seen == set(images)
        if split == "valid":
            assert len(review) == 16 and seen == set(archive)
            (output / "review-masks.json").write_text(json.dumps(review, separators=(",", ":")))
        print("completed", split, len(seen), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    extract(parser.parse_args().output)
