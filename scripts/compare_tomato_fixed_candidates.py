# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Fit small CPU-only score probes, then compare immutable validation candidates at 20 false positives."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

Row = dict[str, Any]
ARMS = ("self", "fruit", "tips", "middle", "random")


def source(file: str) -> str:
    """Group augmentations and neighboring exported slices of one original frame."""
    return Path(file).name.split(".rf.")[0].split("_slice_")[0]


def read(path: Path) -> list[Row]:
    """Load one frozen split with aligned row order."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def arrays(rows: list[Row]) -> Row:
    """Flatten native candidates and assign offline labels from frozen RF-DETR matching."""
    result = {k: np.array([v for r in rows for v in r[k]], dtype=float) for k in (*ARMS, "s")}
    result["base"] = logit(np.clip(result["s"], 1e-6, 1 - 1e-6))
    result["group"] = np.array([source(r["file"]) for r in rows for _ in r["q"]])
    result["label"] = np.array([int(q in r["positives"]) for r in rows for q in r["q"]])
    result["use"] = np.array(
        [
            q in r["positives"] or (max(ious, default=0) < 0.1 and r["i"] not in {5, 75, 1162, 1238, 1353})
            for r in rows
            for q, ious in zip(r["q"], r["iou"], strict=True)
        ],
        dtype=bool,
    )
    return result


def design(data: Row, arm: str) -> np.ndarray:
    """Add exactly one type of evidence to the shared query and box."""
    return data["self"] if arm == "self" else np.column_stack((data["self"], data[arm]))


def fit(data: Row, arm: str, fit_mask: np.ndarray) -> tuple:
    """Fit a regularized residual to the native logit using only selected training rows."""
    use = fit_mask & data["use"]
    x = design(data, arm)[use]
    mu, sd = x.mean(0), x.std(0).clip(0.02)
    x = np.clip((x - mu) / sd, -5, 5)
    y, offset = data["label"][use], data["base"][use]
    # Balanced positive/negative influence; regularization and residual mixing fixed before validation.
    weight = np.where(y, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))

    def objective(w: np.ndarray) -> tuple:
        z = offset + x @ w
        loss = weight @ (np.logaddexp(0, z) - y * z) + 0.025 * (w @ w)
        return loss, x.T @ (weight * (expit(z) - y)) + 0.05 * w

    res = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    assert res.success, res.message
    return mu, sd, res.x


def predict(data: Row, arm: str, weights: tuple) -> np.ndarray:
    """Apply the same bounded offline correction for all probes."""
    mu, sd, w = weights
    delta = 0.5 * np.clip(np.clip((design(data, arm) - mu) / sd, -5, 5) @ w, -2, 2)
    if arm == "fruit":
        delta[data["fruit"][:, 5] == 0] = 0
    elif arm != "self":
        delta[data[arm][:, -1] == 0] = 0
    return expit(data["base"] + delta)


def shuffled(data: Row, seed: int) -> Row:
    """Swap geometric layout across sources while retaining actual neighbor count and scores."""
    fruit = data["fruit"].reshape(-1, 3, 6)
    out = fruit.copy()
    rng = np.random.default_rng(seed)
    for n in (1, 2, 3):
        pool = np.flatnonzero(fruit[:, :, 5].sum(1) == n)
        for j in pool:
            donors = pool[data["group"][pool] != data["group"][j]]
            if len(donors):
                other = rng.choice(donors)
                out[j, :n, :4] = fruit[other, :n, :4]
    return {**data, "fruit": out.reshape(-1, 18)}


def evaluate(rows: list[Row], scores: np.ndarray, budget: int) -> Row:
    """Greedily match in native tie order, accepting whole score levels, and compute stem mask AP."""
    candidates = [(r["i"], j, r["ids"], ious) for r in rows for j, ious in enumerate(r["iou"])]
    assert len(scores) == len(candidates) and np.isfinite(scores).all()
    order = sorted(range(len(scores)), key=lambda j: (-scores[j], candidates[j][0], candidates[j][1]))
    total = sum(len(r["ids"]) for r in rows)
    aps, operating, fixed = [], None, None
    for level in range(50, 100, 5):
        hits: dict[int, list] = {}
        errors = []
        tp_curve = []
        for index, k in enumerate(order):
            i, j, ids, ious = candidates[k]
            pos = max((n for n, g in enumerate(ids) if g not in hits), key=ious.__getitem__, default=None)
            if pos is not None and ious[pos] >= level / 100:
                hits[ids[pos]] = [i, j, float(scores[k]), ious[pos]]
            else:
                errors.append([i, j])
            tp_curve.append(len(hits))
            if level == 50 and (index + 1 == len(order) or scores[order[index + 1]] != scores[k]):
                if len(errors) <= budget:
                    operating = dict(
                        tp=len(hits), fp=len(errors), threshold=float(scores[k]), hits=hits.copy(), errors=errors.copy()
                    )
                if scores[k] >= 0.30:
                    fixed = dict(tp=len(hits), fp=len(errors))
        recall = np.asarray(tp_curve) / total
        precision = np.maximum.accumulate((np.asarray(tp_curve) / np.arange(1, len(order) + 1))[::-1])[::-1]
        indexes = np.searchsorted(recall, np.linspace(0, 1, 101))
        aps.append(float(np.r_[precision, 0][indexes].mean()))
    assert operating is not None and fixed is not None
    return {**operating, "fixed": fixed, "mask_ap": float(np.mean(aps))}


def write_rows(path: Path, rows: list[Row]) -> None:
    """Write per-instance paired results in an Excel-readable CSV."""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(output: Path) -> None:
    """Compare validation only after the shared training-source split and fits are fixed."""
    training, valid = (read(output / f"{split}.jsonl.gz") for split in ("train", "valid"))
    val_groups = {source(r["file"]) for r in valid}
    train_groups = {source(r["file"]) for r in training}
    eligible = [r for r in training if source(r["file"]) not in val_groups]
    dev_groups = {g for g in train_groups - val_groups if int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % 5 == 0}
    fitting = [r for r in eligible if source(r["file"]) not in dev_groups]
    dev = [r for r in eligible if source(r["file"]) in dev_groups]
    a = arrays(fitting)
    fit_mask = np.ones(len(a["s"]), dtype=bool)
    weights = {k: fit(a, k, fit_mask) for k in ARMS}
    protocol = dict(
        train_images=len(training),
        train_sources=len(train_groups),
        val_images=len(valid),
        val_sources=len(val_groups),
        shared_sources=len(val_groups & train_groups),
        fit_sources=len({source(r["file"]) for r in fitting}),
        fit_images=len(fitting),
        dev_sources=len(dev_groups),
        dev_images=len(dev),
        fit_used=int(a["use"].sum()),
        fit_positives=int(a["label"][a["use"]].sum()),
        sha256="310251e50db12254df384a9da8291c16435ff14e69c902b46eb796cad3c60983",
    )
    summary: Row = {"protocol": protocol}
    for name, records in (("development", dev), ("validation", valid)):
        data = arrays(records)
        scores = {k: predict(data, k, w) for k, w in weights.items()}
        scores["baseline"] = data["s"]
        scores["self_fruit_gate"] = np.where(data["fruit"][:, 5] > 0, scores["self"], data["s"])
        for seed in (11, 22, 33, 44, 55):
            scores[f"shuffle{seed}"] = predict(shuffled(data, seed), "fruit", weights["fruit"])
        budget = 20 if name == "validation" else max(1, round(20 * len(records) / 199))
        result = {k: evaluate(records, v, budget) for k, v in scores.items()}
        if name == "validation":
            base = result["baseline"]
            assert (base["tp"], base["fp"], base["fixed"]) == (109, 20, dict(tp=106, fp=16))
            prev = json.loads(
                (output.parent / "baseline100-resolution-frozen-20261120-v1/mature-summary.json").read_bytes()
            )
            protocol["native_baseline_mask_ap"] = prev["baseline-best_480"]["original"]["mask_ap"]
            assert abs(base["mask_ap"] - protocol["native_baseline_mask_ap"]) < 0.001
            instances = []
            for r in records:
                for gt in r["ids"]:
                    line = dict(image_id=r["i"], gt_id=gt)
                    for arm, z in result.items():
                        hit = z["hits"].get(gt)
                        line[arm] = int(hit is not None)
                        line[arm + "_query"] = r["q"][hit[1]] if hit else None
                        line[arm + "_score"] = hit[2] if hit else None
                    instances.append(line)
            assert len(instances) == 121
            write_rows(output / "paired-instances.csv", instances)
            fps = []
            by_id = {r["i"]: r for r in records}
            for arm, z in result.items():
                for i, j in z["errors"]:
                    fps.append(
                        dict(arm=arm, image_id=i, query=by_id[i]["q"][j], max_iou=max(by_id[i]["iou"][j], default=0))
                    )
            write_rows(output / "budget-fps.csv", fps)
        reference = result["baseline"]["hits"]
        summary[name] = {}
        for arm, z in result.items():
            hits = z.pop("hits")
            del z["errors"]
            z["gained"] = sorted([hits[g][0], g] for g in hits.keys() - reference.keys())
            z["lost"] = sorted([reference[g][0], g] for g in reference.keys() - hits.keys())
            summary[name][arm] = z
        summary[name + "_candidates"] = len(data["s"])
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary["validation"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
