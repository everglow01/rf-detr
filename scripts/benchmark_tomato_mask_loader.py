# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Replay fixed v4 batches on two local GPUs to compare COCO reading and worker lifetime.

This Linux diagnostic stops at batch transfer. It never builds a model or optimizer. Run with the original baseline YAML
and a fresh output directory. Each case uses separate processes, identical per-image seeds and the native packed
collator, with warm JPEG file cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

import psutil  # type: ignore[import-untyped]

CASES = {"dense2": (False, 2, True), "dense1": (False, 1, False), "rle1": (True, 1, False), "rle2": (True, 2, True)}


class FixedImages:
    """Select an ordered slice of a native dataset and seed augmentation by image ID."""

    def __init__(self, dataset: Any, ids: list[int]) -> None:
        self.dataset = dataset
        native = {iid: i for i, iid in enumerate(dataset.ids)}
        self.items = [(iid, native[iid]) for iid in ids]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Any:
        import torch

        iid, native_index = self.items[index]
        torch.default_generator.manual_seed(42 + iid)
        return self.dataset[native_index]


def select_images(dataset: Any, count: int, seed: int) -> tuple[list[int], dict[str, int]]:
    """Match the split's high-resolution proportion, forcing a dense and a thin-stem case."""
    images = dataset.coco.imgs
    annotations = dataset.coco.imgToAnns
    large = sorted(i for i, im in images.items() if max(im["width"], im["height"]) > 2000)
    large_set = set(large)
    small = sorted(set(images) - large_set)
    dense = max(large, key=lambda i: len(annotations[i]))
    thin = min(
        (a["area"] / (images[i]["width"] * images[i]["height"]), i)
        for i in large
        for a in annotations[i]
        if a["category_id"] == 1 and a["area"] > 0
    )[1]
    forced = list(dict.fromkeys([dense, thin]))
    n_large = round(count * len(large) / len(images))
    rng = random.Random(seed)
    ids = forced + rng.sample(sorted(large_set - set(forced)), n_large - len(forced))
    ids.extend(rng.sample(small, count - len(ids)))
    rng.shuffle(ids)
    return ids, {"most_instances": dense, "thinnest_relative_stem": thin}


def tensor_hash(tensors: dict[str, Any]) -> str:
    """Hash names, dtypes, shapes and every tensor byte in stable order."""
    digest = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        digest.update(str((name, str(value.dtype), list(value.shape))).encode())
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()


def run_rank(args: argparse.Namespace) -> None:
    """Replay train, validation and the same train batches using one GPU and its native data pipeline."""
    import torch
    import torch.distributed as dist
    import yaml
    from torch.utils.data import DataLoader, Dataset

    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.config import AugmentationBackend, MultiScale, RFDETRSegSmallConfig, SegmentationTrainConfig
    from rfdetr.datasets.coco import build_roboflow_from_coco
    from rfdetr.utilities.tensors import make_collate_fn

    rank = args.rank
    case_dir = args.output / args.case
    optimized, workers, persistent = CASES[args.case]
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("gloo", init_method=(case_dir / "rendezvous").as_uri(), world_size=2, rank=rank)
    raw = yaml.safe_load(args.config.read_text())["model"]
    mc = RFDETRSegSmallConfig(**raw["model_config"]["init_args"])
    settings = dict(raw["train_config"]["init_args"])
    for key, enum in (("multi_scale", MultiScale), ("augmentation_backend", AugmentationBackend)):
        if settings.get(key) in enum.__members__:
            settings[key] = enum[settings[key]]
    tc = SegmentationTrainConfig(
        **dict(settings, num_workers=workers, persistent_workers=persistent, resize_rle_masks=optimized)
    )
    ns = _namespace_from_configs(mc, tc)
    if tc.batch_size != 8 or tc.eval_batch_size != 1 or tc.prefetch_factor != 1 or not tc.pack_targets:
        raise ValueError("This replay expects the original v4 baseline loader settings")
    collate = make_collate_fn(mc.patch_size * mc.num_windows, pack=True)
    loaders: dict[str, DataLoader[Any]] = {}
    metadata = {}
    for split, size, count in (("train", 8, args.batches * 16), ("val", 1, 16)):
        ds = build_roboflow_from_coco(split, ns, mc.resolution)
        if ds.prepare.defer_rle_masks != optimized or (ds.cat2label or {}).get(1) != 1:
            raise ValueError("Requested mask reader or stem category is not active")
        chosen, forced = select_images(ds, count, 417 if split == "train" else 619)
        chosen = chosen[rank::2]
        for iid in chosen:
            (Path(ds.root) / ds.coco.imgs[iid]["file_name"]).read_bytes()
        metadata[split] = {
            "ids": chosen,
            "forced": forced,
            "source_annotations_sha256": hashlib.sha256(
                (Path(ds.root) / "_annotations.coco.json").read_bytes()
            ).hexdigest(),
        }
        loaders[split] = DataLoader(
            cast("Dataset[Any]", FixedImages(ds, chosen)),
            batch_size=size,
            num_workers=workers,
            persistent_workers=persistent,
            prefetch_factor=1,
            pin_memory=True,
            collate_fn=collate,
        )
    record = {
        "rank": rank,
        "case": args.case,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(rank),
        "splits": metadata,
        "phases": {},
        "optimizer_steps": 0,
    }
    for phase, split in (("train_first", "train"), ("valid", "val"), ("train_repeat", "train")):
        dist.barrier()
        if rank == 0:
            (case_dir / "phase").write_text(phase)
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        started = previous = time.monotonic()
        arrivals, steps, checks = [], [], []
        for images, targets in loaders[split]:
            arrivals.append(time.monotonic() - previous)
            if phase != "train_repeat":
                for index, target in enumerate(targets):
                    labels = target["labels"]
                    stems = target["masks"][labels == 1]
                    checks.append(
                        {
                            "id": int(target["image_id"].item()),
                            "image": tensor_hash({"rgb": images.tensors[index], "pad": images.mask[index]}),
                            "target": tensor_hash(target),
                            "stem": tensor_hash({"stem_masks": stems}),
                            "instances": len(labels),
                            "stems": len(stems),
                            "visible_stems": int(stems.flatten(1).any(1).sum()),
                        }
                    )
            # Exercise the native packed transfer to both real cards, then discard the batch.
            gpu_images = images.to(device, non_blocking=True)
            gpu_targets = targets.to_list(device, non_blocking=True)
            torch.cuda.synchronize()
            del gpu_images, gpu_targets, images, targets
            dist.barrier()
            now = time.monotonic()
            steps.append(now - previous)
            previous = now
        elapsed = time.monotonic() - started
        dist.barrier()
        record["phases"][phase] = {
            "seconds": elapsed,
            "wait_s": arrivals,
            "step_s": steps,
            "checked": checks,
            "gpu_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }
        if rank == 0:
            print(args.case, phase, round(elapsed, 2), "s", flush=True)
            (case_dir / "phase").write_text(phase + "_after")
        dist.barrier()
        time.sleep(1.2)  # Sample worker residency after exhaustion, outside the measured phase.
    (case_dir / f"rank{rank}.json").write_text(json.dumps(record))
    dist.destroy_process_group()


def sample_memory(roots: list[subprocess.Popen[bytes]], phase: str, measures: dict[str, Any]) -> float:
    """Measure host headroom and proportional set size of just these two process trees."""
    processes = {}
    for proc in roots:
        if proc.poll() is None:
            try:
                parent = psutil.Process(proc.pid)
                processes.update({item.pid: item for item in [parent, *parent.children(recursive=True)]})
            except psutil.NoSuchProcess:
                continue
    pss = workers = 0
    for pid, item in processes.items():
        try:
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                if line.startswith("Pss:"):
                    pss += int(line.split()[1])
                    break
            workers += item.name() == "pt_data_worker"
        except (ProcessLookupError, FileNotFoundError, psutil.NoSuchProcess):
            continue
    available = float(psutil.virtual_memory().available) / 2**30
    row = measures.setdefault(
        phase, {"peak_pss_gib": 0, "min_available_gib": available, "peak_workers": 0, "samples": 0}
    )
    row.update(
        peak_pss_gib=max(row["peak_pss_gib"], pss / 2**20),
        min_available_gib=min(row["min_available_gib"], available),
        peak_workers=max(row["peak_workers"], workers),
        samples=row["samples"] + 1,
    )
    return available


def run_case(args: argparse.Namespace, name: str) -> None:
    """Launch only the two diagnostic processes and stop them if host memory becomes scarce."""
    folder = args.output / name
    folder.mkdir()
    procs = []
    measures: dict[str, Any] = {}
    try:
        for rank in range(2):
            command = [
                sys.executable,
                "-B",
                "-u",
                str(Path(__file__).resolve()),
                "--config",
                str(args.config),
                "--output",
                str(args.output),
                "--batches",
                str(args.batches),
                "--case",
                name,
                "--rank",
                str(rank),
            ]
            procs.append(subprocess.Popen(command, start_new_session=True))
        while any(proc.poll() is None for proc in procs):
            phase_file = folder / "phase"
            phase = phase_file.read_text().strip() if phase_file.exists() else "setup"
            if sample_memory(procs, phase or "setup", measures) < args.min_available_gib:
                raise RuntimeError(f"{name}: host memory reserve reached, stopped the diagnostic")
            if any(proc.poll() not in (0, None) for proc in procs):
                raise RuntimeError(f"{name}: diagnostic process failed")
            time.sleep(0.30)
        if any(proc.returncode != 0 for proc in procs):
            raise RuntimeError(f"{name}: incomplete rank output")
    finally:
        for proc in procs:
            if proc.poll() is None:
                if sys.platform == "win32":
                    proc.terminate()
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
        (folder / "memory.json").write_text(json.dumps(measures, indent=2))


def main() -> None:
    """Run all worker/reader cases and reject any differing input, target or stem mask."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--min-available-gib", type=float, default=3.5)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--rank", type=int, choices=(0, 1))
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("Linux /proc is required for process-tree memory sampling")
    args.output = args.output.resolve()
    if args.rank is not None:
        run_rank(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    references = {}
    for name in CASES:
        run_case(args, name)
        for rank in range(2):
            record = json.loads((args.output / name / f"rank{rank}.json").read_text())
            for phase in ("train_first", "valid"):
                checks = record["phases"][phase]["checked"]
                key = (rank, phase)
                if name == "dense2":
                    references[key] = checks
                elif checks != references[key]:
                    raise ValueError(f"{name} rank={rank} phase={phase}: fixed inputs or labels differ")
    (args.output / "verified.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "cases": list(CASES),
                "optimizer_steps": 0,
                "batches_per_rank": args.batches,
                "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                "compared_train_images": sum(len(references[r, "train_first"]) for r in range(2)),
                "compared_valid_images": sum(len(references[r, "valid"]) for r in range(2)),
                "all_image_target_and_stem_hashes_equal": True,
            },
            indent=2,
        )
    )
    print("All fixed image, target and stem mask hashes agree", flush=True)


if __name__ == "__main__":
    main()
