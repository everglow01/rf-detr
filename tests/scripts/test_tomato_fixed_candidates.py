# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Check whole-score ties, detection identity and source grouping in the frozen score audit."""

import numpy as np

from scripts.compare_tomato_fixed_candidates import evaluate, source


def test_budget_preserves_whole_score_ties_and_instance_identity() -> None:
    """Tied false positives jump over the budget; a lower-score stem may enter after rescoring."""
    records = [{"i": 4, "ids": [90, 92], "iou": [[1, 0], [0, 0], [0, 0], [0, 1]]}]
    first = evaluate(records, np.array([0.9, 0.5, 0.5, 0.2]), 1)
    second = evaluate(records, np.array([0.9, 0.5, 0.5, 0.8]), 1)
    assert (first["fp"], first["tp"], set(first["hits"])) == (0, 1, {90})
    assert (second["fp"], second["tp"], set(second["hits"])) == (0, 2, {90, 92})
    assert first["fixed"] == {"tp": 1, "fp": 2}


def test_slices_and_augmentations_share_their_parent_frame() -> None:
    """A held-out frame cannot re-enter fitting under another crop or augmentation name."""
    assert source("images/plant07_slice_2_png.rf.001.jpg") == source("images/plant07_slice_5_png.rf.778.jpg")
