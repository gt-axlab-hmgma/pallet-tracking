import json
from pathlib import Path

import pytest

from palletvision_warehouse.calibrate import fit_base


def test_calibration_rejects_insufficient_train_worlds_without_using_eval(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [dict(seed=i, split="test", image=str(i), source_run="never-read") for i in range(10)]
        )
    )
    with pytest.raises(ValueError, match="original TRAIN"):
        fit_base(manifest, tmp_path / "fit", fit_worlds=2, holdout_worlds=1)


def test_calibration_rejects_reused_training_worlds(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [dict(seed=1, split="train", image=str(i), source_run="never-read") for i in range(4)]
        )
    )
    with pytest.raises(ValueError, match="one image per training world"):
        fit_base(manifest, tmp_path / "fit", fit_worlds=2, holdout_worlds=1)
