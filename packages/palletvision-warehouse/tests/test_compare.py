import json
from pathlib import Path

import pytest
from test_replay import inputs

from palletvision_warehouse.compare import compare


def fixture(tmp_path: Path) -> Path:
    tracks, video, zones = inputs(tmp_path / "inputs")
    truth = tmp_path / "truth.json"
    truth.write_text(
        json.dumps([dict(event_type="enter", object_type="A", zone_id="z", time_seconds=1.1)])
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                clips=[
                    dict(
                        name="clip",
                        tracks=str(tracks),
                        video=str(video),
                        zones=str(zones),
                        truth=str(truth),
                    )
                ]
            )
        )
    )
    return manifest


def test_comparison_keeps_complete_stream_and_separate_scoring(tmp_path: Path) -> None:
    manifest = fixture(tmp_path)
    out = tmp_path / "comparison"
    result = compare(
        manifest, out, variants={"one": dict(observations=1), "two": dict(observations=2)}
    )
    assert result["frames"] == 25
    for score in result["totals"].values():
        assert (score["tp"], score["fp"], score["fn"]) == (1, 0, 0)
    status = json.loads((out / "status.json").read_text())
    assert status["inputs_verified"]
    plan = json.loads((out / "plan.json").read_text())
    assert "learned_base" not in plan["variants"]["one"]
    with pytest.raises(FileExistsError):
        compare(manifest, out)


def test_invalid_names_and_learned_options_are_rejected(tmp_path: Path) -> None:
    manifest = fixture(tmp_path)
    with pytest.raises(ValueError, match="identifiers"):
        compare(manifest, tmp_path / "bad", variants={"../escape": {}})
    with pytest.raises(TypeError):
        compare(manifest, tmp_path / "learned", variants={"bad": dict(learned_base=True)})


def test_truth_does_not_change_emitted_movements(tmp_path: Path) -> None:
    manifest = fixture(tmp_path)
    compare(manifest, tmp_path / "first", variants={"one": {}})
    (tmp_path / "truth.json").write_text("[]")
    result = compare(manifest, tmp_path / "second", variants={"one": {}})
    one = json.loads((tmp_path / "first/clip.json").read_text())["events"]
    two = json.loads((tmp_path / "second/clip.json").read_text())["events"]
    assert one == two
    assert result["totals"]["one"]["fp"] == 1


def test_image_only_comparison_defaults_fast_and_records_nonmetric_setup(tmp_path: Path) -> None:
    from test_replay import image_inputs

    tracks, video, zones = image_inputs(tmp_path / "image-input")
    truth = tmp_path / "truth.json"
    truth.write_text("[]")
    manifest = tmp_path / "image-manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                clips=[
                    dict(
                        name="clip",
                        tracks=str(tracks),
                        video=str(video),
                        zones=str(zones),
                        truth=str(truth),
                    )
                ]
            )
        )
    )
    result = compare(manifest, tmp_path / "image-compare")
    assert result["frames"] == 45 and list(result["totals"]) == ["fast"]
    clip = json.loads((tmp_path / "image-compare/clip.json").read_text())
    assert clip["setup"] == "image-zones" and clip["coordinate_space"] == "image-pixels"
    assert len(clip["events"]["fast"]) == 6
    data = json.loads(manifest.read_text())
    data["clips"][0]["calibration"] = str(zones)
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="no longer supported"):
        compare(manifest, tmp_path / "ambiguous")
