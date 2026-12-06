from pathlib import Path

import numpy as np
import pytest

from palletvision_demo.cli import main
from palletvision_demo.file_zones import FileConfigStore
from palletvision_demo.live.state import DemoState
from palletvision_demo.settings import Settings
from palletvision_zones.config import Zone, ZoneConfig, load_config
from palletvision_zones.types import Track


def config(version: int = 2, camera: str = "cam01") -> ZoneConfig:
    return ZoneConfig(
        camera, (320, 240), (Zone("z", ((10, 10), (200, 10), (200, 200))),), version=version
    )


def test_local_zones_restore_after_restart_without_postgres(tmp_path: Path) -> None:
    path = tmp_path / "zones.yaml"
    settings = Settings(zone_file=path, jsonl_path=tmp_path / "events.jsonl")
    first = DemoState(settings)
    first.set_reference(np.zeros((240, 320, 3), np.uint8))
    result = first.replace_zones([dict(id="z", polygon=[[10, 10], [200, 10], [200, 200]])])
    assert result.config_error is None and result.events == []
    again = DemoState(settings)
    assert [z.id for z in again.config.zones] == ["z"]
    assert again.config.image_size == (320, 240)
    assert load_config(path).version == 2
    assert (tmp_path / "zones.yaml.versions/00000002.yaml").exists()
    assert not any("memory" in w for w in again.warnings)
    again.set_reference(np.zeros((240, 320, 3), np.uint8))
    assert again.engine.session.geometry.width == 320
    events = []
    for i in range(25):
        x = i * 6
        events += again.apply_tracks(
            [Track(1, "pallet_unknown", (x - 5, 30, x + 5, 50))], [], seconds=i / 15
        ).events
    assert len(events) == 1 and events[0]["event_type"] == "enter"


def test_versions_are_preserved_and_existing_data_is_not_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "zones.yaml"
    store = FileConfigStore(path)
    assert store.ensure(config()) is None
    assert store.ensure(config(3)) is None
    assert load_config(tmp_path / "zones.yaml.versions/00000002.yaml").version == 2
    assert store.ensure(config()) is not None
    assert load_config(path).version == 3
    path.write_text("corrupt: [")
    assert FileConfigStore(path).ensure(config(4)) is not None
    assert path.read_text() == "corrupt: ["


def test_zone_file_for_another_camera_is_not_loaded_or_overwritten(tmp_path: Path) -> None:
    path = tmp_path / "zones.yaml"
    assert FileConfigStore(path).ensure(config(camera="other")) is None
    store = FileConfigStore(path)
    assert store.load_latest("cam01")[1] is not None
    assert store.ensure(config()) is not None
    assert load_config(path).camera_id == "other"


def test_cli_defaults_to_local_zone_saving_without_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[Settings] = []
    monkeypatch.setattr("palletvision_demo.cli.create_app", lambda s: captured.append(s))
    monkeypatch.setattr("palletvision_demo.cli.uvicorn.run", lambda *a, **kw: None)
    main(["--camera-id", "../camera"])
    assert not hasattr(captured[0], "calibration")
    assert captured[0].zone_file == Path("runs/demo/zones/..%2Fcamera.yaml")
    assert captured[0].sink == "jsonl"


def test_cli_keeps_database_storage_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Settings] = []
    monkeypatch.setattr("palletvision_demo.cli.create_app", lambda s: captured.append(s))
    monkeypatch.setattr("palletvision_demo.cli.uvicorn.run", lambda *a, **kw: None)
    main(["--sink", "postgres"])
    assert captured[0].zone_file is None
    with pytest.raises(SystemExit):
        main(["--sink", "postgres", "--zones", "zones.yaml"])


def test_cli_rejects_removed_calibration_option() -> None:
    with pytest.raises(SystemExit) as error:
        main(["--calibration", "camera.json"])
    assert error.value.code == 2
