"""Language-neutral physical trajectories, with identity-free expected passages."""

import json
from pathlib import Path

import pytest

from palletvision_motion.engine import ZoneEngine
from palletvision_zones.config import config_from_dict
from palletvision_zones.types import Track

CASES = sorted((Path(__file__).parent / "golden").glob("*.json"))


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_canonical_zone_engine_passages(path: Path) -> None:
    case = json.loads(path.read_text())
    zones = config_from_dict(
        dict(camera_id="golden", image_size=[400, 120], zones=case["zones"])
    ).zones
    engine = ZoneEngine(zones, (400, 120), class_names=("A", "B", "C"))
    events = []
    for frame in case["frames"]:
        engine.update(
            [Track(t["track_id"], t["object_type"], tuple(t["box"])) for t in frame["tracks"]],
            frame["seconds"],
        )
        events.extend(engine.last_events)
    assert len(events) == len(case["expected"])
    for direction, zone, kind, seconds in case["expected"]:
        matches = [
            e
            for e in events
            if e["event_type"] == direction
            and e["zone_id"] == zone
            and e["object_type"] == kind
            and abs(e["time_seconds"] - seconds) <= 0.25
        ]
        assert len(matches) == 1, (case["description"], direction, zone, kind, events)
