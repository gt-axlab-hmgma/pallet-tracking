from __future__ import annotations

from motion_helpers import environment
from test_passages import Field, config, row

from palletvision_motion.fast import FastPassageEngine


def test_feature_poor_coherent_pallet_can_still_cross() -> None:
    engine = FastPassageEngine(environment(), None, config())
    events = []
    for i in range(14):
        events += engine.update([row(-2 + 0.2 * i)], i / 15, Field("UNKNOWN"))
    assert len(events) == 1 and events[0]["event_type"] == "enter"
    assert engine.diagnostics["coherent_box_fallback_frames"] > 0


def test_strong_stationary_pixels_still_veto_moving_rectangle() -> None:
    engine = FastPassageEngine(environment(), None, config())
    for i in range(14):
        assert engine.update([row(-2 + 0.2 * i)], i / 15, Field("STATIONARY")) == []
    assert engine.diagnostics["coherent_box_fallback_frames"] == 0


def test_shape_change_rejects_occlusion_like_box_motion() -> None:
    engine = FastPassageEngine(environment(), None, config())
    for i in range(14):
        r = row(-2 + 0.2 * i)
        r["xyxy"][0] -= i * 4
        r["xyxy"][2] += i * 4
        assert engine.update([r], i / 15, Field("UNKNOWN")) == []
    assert engine.diagnostics["coherent_box_fallback_frames"] == 0
