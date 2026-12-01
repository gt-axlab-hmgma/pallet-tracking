"""Shared tracked-box and zone-transition contracts, independent of the event engine."""

from dataclasses import dataclass
from typing import Literal

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Track:
    track_id: int
    object_type: str
    box: Box  # xyxy in image pixels


@dataclass(frozen=True)
class Transition:
    event_type: Literal["enter", "exit"]
    zone_id: str
    track_id: int
    object_type: str
