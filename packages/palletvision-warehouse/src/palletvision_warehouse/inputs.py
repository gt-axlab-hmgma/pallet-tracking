"""Load source-image dimensions and drawn zones, without camera calibration."""

from pathlib import Path

from palletvision_motion.geometry import ImageGeometry
from palletvision_zones.config import load_config


def load_geometry(zones: Path) -> ImageGeometry:
    config = load_config(zones)
    return ImageGeometry(*config.image_size, config.zones)
