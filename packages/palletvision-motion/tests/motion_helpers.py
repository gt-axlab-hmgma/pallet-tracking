from palletvision_motion.geometry import ImageGeometry
from palletvision_zones.config import Zone


def geometry() -> ImageGeometry:
    return ImageGeometry(320, 240, [Zone("z", ((100, 0), (200, 0), (200, 240), (100, 240)))])
