"""Local zone persistence for one running camera process, without a database."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import yaml

from palletvision_zones.config import ZoneConfig, config_to_dict, load_config


class FileConfigStore:
    """Portable latest YAML plus immutable version snapshots for log review.

    The demo's state lock serializes saves. Do not share one zone file between
    running camera processes; use Postgres when concurrent writers are needed.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._stored: ZoneConfig | None = None

    def load_latest(self, camera_id: str) -> tuple[ZoneConfig | None, str | None]:
        if not self.path.exists():
            return None, None
        try:
            config = load_config(self.path)
            if config.camera_id != camera_id:
                raise ValueError("Zone file belongs to a different camera_id")
            self._stored = config
            return config, None
        except Exception as error:
            return None, f"{type(error).__name__}: {error}"

    def latest_version(self, camera_id: str) -> int:
        config, _ = self.load_latest(camera_id)
        return config.version if config else 0

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, prefix=".zones-", delete=False
            ) as handle:
                pending = Path(handle.name)
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            pending.replace(path)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)

    def ensure(self, config: ZoneConfig) -> str | None:
        if self._stored == config:
            return None
        previous, error = self.load_latest(config.camera_id)
        if error:
            return error  # Never overwrite a corrupt or unrelated existing file.
        if previous is not None:
            if previous == config:
                return None
            if previous.version >= config.version:
                return "Zone file already contains this version or a newer one"
        try:
            history = self.path.with_name(self.path.name + ".versions")
            version = history / f"{config.version:08d}.yaml"
            if version.exists() and load_config(version) != config:
                raise ValueError("A different zone configuration already uses this version")
            text = yaml.safe_dump(config_to_dict(config), sort_keys=False)
            if not version.exists():
                self._atomic_write(version, text)
            self._atomic_write(self.path, text)
            self._stored = config
            return None
        except Exception as failure:
            return f"{type(failure).__name__}: {failure}"

    def close(self) -> None:
        self._stored = None
