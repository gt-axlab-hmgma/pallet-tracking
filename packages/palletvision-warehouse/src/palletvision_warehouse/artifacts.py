"""Small JSON records and input hashes; datasets and weights remain external."""

import hashlib
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fingerprint(paths: list[Path]) -> dict[str, str]:
    return {str(path.resolve()): sha256(path) for path in paths}


def verify_inputs(expected: dict[str, str]) -> None:
    for path, digest in expected.items():
        if sha256(Path(path)) != digest:
            raise ValueError(f"Input changed during the run: {path}")
