"""Small JSON/file helpers."""

from __future__ import annotations

import json
import os
from typing import Any

from .schemas import to_jsonable


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, data: Any) -> None:
    """Atomic write (temp file + rename): live readers of partial metrics
    never observe a half-written JSON document."""

    parent = os.path.dirname(path)
    if parent:
        ensure_dir(parent)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp_path, path)
