"""Shared data structures for the Warrant runtime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Dict, List, Optional


@dataclass
class FixGroupTask:
    group_id: int
    commits: List[str]


@dataclass
class LLMSZZTask:
    task_id: str
    dataset: str
    manifest_index: int
    repo_name: str
    repo_path: str
    language: List[str]
    fix_group: FixGroupTask


@dataclass
class FixInstance:
    task_id: str
    group_id: int
    repo_path: str
    commits: List[str]
    base_commit: str
    patched_commit: str
    patch_text: str
    changed_files: List[str]
    linear: bool = True


@dataclass
class PatchHunk:
    file_path: str
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    function: Optional[str]
    added_lines: List[str] = field(default_factory=list)
    deleted_lines: List[str] = field(default_factory=list)
    context_lines: List[str] = field(default_factory=list)
    added_line_numbers: List[int] = field(default_factory=list)
    deleted_line_numbers: List[int] = field(default_factory=list)
    context_line_numbers: List[int] = field(default_factory=list)


@dataclass
class PatchProfile:
    task_id: str
    group_id: int
    added_lines: int
    deleted_lines: int
    files: List[str] = field(default_factory=list)
    functions: List[str] = field(default_factory=list)
    change_type: str = "unknown"
    scope: str = "unknown"


def to_jsonable(obj: Any) -> Any:
    """Convert dataclasses/enums/sets recursively into JSON-safe objects."""
    if isinstance(obj, Enum):
        return obj.value
    if is_dataclass(obj):
        return to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, set):
        return sorted(to_jsonable(v) for v in obj)
    return obj
