from __future__ import annotations

import os
from typing import Dict, List, Optional

from .io_utils import read_json
from .repo_resolver import RepoResolutionError, resolve_repo_path
from .schemas import FixGroupTask, LLMSZZTask


DATASET_FIELDS = {
    "id",
    "cve",
    "repo_name",
    "fix_commit_hash",
    "bug_commit_hash",
    "language",
    "affected_version",
    "CWE",
}


def normalize_manifest(
    manifest_path: str,
    repo_root: Optional[str] = None,
    repo_map: Optional[Dict[str, str]] = None,
    limit: Optional[int] = None,
) -> List[LLMSZZTask]:
    raw = read_json(manifest_path)
    if not isinstance(raw, list):
        raise ValueError("Warrant dataset must be a JSON array")

    dataset = os.path.splitext(os.path.basename(manifest_path))[0] or "dataset"
    tasks: List[LLMSZZTask] = []
    for manifest_index, entry in enumerate(raw, start=1):
        if not isinstance(entry, dict):
            raise ValueError("dataset row {0} is not an object".format(manifest_index))
        if set(entry) != DATASET_FIELDS:
            raise ValueError("dataset row {0} does not match the published schema".format(manifest_index))

        sample_id = str(entry.get("id") or "").strip()
        repo_name = str(entry.get("repo_name") or "").strip()
        fix_commit = str(entry.get("fix_commit_hash") or "").strip()
        language = _string_list(entry.get("language"))
        if not sample_id or not repo_name or len(fix_commit) < 12 or not language:
            raise ValueError("dataset row {0} lacks a runtime input".format(manifest_index))

        task_id = "{0}_{1}_{2}".format(
            _safe(dataset), _safe(sample_id), _safe(fix_commit[:12])
        )
        try:
            repo_path = resolve_repo_path(
                repo_name,
                repo_root=repo_root,
                repo_map=repo_map,
                expected_commit=fix_commit,
            )
        except RepoResolutionError:
            repo_path = ""
        tasks.append(
            LLMSZZTask(
                task_id=task_id,
                dataset=dataset,
                manifest_index=manifest_index,
                repo_name=repo_name,
                repo_path=repo_path,
                language=language,
                fix_group=FixGroupTask(group_id=0, commits=[fix_commit]),
            )
        )
        if limit is not None and len(tasks) >= limit:
            break
    return tasks

def _string_list(value: object) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    return [text] if text else []


def _safe(value: object) -> str:
    text = str(value or "").strip()
    out = [ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in text]
    return "".join(out).strip("_") or "item"
