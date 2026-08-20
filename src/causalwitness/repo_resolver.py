"""Resolve manifest repository names to local Git repositories."""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from typing import Dict, Iterable, List, Optional


class RepoResolutionError(ValueError):
    pass


@lru_cache(maxsize=16384)
def is_git_repo(path: str) -> bool:
    if not path:
        return False
    try:
        proc = subprocess.run(
            ["git", "-C", path, "rev-parse", "--is-inside-work-tree"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=False,
        )
    except OSError:
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def resolve_repo_path(
    repo_name: str,
    repo_root: Optional[str] = None,
    repo_map: Optional[Dict[str, str]] = None,
    expected_commit: Optional[str] = None,
) -> str:
    direct_candidates: List[str] = []
    if repo_map and repo_name in repo_map:
        direct_candidates.append(repo_map[repo_name])
    if repo_root:
        direct_candidates.extend(_direct_repo_candidates(repo_root, repo_name))

    valid = []
    for candidate in _dedupe_paths(direct_candidates):
        if is_git_repo(candidate):
            valid.append(os.path.abspath(candidate))
    if expected_commit:
        for candidate in valid:
            if commit_exists(candidate, expected_commit):
                return candidate
    if valid and not expected_commit:
        return valid[0]

    alternate_candidates: List[str] = []
    if repo_root:
        alternate_candidates.extend(_alternate_repo_candidates(repo_root, repo_name))
    alternate_valid = []
    for candidate in _dedupe_paths(alternate_candidates):
        if is_git_repo(candidate):
            alternate_valid.append(os.path.abspath(candidate))
    if expected_commit:
        for candidate in alternate_valid:
            if commit_exists(candidate, expected_commit):
                return candidate
    if valid:
        return valid[0]
    if alternate_valid:
        return alternate_valid[0]

    candidates = _dedupe_paths(direct_candidates + alternate_candidates)
    tried = ", ".join(candidates) if candidates else "<none>"
    raise RepoResolutionError(
        "Cannot resolve repo path for {0}; tried: {1}".format(repo_name, tried)
    )


@lru_cache(maxsize=65536)
def commit_exists(repo_path: str, commit: str) -> bool:
    if not repo_path or not commit:
        return False
    try:
        proc = subprocess.run(
            ["git", "-C", repo_path, "rev-parse", "--verify", str(commit) + "^{commit}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            check=False,
        )
    except OSError:
        return False
    return proc.returncode == 0


def _direct_repo_candidates(repo_root: str, repo_name: str) -> List[str]:
    repo_name = str(repo_name or "").strip()
    owner = ""
    name = repo_name
    if "/" in repo_name:
        owner, name = repo_name.split("/", 1)
    lower_repo = repo_name.lower()
    lower_name = name.lower()
    out = [
        os.path.join(repo_root, repo_name),
        os.path.join(repo_root, lower_repo),
        os.path.join(repo_root, name),
        os.path.join(repo_root, lower_name),
    ]
    if owner:
        out.extend(
            [
                os.path.join(repo_root, owner, name),
                os.path.join(repo_root, owner.lower(), name),
                os.path.join(repo_root, owner, lower_name),
                os.path.join(repo_root, owner.lower(), lower_name),
            ]
        )
    return _dedupe_paths(out)


def _alternate_repo_candidates(repo_root: str, repo_name: str) -> List[str]:
    repo_name = str(repo_name or "").strip()
    name = repo_name.split("/", 1)[1] if "/" in repo_name else repo_name
    return _same_basename_candidates(os.path.abspath(repo_root), name)


@lru_cache(maxsize=4096)
def _same_basename_candidates(repo_root: str, basename: str) -> List[str]:
    out = []
    try:
        entries = list(os.scandir(repo_root))
    except OSError:
        return out
    for entry in entries:
        if not entry.is_dir(follow_symlinks=False):
            continue
        if entry.name.lower() == basename.lower():
            out.append(entry.path)
        nested = os.path.join(entry.path, basename)
        out.append(nested)
        lower_nested = os.path.join(entry.path, basename.lower())
        if lower_nested != nested:
            out.append(lower_nested)
    return out


def _dedupe_paths(paths: Iterable[str]) -> List[str]:
    out = []
    seen = set()
    for path in paths:
        if not path:
            continue
        abs_path = os.path.abspath(path)
        if abs_path in seen:
            continue
        seen.add(abs_path)
        out.append(abs_path)
    return out
