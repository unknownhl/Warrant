#!/usr/bin/env python3
"""Validate freshly generated P1--P4 recall artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


CHANNELS = {
    "stmt_provenance": 1.0,
    "func_history": 1.0,
    "ident_pickaxe": 1.0,
    "file_history": 0.25,
}
TASK_FILES = {
    "task.json",
    "patch_hunks.json",
    "patch_profile.json",
    "candidate_retrieval_summary.json",
}
TASK_KEYS = {
    "task_id", "dataset", "manifest_index", "repo_name", "language", "fix_group"
}


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_checked(path: Path, problems: List[str]) -> Any:
    try:
        return _load(path)
    except Exception as exc:
        problems.append("{} is not valid JSON: {}".format(path, exc))
        return None


def validate(root: Path, expected: int) -> Dict[str, Any]:
    problems: List[str] = []
    manifest_path = root / "channels_manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "problems": ["missing channels_manifest.json"]}
    manifest = _load(manifest_path)
    entries = manifest.get("channels") or []
    observed_spec = {str(item.get("name")): float(item.get("weight")) for item in entries}
    if observed_spec != CHANNELS or len(entries) != len(CHANNELS):
        problems.append("channel specification mismatch: {}".format(observed_spec))

    per_channel = {}
    fix_sets = []
    shared_payloads: Dict[str, Dict[str, Any]] = {}
    candidate_union: Dict[str, set] = {}
    for channel in CHANNELS:
        channel_root = root / channel
        task_dirs = sorted(path for path in channel_root.iterdir() if path.is_dir()) if channel_root.is_dir() else []
        if len(task_dirs) != expected:
            problems.append("{} has {} tasks; expected {}".format(channel, len(task_dirs), expected))
        fixes = set()
        for task_dir in task_dirs:
            missing = sorted(name for name in TASK_FILES if not (task_dir / name).is_file())
            if missing:
                problems.append("{} missing {}".format(task_dir, ",".join(missing)))
                continue
            task = _load_checked(task_dir / "task.json", problems)
            hunks = _load_checked(task_dir / "patch_hunks.json", problems)
            profile = _load_checked(task_dir / "patch_profile.json", problems)
            summary = _load_checked(task_dir / "candidate_retrieval_summary.json", problems)
            if not isinstance(task, dict):
                problems.append("{} task.json is not an object".format(task_dir))
                continue
            if not isinstance(hunks, list):
                problems.append("{} patch_hunks.json is not an array".format(task_dir))
            if not isinstance(profile, dict):
                problems.append("{} patch_profile.json is not an object".format(task_dir))
            if not isinstance(summary, dict):
                problems.append("{} candidate summary is not an object".format(task_dir))
                continue
            task_id = str(task.get("task_id") or "")
            if task_id != task_dir.name:
                problems.append("{} task_id does not match its directory".format(task_dir))
            if set(task) != TASK_KEYS:
                problems.append("{} task.json has unexpected fields".format(task_dir))
            if isinstance(profile, dict) and str(profile.get("task_id") or "") != task_id:
                problems.append("{} patch profile task_id mismatch".format(task_dir))
            commits = ((task.get("fix_group") or {}).get("commits") or [])
            fix = str(commits[0] if commits else "")[:12]
            if not fix:
                problems.append("{} has no fix commit".format(task_dir))
            else:
                fixes.add(fix)
            serialized = json.dumps(
                {"task": task, "hunks": hunks, "profile": profile, "summary": summary},
                sort_keys=True,
            ).lower()
            for forbidden in ("ground_truth", "bug_commit_hash", "repo_path", "manifest_path"):
                if forbidden in serialized:
                    problems.append("{} contains forbidden field {}".format(task_dir, forbidden))
            candidates = summary.get("candidates")
            if not isinstance(candidates, list):
                problems.append("{} summary candidates is not an array".format(task_dir))
                candidates = []
            candidate_count = summary.get("candidate_count")
            if not isinstance(candidate_count, int) or candidate_count != len(candidates):
                problems.append("{} candidate_count mismatch".format(task_dir))
            identity = str((summary.get("policy") or {}).get("recall_identity") or "")
            if identity != channel:
                problems.append("{} summary identity is {!r}".format(task_dir, identity))
            commits_seen = set()
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    problems.append("{} has a non-object candidate".format(task_dir))
                    continue
                commit = str(candidate.get("commit") or "").lower()
                if len(commit) < 7:
                    problems.append("{} has a candidate without a usable commit".format(task_dir))
                if candidate.get("lanes") != [channel]:
                    problems.append("{} candidate lane mismatch".format(task_dir))
                if commit in commits_seen:
                    problems.append("{} has duplicate candidate {}".format(task_dir, commit))
                commits_seen.add(commit)
            candidate_union.setdefault(task_id, set()).update(commits_seen)
            shared = {"task": task, "hunks": hunks, "profile": profile}
            if task_id in shared_payloads and shared_payloads[task_id] != shared:
                problems.append("{} shared task inputs differ across channels".format(task_id))
            else:
                shared_payloads[task_id] = shared
        fix_sets.append(fixes)
        per_channel[channel] = len(task_dirs)
    if fix_sets and any(fixes != fix_sets[0] for fixes in fix_sets[1:]):
        problems.append("channel task coverage differs")
    for task_id, candidates in sorted(candidate_union.items()):
        if not candidates:
            problems.append("{} has no candidate in any retrieval channel".format(task_id))
    return {
        "ok": not problems,
        "root": root.name,
        "expected": expected,
        "channels": per_channel,
        "problems": problems,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=int)
    args = parser.parse_args(argv)
    result = validate(args.root.resolve(), args.expected)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["ok"]:
        print("ERROR: recall validation failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
