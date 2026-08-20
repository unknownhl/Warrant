"""Diff-extraction helpers used by the Warrant verification pipeline."""
from __future__ import annotations

import os
import re
import subprocess
from typing import List

_INDEX = re.compile(r"^index [0-9a-f]+\.\.[0-9a-f]+.*$", re.M)
_HUNK = re.compile(r"(^@@.*?(?=^@@|\Z))", re.M | re.S)
_MAX = int(os.environ.get("CAUSALWITNESS_DIFF_CAP", "8000") or 8000)


def _git(repo: str, args: List[str]) -> str:
    try:
        return subprocess.check_output(["git", "-C", repo] + args,
                                       stderr=subprocess.DEVNULL).decode("utf-8", "replace")
    except Exception:
        return ""


def _candidate_change(repo: str, commit: str, file: str, focus: List[str]) -> str:
    """The commit's own diff on `file` (message-free), focused on hunks that
    touch the vulnerable statements, capped in size."""
    raw = _git(repo, ["show", "--format=", "-U3", commit, "--", file])
    if not raw:
        return "(no change to this file)"
    raw = _INDEX.sub("", raw)
    hunks = _HUNK.findall(raw)
    focus_sigs = [re.sub(r"\s+", "", f) for f in focus if len(f.strip()) >= 6]

    def relevant(h: str) -> bool:
        hs = re.sub(r"\s+", "", h)
        return any(s in hs for s in focus_sigs)

    chosen = [h for h in hunks if relevant(h)] or hunks
    out, total = [], 0
    for h in chosen:
        out.append(h.strip())
        total += len(h)
        if total >= _MAX:
            break
    return ("\n".join(out))[:_MAX] or "(only context/unrelated changes)"


def _fix_delta(hunks: List[dict], file: str):
    """The fix's semantic delta on `file`: vulnerable (removed) and fixed
    (added) statements — leakage-free (code only)."""
    removed, added = [], []
    for h in hunks:
        if (h.get("file_path") or "") != file:
            continue
        removed += [str(l).strip() for l in (h.get("deleted_lines") or []) if len(str(l).strip()) >= 6]
        added += [str(l).strip() for l in (h.get("added_lines") or []) if len(str(l).strip()) >= 6]
    return removed[:24], added[:24]
