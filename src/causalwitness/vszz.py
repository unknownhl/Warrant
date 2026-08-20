from __future__ import annotations

import subprocess
from functools import lru_cache
from typing import Dict, List, Optional

from causalwitness import git_utils

_SRC = (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh")


def _git(repo: str, args: List[str]) -> str:
    try:
        return subprocess.check_output(["git", "-C", repo] + args,
                                       stderr=subprocess.DEVNULL).decode("utf-8", "replace")
    except Exception:
        return ""


@lru_cache(maxsize=8192)
def _commit_date(repo: str, h: str) -> int:
    out = _git(repo, ["show", "-s", "--format=%ct", h]).strip()
    try:
        return int(out)
    except ValueError:
        return 0


@lru_cache(maxsize=16384)
def blame_line(repo: str, rev: str, file: str, ln: int) -> Optional[str]:
    """Commit that last touched line `ln` in `file` at `rev`."""
    out = _git(repo, ["blame", "-l", "-L", f"{ln},{ln}", rev, "--", file])
    if not out:
        return None
    tok = out.split()
    return tok[0].lstrip("^") if tok else None


def _line_text(repo: str, rev: str, file: str, ln: int) -> str:
    content = git_utils.read_file_at_commit(repo, rev, file)
    if content is None:
        return ""
    lines = content.splitlines()
    return lines[ln - 1].strip() if 1 <= ln <= len(lines) else ""


@lru_cache(maxsize=16384)
def line_origin(repo: str, rev: str, file: str, ln: int) -> Optional[str]:
    """Oldest commit reached for line `ln` by at most 20 blame iterations."""
    text = _line_text(repo, rev, file, ln)
    if not text:
        return blame_line(repo, rev, file, ln)
    cur_rev, cur_file, cur_ln, last = rev, file, ln, None
    for _ in range(20):
        c = blame_line(repo, cur_rev, cur_file, cur_ln)
        if not c:
            return last
        last = c
        parent = c + "^"
        pfile = cur_file
        info = git_utils.resolve_source_path_at_commit_with_info(repo, parent, cur_file)
        if isinstance(info, dict) and info.get("path"):
            pfile = info["path"]
        content = git_utils.read_file_at_commit(repo, parent, pfile)
        if content is None:
            return c                              # line's file absent in parent -> c is origin
        cand = [(i + 1) for i, l in enumerate(content.splitlines()) if l.strip() == text]
        if not cand:
            return c                              # line absent in parent -> c introduced it
        cur_rev, cur_file = parent, pfile
        cur_ln = min(cand, key=lambda x: abs(x - cur_ln))   # follow nearest occurrence back
    return last


def vszz_candidates(repo: str, fix: str, hunks: List[dict]) -> Dict[str, List[str]]:
    """Collect V-SZZ origins and last-touch blames across deleted lines."""
    origins, lasts = [], []
    parent = fix + "^"
    for h in hunks:
        fp = h.get("file_path") or ""
        if not str(fp).endswith(_SRC):
            continue
        for ln in (h.get("deleted_line_numbers") or []):
            o = line_origin(repo, parent, fp, int(ln))
            b = blame_line(repo, parent, fp, int(ln))
            if o:
                origins.append(o)
            if b:
                lasts.append(b)
    return {"origins": origins, "lasts": lasts}


def vszz_pick(repo: str, cands: Dict[str, List[str]], rule: str = "origin_oldest") -> Optional[str]:
    origins = cands.get("origins") or []
    lasts = cands.get("lasts") or []
    if rule == "last_newest":
        pool = lasts
        return max(pool, key=lambda h: _commit_date(repo, h)) if pool else None
    if rule == "origin_newest":
        pool = origins
        return max(pool, key=lambda h: _commit_date(repo, h)) if pool else None
    pool = origins
    return min(pool, key=lambda h: _commit_date(repo, h)) if pool else None
