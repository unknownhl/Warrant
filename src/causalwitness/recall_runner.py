from __future__ import annotations

import argparse
import json
import os
import re as _re_mod
import subprocess
import sys
from multiprocessing import Pool
from typing import Dict, List, Optional

from causalwitness import cra
from causalwitness.fix_group_builder import build_fix_instance, validate_fix_commits_exist
from causalwitness.io_utils import ensure_dir, write_json
from causalwitness.manifest_loader import normalize_manifest
from causalwitness.metrics import build_patch_profile
from causalwitness.patch_parser import parse_patch_hunks
from causalwitness.provenance_net import build_provenance_net, provenance_candidates_to_origins
from causalwitness.schemas import to_jsonable

ARGS = None
CHANNEL_SPEC = (
    {"name": "stmt_provenance", "paradigm": "P1-statement",
     "mechanism": "blame/copy-blame/line-map over the fix's own statements", "weight": 1.0},
    {"name": "func_history", "paradigm": "P2-function",
     "mechanism": "git log -L history over up to eight patched functions", "weight": 1.0},
    {"name": "ident_pickaxe", "paradigm": "P3-identifier",
     "mechanism": "git log -S over up to eight sink identifiers and four source files", "weight": 1.0},
    {"name": "file_history", "paradigm": "P4-file",
     "mechanism": "--follow history (100k commits/file) of up to six source files", "weight": 0.25},
)
CHANNELS = tuple(c["name"] for c in CHANNEL_SPEC)


def _git(repo: str, args: List[str], timeout: int = 60) -> str:
    try:
        return subprocess.check_output(["git", "-C", repo] + args,
                                       stderr=subprocess.DEVNULL, timeout=timeout).decode("utf-8", "replace")
    except Exception:
        return ""


def _log_commits(repo: str, args: List[str], cap: int) -> List[Dict[str, object]]:
    out = []
    raw = _git(repo, ["log", "--format=%H %ct", "-n", str(cap)] + args)
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out.append({"commit": parts[0], "date": int(parts[1])})
    return out


def channel_file_history(repo: str, fix: str, files: List[str]) -> List[Dict[str, object]]:
    """P4 rename-following history (up to 100,000 commits per
    file) for up to six sorted changed source files, fused at low RRF weight so
    its recency-biased head cannot displace precise channels."""
    seen: Dict[str, Dict[str, object]] = {}
    out: List[Dict[str, object]] = []
    for fp in files[:6]:
        for c in _log_commits(repo, ["--follow", fix + "^", "--", fp], 100000):
            if c["commit"] not in seen:
                seen[c["commit"]] = c
                out.append(c)
    return out


def channel_pickaxe(repo: str, fix: str, files: List[str], hunks: List[dict],
                    max_tokens: int = 8, per_token: int = 40) -> List[Dict[str, object]]:
    """P3 identifier birth/use: `git log -S` over the fix's
    sink identifiers, scoped to up to four sorted changed source files
    (unscoped pickaxe over large histories is prohibitively slow)."""
    if not files:
        return []
    removed = [str(l) for h in hunks for l in (h.get("deleted_lines") or [])]
    added = [str(l) for h in hunks for l in (h.get("added_lines") or [])]
    ctx = [str(l) for h in hunks for l in (h.get("context_lines") or [])]
    tokens = cra._sink_tokens(removed + added + ctx, cap=max_tokens)
    seen: Dict[str, Dict[str, object]] = {}
    out: List[Dict[str, object]] = []
    for tok in tokens:
        for fp in files[:4]:
            for c in _log_commits(
                repo, ["-S", tok, "-n", str(per_token), fix + "^", "--", fp], per_token
            ):
                if c["commit"] not in seen:
                    seen[c["commit"]] = c
                    out.append(c)
    return out


_FUNC_RE = _re_mod.compile(r'\w+\s+\*?\s*(\w+)\s*\(')


def channel_func_history(repo: str, fix: str, cap_funcs: int = 8) -> List[Dict[str, object]]:
    """P2 in-function evolution: unbounded `git log -L
    :func:file` over up to eight functions named in the fix's hunk headers.
    The -L engine tracks the function region across line rewrites."""
    raw = _git(repo, ["show", "--format=", "-U0", fix], timeout=120)
    pairs, cur = [], None
    for ln in raw.splitlines():
        if ln.startswith("diff --git"):
            parts = ln.split(" b/")
            cur = parts[1].strip() if len(parts) > 1 else None
        elif ln.startswith("@@") and cur and cur.endswith((".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh")):
            ctx = _re_mod.sub(r'^@@[^@]*@@\s*', '', ln).strip()
            m = _FUNC_RE.search(ctx)
            if m and (cur, m.group(1)) not in pairs:
                pairs.append((cur, m.group(1)))
    seen: Dict[str, Dict[str, object]] = {}
    out: List[Dict[str, object]] = []
    for fp, func in pairs[:cap_funcs]:
        raw = _git(
            repo, ["log", "--format=commit %H %ct", fix + "^", "-L", f":{func}:{fp}"],
            timeout=240,
        )
        for ln in raw.splitlines():
            if ln.startswith("commit "):
                parts = ln.split()
                if len(parts) >= 2 and parts[1] not in seen:
                    c = {"commit": parts[1], "date": int(parts[2]) if len(parts) > 2 else 0}
                    seen[parts[1]] = c
                    out.append(c)
    return out


def _summary(cands: List[Dict[str, object]], lane: str) -> Dict[str, object]:
    return {
        "candidates": [{"commit": c["commit"], "date": c.get("date"), "lanes": [lane]}
                       for c in cands],
        "candidate_count": len(cands),
        "policy": {"recall_identity": lane},
    }


def _task_artifact(task) -> Dict[str, object]:
    return {
        "task_id": task.task_id,
        "dataset": task.dataset,
        "manifest_index": task.manifest_index,
        "repo_name": task.repo_name,
        "language": list(task.language),
        "fix_group": {"group_id": task.fix_group.group_id, "commits": list(task.fix_group.commits)},
    }


def work(task):
    tid = task.task_id
    try:
        if not task.repo_path:
            raise RuntimeError("repo path unresolved")
        validate_fix_commits_exist(task.repo_path, [task.fix_group])
        fix_instance = build_fix_instance(task.repo_path, tid, task.fix_group)
        hunks = parse_patch_hunks(fix_instance.patch_text)
        profile = build_patch_profile(fix_instance, hunks)
        hunks_json = to_jsonable(hunks)
        profile_json = to_jsonable(profile)
        task_json = _task_artifact(task)
        fix = task.fix_group.commits[0]
        repo = task.repo_path
        file = cra.pick_source_file(hunks_json, profile_json if isinstance(profile_json, dict) else {})
        route = "add_only_walk" if str(getattr(profile, "change_type", "")).lower() == "add_only" else "reliable_delete"

        per_channel: Dict[str, List[Dict[str, object]]] = {}
        for seed_only, name in [(True, "stmt_provenance")]:
            try:
                net = build_provenance_net(repo, fix_instance, top_k=ARGS.topk,
                                           seed_only=seed_only, recall_route=route,
                                           change_type=str(getattr(profile, "change_type", "unknown")))
                cands = provenance_candidates_to_origins(net)
                per_channel[name] = [{"commit": c.commit, "date": getattr(c, "date", None)} for c in cands]
            except Exception:
                per_channel[name] = []
        src_files = sorted({str(h.get("file_path")) for h in hunks_json
                            if str(h.get("file_path", "")).endswith((".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"))})
        per_channel["file_history"] = channel_file_history(repo, fix, src_files)
        per_channel["ident_pickaxe"] = channel_pickaxe(repo, fix, src_files, hunks_json)
        per_channel["func_history"] = channel_func_history(repo, fix)

        for name in per_channel:
            tdir = os.path.join(ARGS.out, name, tid)
            ensure_dir(tdir)
            write_json(os.path.join(tdir, "task.json"), task_json)
            write_json(os.path.join(tdir, "patch_hunks.json"), hunks_json)
            write_json(os.path.join(tdir, "patch_profile.json"), profile_json)
            write_json(os.path.join(tdir, "candidate_retrieval_summary.json"),
                       _summary(per_channel.get(name) or [], name))
        return {"task": tid, "sizes": {k: len(v) for k, v in per_channel.items()}}
    except Exception as exc:
        return {"task": tid, "err": str(exc)[:200]}


def main(argv=None):
    global ARGS
    ap = argparse.ArgumentParser(description="CRA stage-1 candidate generation (from scratch)")
    ap.add_argument("--dataset", default="datasets/Security_LINUX400.json")
    ap.add_argument("--repo-root", default="repositories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--topk", type=int, default=24, help="provenance pool size per channel")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ARGS = ap.parse_args(argv)
    tasks = normalize_manifest(ARGS.dataset, repo_root=ARGS.repo_root,
                               limit=ARGS.limit or None)
    spec = list(CHANNEL_SPEC)
    for entry in spec:
        ensure_dir(os.path.join(ARGS.out, entry["name"]))
    write_json(os.path.join(ARGS.out, "channels_manifest.json"),
               {"channels": [{k: e[k] for k in ("name", "paradigm", "mechanism", "weight")}
                             for e in spec]})
    print(f"tasks={len(tasks)} channels={[e['name'] for e in spec]} out={ARGS.out}", flush=True)
    errs = 0
    with Pool(ARGS.workers) as p:
        for i, r in enumerate(p.imap_unordered(work, tasks), 1):
            if r.get("err"):
                errs += 1
                print(f"ERR {r['task']}: {r['err']}", flush=True)
            if i % 25 == 0:
                print(f"progress {i}/{len(tasks)} errors={errs}", flush=True)
    print(f"done: {len(tasks)} tasks, {errs} errors", flush=True)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
