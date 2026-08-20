"""Core verification and arbitration operations for Warrant."""

from __future__ import annotations

import collections
import json
import os
import re
import subprocess
import time
from typing import Dict, List, Optional, Tuple

from causalwitness.lve.llm_client import LLMUnavailable, ask_json
from causalwitness.tiebreak_llm import _candidate_change, _fix_delta


def _usage_of(resp: Dict[str, object], calls: int = 1) -> Dict[str, int]:
    stats = (resp or {}).get("_lve_llm_request") or {}
    usage = stats.get("provider_usage") or {}
    return {
        "calls": calls,
        "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        "cached_tokens": int(usage.get("cached_tokens") or 0),
    }


def _add_usage(acc: Dict[str, int], add: Dict[str, int]) -> Dict[str, int]:
    for key in ("calls", "prompt_tokens", "completion_tokens", "cached_tokens"):
        acc[key] = int(acc.get(key, 0)) + int((add or {}).get(key, 0))
    return acc


def _zero_usage(calls: int = 0) -> Dict[str, int]:
    return {"calls": calls, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}


_SRC_EXT = (".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh")


def pick_source_file(hunks: List[dict], profile: dict) -> Optional[str]:
    weight: Dict[str, int] = {}
    for hunk in hunks:
        path = hunk.get("file_path") or ""
        weight[path] = weight.get(path, 0) + len(hunk.get("deleted_line_numbers") or []) \
            + len(hunk.get("added_line_numbers") or [])
    source_files = [path for path in weight if str(path).endswith(_SRC_EXT)]
    if source_files:
        return max(source_files, key=lambda path: weight[path])
    files = profile.get("files") or []
    return files[0] if files else None


def collect_task_dirs(recall_root: str) -> Dict[str, str]:
    """Map each fix prefix to its generated recall task directory."""

    directories: Dict[str, str] = {}
    for name in sorted(os.listdir(recall_root)):
        task_dir = os.path.join(recall_root, name)
        if not os.path.isdir(task_dir) or not os.path.isfile(os.path.join(task_dir, "patch_hunks.json")):
            continue
        try:
            with open(os.path.join(task_dir, "task.json"), "r", encoding="utf-8") as handle:
                task = json.load(handle)
            fix = str(task["fix_group"]["commits"][0])[:12]
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            continue
        if fix:
            directories[fix] = task_dir
    return directories


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")
_C_NOISE = {
    "return", "static", "const", "struct", "unsigned", "signed", "void", "char",
    "long", "int", "bool", "true", "false", "NULL", "sizeof", "else", "break",
    "continue", "goto", "while", "switch", "case", "default", "inline",
}


def _sink_tokens(lines: List[str], cap: int = 12) -> List[str]:
    counts: Dict[str, int] = collections.Counter()
    for line in lines:
        for token in _IDENT.findall(str(line)):
            if token not in _C_NOISE:
                counts[token] += 1
    return [token for token, _ in counts.most_common(cap)]


def _whole_commit_diff(repo: str, commit: str, tokens: List[str], cap: int = 0) -> str:
    if not cap:
        from causalwitness.tiebreak_llm import _MAX as cap
    try:
        raw = subprocess.check_output(
            ["git", "-C", repo, "show", "--format=", "-U3", commit],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", "replace")
    except Exception:
        return "(diff unavailable)"
    parts = re.split(r"(?m)^diff --git ", raw)
    hunks = ["diff --git " + part for part in parts if part.strip()]
    hunks.sort(key=lambda hunk: -sum(1 for token in tokens if token in hunk))
    selected: List[str] = []
    total = 0
    for hunk in hunks:
        selected.append(hunk.strip())
        total += len(hunk)
        if total >= cap:
            break
    return ("\n".join(selected))[:cap] or "(empty diff)"


_TRAILER = re.compile(
    r"(?im)^\s*(fixes|link|cc|closes|bug|references|reported(-and-tested)?-by|"
    r"reviewed-by|signed-off-by|tested-by|acked-by|suggested-by|co-developed-by|"
    r"upstream|commit)\b.*$"
)
_HASHREF = re.compile(r"\b[0-9a-f]{7,40}\b")
_CVEREF = re.compile(r"CVE-\d{4}-\d+", re.I)


def sanitized_message(repo: str, commit: str, cap: int = 900) -> str:
    """Return a commit message with direct identifiers and trailers removed."""

    try:
        raw = subprocess.check_output(
            ["git", "-C", repo, "log", "-1", "--format=%B", commit],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", "replace")
    except Exception:
        return ""
    raw = _TRAILER.sub("", raw)
    raw = _HASHREF.sub("[ref]", raw)
    raw = _CVEREF.sub("[cve]", raw)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()[:cap]


VERIFY_SYSTEM = (
    "You verify whether a specific commit INTRODUCED a vulnerability. Reason in two steps. "
    "STEP 1 — from the security fix's diff (shown with surrounding context lines), identify "
    "the weakness: the vulnerable statements it removes, or, when it only ADDS checks/guards, "
    "the guarded operation right around the added lines (the sink) and the condition that was "
    "previously unchecked. STEP 2 — decide whether the candidate commit's own change CREATED "
    "that vulnerable condition: it wrote the flawed statement, added the mishandled logic, "
    "created or extended the code path that reaches the sink without the guard, or added the "
    "file/feature/function that contains the unguarded sink. Adding the whole file or feature "
    "that contains the flaw IS introduction. Only edits that touch already-vulnerable code "
    "without changing its behavior (renames, moves, reformatting, refactoring) are NOT "
    "introduction. Commit messages are provided with identifiers/tags removed; use them to "
    "understand intent, but ground your verdict in the code. Respond with strict JSON: "
    '{"introduced": true|false, "confidence": <0..1>, "evidence": "<one concise line citing '
    'the decisive statement(s)>"}.'
)


def verify_candidate_v3(
    repo: str,
    fix: str,
    hunks: List[dict],
    file: str,
    candidate: str,
    retries: int = 2,
) -> Dict[str, object]:
    removed, added = _fix_delta(hunks, file)
    file_hunks = [hunk for hunk in hunks if (hunk.get("file_path") or "") == file]
    context = [line for hunk in file_hunks for line in (hunk.get("context_lines") or [])]
    focus = removed or context
    tokens = _sink_tokens(removed + added + context)
    candidate_change = _candidate_change(repo, candidate, file, focus)
    if candidate_change.startswith("(no change") or candidate_change.startswith("(only context"):
        candidate_change = _whole_commit_diff(repo, candidate, tokens)
    payload = {
        "security_fix_message_sanitized": sanitized_message(repo, fix),
        "security_fix_diff_with_context": _candidate_change(repo, fix, file, added or removed),
        "fix_removed_vulnerable_statements": removed[:20],
        "fix_added_corrected_statements": added[:20],
        "candidate_commit_message_sanitized": sanitized_message(repo, candidate),
        "candidate_commit_own_change": candidate_change,
        "answer_format": {"introduced": "bool", "confidence": "0..1", "evidence": "one line"},
    }
    last_error = ""
    for attempt in range(retries):
        try:
            response = ask_json(payload, VERIFY_SYSTEM)
            introduced = bool(response.get("introduced"))
            try:
                confidence = max(0.0, min(1.0, float(response.get("confidence") or 0.0)))
            except (TypeError, ValueError):
                confidence = 0.0
            return {
                "introduced": introduced,
                "confidence": confidence,
                "evidence": str(response.get("evidence") or "")[:300],
                "score": confidence if introduced else 0.0,
                "usage": _usage_of(response, calls=attempt + 1),
            }
        except LLMUnavailable as exc:
            last_error = str(exc)[:200]
            time.sleep(2 * (attempt + 1))
    return {
        "introduced": False,
        "confidence": 0.0,
        "evidence": "",
        "score": 0.0,
        "error": last_error,
        "usage": _zero_usage(calls=retries),
    }


DUEL_SYSTEM = (
    "Two commits, A and B, both changed code related to a vulnerability that a security "
    "fix later repaired. Exactly one question: which commit INTRODUCED the vulnerability — "
    "created the flawed statement, the mishandled logic, or the unguarded path the fix now "
    "repairs? The other commit may have merely modified, extended, moved, or built upon "
    "code that was already vulnerable, or be unrelated. A commit whose change only touches "
    "already-flawed code without creating the flaw is NOT the introducer. Use each commit's "
    "message (identifiers removed) for intent, but ground the verdict in the code. Respond "
    'with strict JSON: {"winner": "A" | "B", "reason": "<one concise sentence citing the '
    'decisive statement>"}.'
)


def _duel_side(repo: str, hunks: List[dict], file: str, candidate: str, evidence: str) -> Dict[str, object]:
    removed, added = _fix_delta(hunks, file)
    file_hunks = [hunk for hunk in hunks if (hunk.get("file_path") or "") == file]
    context = [line for hunk in file_hunks for line in (hunk.get("context_lines") or [])]
    focus = removed or context
    change = _candidate_change(repo, candidate, file, focus)
    if change.startswith("(no change") or change.startswith("(only context"):
        change = _whole_commit_diff(repo, candidate, _sink_tokens(removed + added + context))
    return {
        "message_sanitized": sanitized_message(repo, candidate, cap=500),
        "own_change": change,
        "verifier_evidence": (evidence or "")[:250],
    }


def _duel_once(
    repo: str,
    fix: str,
    hunks: List[dict],
    file: str,
    first: Dict[str, object],
    second: Dict[str, object],
) -> Tuple[Optional[str], Dict[str, int]]:
    removed, added = _fix_delta(hunks, file)
    payload = {
        "security_fix_message_sanitized": sanitized_message(repo, fix),
        "security_fix_diff_with_context": _candidate_change(repo, fix, file, added or removed),
        "commit_A": first["side"],
        "commit_B": second["side"],
        "answer_format": {"winner": "A or B", "reason": "one sentence"},
    }
    try:
        response = ask_json(payload, DUEL_SYSTEM)
    except LLMUnavailable:
        return None, _zero_usage(calls=1)
    usage = _usage_of(response, calls=1)
    winner = str(response.get("winner", "")).strip().upper()[:1]
    if winner == "A":
        return str(first["commit"]), usage
    if winner == "B":
        return str(second["commit"]), usage
    return None, usage


def duel(
    repo: str,
    fix: str,
    hunks: List[dict],
    file: str,
    candidate_a: str,
    candidate_b: str,
    evidence_a: str = "",
    evidence_b: str = "",
) -> Dict[str, object]:
    first = {"commit": candidate_a, "side": _duel_side(repo, hunks, file, candidate_a, evidence_a)}
    second = {"commit": candidate_b, "side": _duel_side(repo, hunks, file, candidate_b, evidence_b)}
    round_one, usage_one = _duel_once(repo, fix, hunks, file, first, second)
    round_two, usage_two = _duel_once(repo, fix, hunks, file, second, first)
    consistent = round_one is not None and round_one == round_two
    usage = _add_usage(_zero_usage(), usage_one)
    _add_usage(usage, usage_two)
    return {
        "winner": round_one if consistent else None,
        "consistent": consistent,
        "rounds": [round_one, round_two],
        "usage": usage,
    }
