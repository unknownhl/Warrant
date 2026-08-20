"""Git helpers used by Warrant."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import atexit
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .path_filter import is_production_source_path
from .config import env_bool as _env_bool, env_int as _env_int


IDENTIFIER_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_SEARCH_SCOPE_LOCAL = threading.local()


class GitCommandError(RuntimeError):
    pass


def run_git(
    repo_path: str,
    args: Sequence[str],
    check: bool = True,
    input_text: Optional[str] = None,
) -> str:
    timeout = _git_command_timeout(args)
    try:
        proc = subprocess.run(
            ["git", "-C", repo_path] + list(args),
            input=input_text.encode("utf-8") if input_text is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = _decode_git_output(exc.stdout)
        stderr = _decode_git_output(exc.stderr)
        if check:
            raise GitCommandError(
                "git -C {0} {1} timed out after {2}s: {3}".format(
                    repo_path, " ".join(args), timeout, stderr.strip()
                )
            )
        return stdout
    stdout = _decode_git_output(proc.stdout)
    stderr = _decode_git_output(proc.stderr)
    if check and proc.returncode != 0:
        raise GitCommandError(
            "git -C {0} {1} failed ({2}): {3}".format(
                repo_path, " ".join(args), proc.returncode, stderr.strip()
            )
        )
    return stdout


@lru_cache(maxsize=32)
def ensure_repo_acceleration(repo_path: str) -> Dict[str, object]:
    """Optionally prepare git acceleration data once per repo/process."""

    out: Dict[str, object] = {
        "commit_graph_requested": _env_bool("CAUSALWITNESS_GIT_WRITE_COMMIT_GRAPH", False),
        "bitmap_repack_requested": _env_bool("CAUSALWITNESS_GIT_WRITE_BITMAP_REPACK", False),
    }
    if not repo_path:
        out["skipped_reason"] = "missing_repo_path"
        return out
    if out["commit_graph_requested"]:
        try:
            proc = subprocess.run(
                ["git", "-C", repo_path, "commit-graph", "write", "--reachable", "--changed-paths", "--split"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=_env_timeout("CAUSALWITNESS_GIT_COMMIT_GRAPH_TIMEOUT_SECONDS", 180),
                check=False,
            )
            out["commit_graph_written"] = proc.returncode == 0
            if proc.returncode != 0:
                out["commit_graph_error"] = _decode_git_output(proc.stderr)[:240]
        except Exception as exc:
            out["commit_graph_written"] = False
            out["commit_graph_error"] = str(exc)[:240]
    if out["bitmap_repack_requested"]:
        try:
            proc = subprocess.run(
                ["git", "-C", repo_path, "repack", "-adb", "--write-bitmap-index"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=_env_timeout("CAUSALWITNESS_GIT_REPACK_TIMEOUT_SECONDS", 900),
                check=False,
            )
            out["bitmap_repack_written"] = proc.returncode == 0
            if proc.returncode != 0:
                out["bitmap_repack_error"] = _decode_git_output(proc.stderr)[:240]
        except Exception as exc:
            out["bitmap_repack_written"] = False
            out["bitmap_repack_error"] = str(exc)[:240]
    return out


def _decode_git_output(data: object) -> str:
    if data is None:
        return ""
    if isinstance(data, str):
        return data
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _git_command_timeout(args: Sequence[str]) -> Optional[int]:
    override = _env_timeout("CAUSALWITNESS_GIT_TIMEOUT_SECONDS", None)
    if override is not None:
        return override
    arg_list = list(args or [])
    if not arg_list:
        return None
    if arg_list[0] == "log" and "-L" in arg_list:
        return _env_timeout("CAUSALWITNESS_GIT_FUNCTION_HISTORY_TIMEOUT_SECONDS", 20)
    if arg_list[0] == "log" and any(item.startswith("-S") or item.startswith("-G") for item in arg_list):
        return _env_timeout("CAUSALWITNESS_GIT_HISTORY_SEARCH_TIMEOUT_SECONDS", 60)
    if arg_list[0] == "log" and "--follow" in arg_list:
        return _env_timeout("CAUSALWITNESS_GIT_FULL_HISTORY_TIMEOUT_SECONDS", 90)
    if arg_list[0] == "log":
        return _env_timeout("CAUSALWITNESS_GIT_LOG_TIMEOUT_SECONDS", 20)
    if arg_list[0] == "diff":
        return _env_timeout("CAUSALWITNESS_GIT_DIFF_TIMEOUT_SECONDS", 30)
    if arg_list[0] == "grep":
        return _env_timeout("CAUSALWITNESS_GIT_GREP_TIMEOUT_SECONDS", 20)
    if arg_list[0] == "blame":
        return _env_timeout("CAUSALWITNESS_GIT_BLAME_TIMEOUT_SECONDS", 10)
    if arg_list[0] == "commit-graph":
        return _env_timeout("CAUSALWITNESS_GIT_COMMIT_GRAPH_TIMEOUT_SECONDS", 180)
    if arg_list[0] == "repack":
        return _env_timeout("CAUSALWITNESS_GIT_REPACK_TIMEOUT_SECONDS", 900)
    return None


def _env_timeout(name: str, default: Optional[int]) -> Optional[int]:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    if parsed <= 0:
        return None
    return parsed


def commit_exists(repo_path: str, commit: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", repo_path, "rev-parse", "--verify", commit + "^{commit}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return proc.returncode == 0


def normalize_commit(repo_path: str, commit: str) -> str:
    return run_git(repo_path, ["rev-parse", "--verify", commit + "^{commit}"]).strip()


def get_parents(repo_path: str, commit: str) -> List[str]:
    line = run_git(repo_path, ["rev-list", "--parents", "-n", "1", commit]).strip()
    parts = line.split()
    return parts[1:]


def get_first_parent(repo_path: str, commit: str) -> Optional[str]:
    parents = get_parents(repo_path, commit)
    return parents[0] if parents else None


def get_commit_timestamp(repo_path: str, commit: str, field: str = "%ct") -> Optional[int]:
    output = run_git(repo_path, ["log", "-n", "1", "--format=" + field, commit], check=False).strip()
    try:
        return int(output)
    except (TypeError, ValueError):
        return None


@lru_cache(maxsize=4096)
def get_commit_patch(repo_path: str, commit: str, unified: int = 20) -> str:
    return run_git(
        repo_path,
        [
            "show",
            "--find-renames",
            "--format=fuller",
            "--stat",
            "--patch",
            "--unified={0}".format(unified),
            commit,
        ],
    )


_COMMIT_DELTA_PATCH_CACHE: Optional["_BoundedTextCache"] = None


def get_commit_delta_patch(
    repo_path: str,
    commit: str,
    unified: int = 0,
    paths: Optional[Sequence[str]] = None,
) -> str:
    global _COMMIT_DELTA_PATCH_CACHE
    if _COMMIT_DELTA_PATCH_CACHE is None:
        _COMMIT_DELTA_PATCH_CACHE = _BoundedTextCache(8192, _patch_cache_max_bytes())
    key = (repo_path, str(commit or ""), int(unified or 0), _dedupe_paths(paths or ()))
    cached = _COMMIT_DELTA_PATCH_CACHE.get(key)
    if cached is not None:
        return cached
    args = [
        "show",
        "--find-renames",
        "--format=",
        "--patch",
        "--unified={0}".format(key[2]),
        key[1],
    ]
    if key[3]:
        args.append("--")
        args.extend(key[3])
    out = run_git(repo_path, args)
    _COMMIT_DELTA_PATCH_CACHE.put(key, out)
    return out


def get_diff_between(repo_path: str, base_commit: str, patched_commit: str, unified: int = 20) -> str:
    return run_git(
        repo_path,
        [
            "diff",
            "--find-renames",
            "--unified={0}".format(unified),
            base_commit,
            patched_commit,
        ],
    )


def get_changed_files(repo_path: str, base_commit: str, patched_commit: str) -> List[str]:
    output = run_git(
        repo_path,
        ["diff", "--name-only", "--find-renames", base_commit, patched_commit],
    )
    return [line.strip() for line in output.splitlines() if line.strip()]


def get_commit_changed_files(repo_path: str, commit: str) -> List[str]:
    output = run_git(repo_path, ["show", "--format=", "--name-only", "--find-renames", commit])
    return sorted({line.strip() for line in output.splitlines() if line.strip()})




def read_file_at_commit(repo_path: str, commit: str, file_path: str) -> Optional[str]:
    return _read_file_at_commit_cached(repo_path, commit, file_path)


def read_source_file_at_commit(
    repo_path: str,
    commit: str,
    file_path: str,
    expected_symbols: Optional[Sequence[str]] = None,
) -> Tuple[Optional[str], Optional[str], Dict[str, object]]:
    """Read a source file, resolving safe historical path aliases when needed."""
    content = read_file_at_commit(repo_path, commit, file_path)
    if content is not None:
        return content, file_path, {
            "path_alias_used": False,
            "original_file": file_path,
            "resolved_file": file_path,
            "resolution_policy": "exact_path",
        }
    resolved, info = resolve_source_path_at_commit_with_info(
        repo_path,
        commit,
        file_path,
        expected_symbols=expected_symbols,
    )
    if not resolved:
        return None, None, info
    content = read_file_at_commit(repo_path, commit, resolved)
    return content, resolved, info


def resolve_source_path_at_commit_with_info(
    repo_path: str,
    commit: str,
    file_path: str,
    expected_symbols: Optional[Sequence[str]] = None,
) -> Tuple[Optional[str], Dict[str, object]]:
    if read_file_at_commit(repo_path, commit, file_path) is not None:
        return file_path, {
            "path_alias_used": False,
            "original_file": file_path,
            "resolved_file": file_path,
            "resolution_policy": "exact_path",
        }
    base_info: Dict[str, object] = {
        "path_alias_used": False,
        "original_file": file_path,
        "reason": "file missing",
    }
    if not _source_path_alias_enabled():
        base_info["reason"] = "alias_disabled"
        return None, base_info
    if not _is_source_file(file_path):
        base_info["reason"] = "not_source_file"
        return None, base_info
    basename = os.path.basename(file_path)
    if not basename:
        base_info["reason"] = "empty_basename"
        return None, base_info
    expected = _alias_expected_symbols(expected_symbols or ())
    min_hits = _env_int("CAUSALWITNESS_SOURCE_PATH_ALIAS_MIN_SYMBOL_HITS", 1 if expected else 0)
    if (
        expected
        and basename != file_path
        and _env_bool("CAUSALWITNESS_SOURCE_PATH_ALIAS_FAST_ROOT", True)
        and read_file_at_commit(repo_path, commit, basename) is not None
    ):
        root_score = _score_source_alias_candidate(repo_path, commit, file_path, basename, expected)
        if root_score["symbol_hit_count"] >= min_hits:
            return basename, {
                "path_alias_used": True,
                "original_file": file_path,
                "resolved_file": basename,
                "resolution_policy": "source_root_basename_symbol_alias",
                "alias_candidate_count": 1,
                "expected_symbol_count": len(expected),
                "symbol_hit_count": root_score["symbol_hit_count"],
                "matched_symbols": root_score["matched_symbols"],
            }
    candidates = [path for path in _tree_source_files(repo_path, commit) if os.path.basename(path) == basename]
    if not candidates:
        return None, base_info
    max_candidates = _env_int("CAUSALWITNESS_SOURCE_PATH_ALIAS_MAX_CANDIDATES", 4)
    if max_candidates > 0 and len(candidates) > max_candidates:
        base_info.update({"reason": "too_many_alias_candidates", "alias_candidate_count": len(candidates)})
        return None, base_info

    scored = [
        _score_source_alias_candidate(repo_path, commit, file_path, candidate, expected)
        for candidate in candidates
    ]
    scored.sort(key=lambda item: (-item["symbol_hit_count"], item["sort_key"]))
    best = scored[0]
    if best["symbol_hit_count"] < min_hits:
        base_info.update(
            {
                "reason": "alias_symbol_support_too_weak",
                "alias_candidate_count": len(candidates),
                "expected_symbol_count": len(expected),
                "best_symbol_hit_count": best["symbol_hit_count"],
            }
        )
        return None, base_info
    return str(best["path"]), {
        "path_alias_used": str(best["path"]) != file_path,
        "original_file": file_path,
        "resolved_file": str(best["path"]),
        "resolution_policy": "source_basename_symbol_alias" if expected else "source_basename_alias",
        "alias_candidate_count": len(candidates),
        "expected_symbol_count": len(expected),
        "symbol_hit_count": best["symbol_hit_count"],
        "matched_symbols": best["matched_symbols"],
    }


class _CatFileBatch:
    def __init__(self, repo_path: str) -> None:
        self.repo_path = repo_path
        self.lock = threading.Lock()
        self.proc: Optional[subprocess.Popen] = None

    def _ensure(self) -> subprocess.Popen:
        if self.proc is not None and self.proc.poll() is None:
            return self.proc
        self.proc = subprocess.Popen(
            ["git", "-C", self.repo_path, "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        return self.proc

    def read_text(self, spec: str) -> Optional[str]:
        if "\n" in spec or "\r" in spec:
            return None
        with self.lock:
            proc = self._ensure()
            if proc.stdin is None or proc.stdout is None:
                return None
            try:
                proc.stdin.write((spec + "\n").encode("utf-8", errors="replace"))
                proc.stdin.flush()
                header = proc.stdout.readline()
                if not header:
                    self.close()
                    return None
                parts = header.decode("utf-8", errors="replace").rstrip("\n").split()
                if len(parts) == 2 and parts[1] == "missing":
                    return None
                if len(parts) < 3:
                    return None
                obj_type = parts[1]
                try:
                    size = int(parts[2])
                except ValueError:
                    return None
                data = proc.stdout.read(size)
                proc.stdout.read(1)  # trailing newline after object payload
                if obj_type not in {"blob", "commit", "tag", "tree"}:
                    return None
                if obj_type != "blob":
                    return None
                return data.decode("utf-8", errors="replace")
            except Exception:
                self.close()
                return None

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.terminate()
        except Exception:
            pass


_CAT_FILE_BATCHES: Dict[str, _CatFileBatch] = {}
_CAT_FILE_BATCHES_LOCK = threading.Lock()


def _cat_file_batch(repo_path: str) -> _CatFileBatch:
    key = os.path.abspath(repo_path)
    with _CAT_FILE_BATCHES_LOCK:
        batch = _CAT_FILE_BATCHES.get(key)
        if batch is None:
            batch = _CatFileBatch(repo_path)
            _CAT_FILE_BATCHES[key] = batch
        return batch


def _close_cat_file_batches() -> None:
    with _CAT_FILE_BATCHES_LOCK:
        batches = list(_CAT_FILE_BATCHES.values())
        _CAT_FILE_BATCHES.clear()
    for batch in batches:
        batch.close()


atexit.register(_close_cat_file_batches)


_FILE_READ_MISSING = "\x00missing\x00"
_FILE_READ_GIANT = "\x00giant\x00"
_FILE_READ_CACHE: Optional["_BoundedTextCache"] = None


def _read_file_at_commit_cached(repo_path: str, commit: str, file_path: str) -> Optional[str]:
    """Snapshot file read with bounded retention.

    Misses are cached (alias searches probe many absent paths), giant files
    are re-read on every call instead of being retained.
    """

    global _FILE_READ_CACHE
    if _FILE_READ_CACHE is None:
        _FILE_READ_CACHE = _BoundedTextCache(8192, _patch_cache_max_bytes())
    key = (repo_path, commit, file_path)
    cached = _FILE_READ_CACHE.get(key)
    if cached is not None and cached != _FILE_READ_GIANT:
        return None if cached == _FILE_READ_MISSING else cached

    def _read() -> Optional[str]:
        spec = "{0}:{1}".format(commit, file_path)
        if _env_bool("CAUSALWITNESS_GIT_CAT_FILE_BATCH", True):
            return _cat_file_batch(repo_path).read_text(spec)
        proc = subprocess.run(
            ["git", "-C", repo_path, "show", spec],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", errors="replace")

    content = _read()
    if content is None:
        _FILE_READ_CACHE.put(key, _FILE_READ_MISSING)
    elif len(content) > _patch_cache_max_bytes():
        _FILE_READ_CACHE.put(key, _FILE_READ_GIANT)
    else:
        _FILE_READ_CACHE.put(key, content)
    return content


@lru_cache(maxsize=64)
def _tree_source_files(repo_path: str, commit: str) -> Tuple[str, ...]:
    # Each entry contains a complete snapshot tree, so retention stays small.
    output = run_git(repo_path, ["ls-tree", "-r", "--name-only", commit], check=False)
    return tuple(path for path in output.splitlines() if _is_source_file(path))


def _path_alias_sort_key(original: str, candidate: str) -> Tuple[int, int, int, str]:
    original_parts = original.split("/")
    candidate_parts = candidate.split("/")
    common_suffix = 0
    for lhs, rhs in zip(reversed(original_parts), reversed(candidate_parts)):
        if lhs != rhs:
            break
        common_suffix += 1
    return (-common_suffix, abs(len(candidate_parts) - len(original_parts)), len(candidate), candidate)


def _score_source_alias_candidate(
    repo_path: str,
    commit: str,
    original: str,
    candidate: str,
    expected: Sequence[str],
) -> Dict[str, object]:
    identifiers = _source_alias_identifier_set(repo_path, commit, candidate)
    compact_content: Optional[str] = None
    matched = []
    for symbol in expected:
        if _is_identifier_symbol(symbol):
            if symbol in identifiers:
                matched.append(symbol)
            continue
        if compact_content is None:
            compact_content = _source_alias_compact_content(repo_path, commit, candidate)
        compact_symbol = "".join(str(symbol).split())
        if compact_symbol and compact_symbol in compact_content:
            matched.append(symbol)
    return {
        "path": candidate,
        "symbol_hit_count": len(matched),
        "matched_symbols": matched[:20],
        "sort_key": _path_alias_sort_key(original, candidate),
    }


@lru_cache(maxsize=2048)
def _source_alias_identifier_set(repo_path: str, commit: str, candidate: str):
    content = read_file_at_commit(repo_path, commit, candidate) or ""
    return frozenset(IDENTIFIER_RE.findall(content))


@lru_cache(maxsize=1024)
def _source_alias_compact_content(repo_path: str, commit: str, candidate: str) -> str:
    content = read_file_at_commit(repo_path, commit, candidate) or ""
    return "".join(content.split())


def _alias_expected_symbols(symbols: Sequence[str]) -> Tuple[str, ...]:
    low_information = {
        "if",
        "for",
        "while",
        "return",
        "int",
        "char",
        "void",
        "static",
        "const",
        "ret",
        "err",
        "tmp",
        "ctx",
        "i",
        "j",
    }
    out = []
    seen = set()
    for symbol in symbols:
        text = str(symbol or "").strip()
        if len(text) < 3 or text in low_information or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return tuple(out[:48])


def _is_identifier_symbol(symbol: str) -> bool:
    return bool(re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(symbol or "")))


def _source_path_alias_enabled() -> bool:
    return os.environ.get("CAUSALWITNESS_SOURCE_PATH_ALIAS", "1").strip().lower() in {"1", "true", "yes", "on"}


def _is_source_file(path: str) -> bool:
    return is_production_source_path(path)


def _sanitize_git_path(path: object) -> str:
    text = str(path or "").strip()
    if not text or text == ".":
        return ""
    if "\n" in text or "\r" in text or text.startswith("-"):
        return ""
    return text.strip("/")


def _dedupe_paths(paths: Iterable[object]) -> Tuple[str, ...]:
    out: List[str] = []
    seen = set()
    for path in paths or []:
        text = _sanitize_git_path(path)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return tuple(out)


def _path_scope_with_dirs(paths: Sequence[str]) -> Tuple[str, ...]:
    scoped = list(paths or [])
    if _env_bool("CAUSALWITNESS_GIT_SEARCH_SCOPE_INCLUDE_DIRS", False):
        for path in list(paths or []):
            dirname = os.path.dirname(path)
            if dirname and dirname not in scoped:
                scoped.append(dirname)
    limit = _env_int("CAUSALWITNESS_GIT_SEARCH_SCOPE_PATH_LIMIT", 24)
    return tuple(scoped[:limit]) if limit else tuple(scoped)


@contextmanager
def scoped_git_search_paths(paths: Sequence[object]) -> Iterator[None]:
    """Path-scope expensive git grep/pickaxe calls inside a recall task."""

    current = list(getattr(_SEARCH_SCOPE_LOCAL, "stack", []) or [])
    current.append(_path_scope_with_dirs(_dedupe_paths(paths)))
    _SEARCH_SCOPE_LOCAL.stack = current
    try:
        yield
    finally:
        stack = list(getattr(_SEARCH_SCOPE_LOCAL, "stack", []) or [])
        if stack:
            stack.pop()
        _SEARCH_SCOPE_LOCAL.stack = stack


def _current_scoped_git_paths() -> Tuple[str, ...]:
    stack = list(getattr(_SEARCH_SCOPE_LOCAL, "stack", []) or [])
    for paths in reversed(stack):
        cleaned = _dedupe_paths(paths)
        if cleaned:
            return cleaned
    return tuple()




def _effective_expensive_search_paths(paths: Optional[Iterable[str]]) -> Tuple[str, ...]:
    explicit = _dedupe_paths(paths or ())
    if explicit:
        return _path_scope_with_dirs(explicit)
    if _env_bool("CAUSALWITNESS_GIT_FORCE_PATH_SCOPE", True):
        scoped = _current_scoped_git_paths()
        if scoped:
            return scoped
    env_paths = os.environ.get("CAUSALWITNESS_GIT_DEFAULT_SEARCH_PATHS", "")
    if env_paths:
        parsed = _dedupe_paths(part for part in re.split(r"[:;,]", env_paths) if part.strip())
        if parsed:
            return _path_scope_with_dirs(parsed)
    return tuple()


def _repository_wide_expensive_search_allowed() -> bool:
    return not _env_bool("CAUSALWITNESS_GIT_REQUIRE_PATH_SCOPE_FOR_EXPENSIVE_SEARCH", True)


def log_path_history_with_facts(
    repo_path: str,
    rev: str,
    path: str,
    max_count: Optional[int] = None,
) -> List[Tuple[str, int, Dict[str, Dict[str, str]]]]:
    """Complete DAG history of one path below ``rev``, with per-commit facts.

    Returns ``[(commit, committer_ts, {new_path: {status, old_path}}), ...]``
    newest→oldest.  Default git history simplification is exactly the
    activation-walk domain: every commit — on any branch reachable from
    ``rev`` — whose own delta changed the path, with content-identical merges
    simplified away.  ``--follow`` continues across renames and reports the
    ``R`` fact at the rename commit.  No default cap: reachability of the true
    activation must never depend on a retrieval budget.
    """

    return list(_log_path_history_with_facts_cached(repo_path, str(rev or ""), _sanitize_git_path(path), int(max_count or 0)))


@lru_cache(maxsize=1024)
def _log_path_history_with_facts_cached(
    repo_path: str,
    rev: str,
    path: str,
    max_count: int,
) -> Tuple[Tuple[str, int, Dict[str, Dict[str, str]]], ...]:
    if not rev or not path:
        return tuple()
    args = ["log", "--follow", "--format=%x00%H %ct", "--name-status", "--find-renames"]
    if max_count:
        args.append("--max-count={0}".format(max_count))
    args.append(rev)
    args.append("--")
    args.append(path)
    out: List[Tuple[str, int, Dict[str, Dict[str, str]]]] = []
    commit = ""
    ts = 0
    facts: Dict[str, Dict[str, str]] = {}
    for raw in run_git(repo_path, args, check=False).splitlines():
        line = raw.rstrip("\n")
        if line.startswith("\x00"):
            if commit:
                out.append((commit, ts, facts))
            header = line[1:].strip().split()
            commit = header[0] if header else ""
            try:
                ts = int(header[1]) if len(header) > 1 else 0
            except ValueError:
                ts = 0
            facts = {}
            continue
        if not line.strip() or not commit:
            continue
        parts = line.split("\t")
        status = parts[0].strip()
        if not status:
            continue
        if status.startswith(("R", "C")) and len(parts) >= 3:
            facts[parts[2].strip()] = {"status": status[:1], "old_path": parts[1].strip()}
        elif len(parts) >= 2:
            file_path = parts[1].strip()
            facts[file_path] = {"status": status[:1], "old_path": "" if status[:1] == "A" else file_path}
    if commit:
        out.append((commit, ts, facts))
    return tuple(out)


class _BoundedTextCache:
    """LRU text cache that refuses to retain oversized values.

    Giant results are returned to the caller but are not retained.
    """

    def __init__(self, max_entries: int, max_value_bytes: int) -> None:
        self.max_entries = max_entries
        self.max_value_bytes = max_value_bytes
        self.lock = threading.Lock()
        self.data: "OrderedDict[Tuple, str]" = OrderedDict()

    def get(self, key: Tuple) -> Optional[str]:
        with self.lock:
            value = self.data.get(key)
            if value is not None:
                self.data.move_to_end(key)
            return value

    def put(self, key: Tuple, value: str) -> None:
        if len(value) > self.max_value_bytes:
            return
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            while len(self.data) > self.max_entries:
                self.data.popitem(last=False)


def _patch_cache_max_bytes() -> int:
    return _env_int("CAUSALWITNESS_GIT_PATCH_CACHE_MAX_BYTES", 2_000_000)


_FIRST_PARENT_PATCH_CACHE = _BoundedTextCache(4096, _patch_cache_max_bytes())


def diff_first_parent_patch(
    repo_path: str,
    commit: str,
    paths: Optional[Sequence[str]] = None,
    unified: int = 0,
) -> str:
    """First-parent diff of one commit restricted to ``paths``.

    Unlike ``git show`` this is well-defined for merge commits: the delta is
    always taken against the first parent, matching the first-parent history
    walk domain.
    """

    key = (repo_path, str(commit or ""), _dedupe_paths(paths or ()), int(unified or 0))
    cached = _FIRST_PARENT_PATCH_CACHE.get(key)
    if cached is not None:
        return cached
    if not key[1]:
        return ""
    args = [
        "diff",
        "--find-renames",
        "--unified={0}".format(key[3]),
        key[1] + "^",
        key[1],
    ]
    if key[2]:
        args.append("--")
        args.extend(key[2])
    out = run_git(repo_path, args, check=False)
    _FIRST_PARENT_PATCH_CACHE.put(key, out)
    return out


# One `git log -p` subprocess yields every patch for a path in history order.
_PATH_PATCH_STREAM_CACHE: "OrderedDict[Tuple[str, str, str, int], Dict[str, str]]" = OrderedDict()
_PATH_PATCH_STREAM_LOCK = threading.Lock()


def stream_path_patches(repo_path: str, rev: str, path: str, unified: int = 0) -> Dict[str, str]:
    """Map ``commit -> that commit's patch of ``path`` over the full history.

    One ``git log --follow -p`` call streams the whole per-path history, so the
    activation walk reads each commit's delta from this map instead of forking
    a ``git diff`` per commit.  Merge commits contribute no patch (matching the
    first-parent walk domain).  Renames are followed.
    """

    rev = str(rev or "")
    path = _sanitize_git_path(path)
    key = (repo_path, rev, path, int(unified or 0))
    if not rev or not path:
        return {}
    with _PATH_PATCH_STREAM_LOCK:
        cached = _PATH_PATCH_STREAM_CACHE.get(key)
        if cached is not None:
            _PATH_PATCH_STREAM_CACHE.move_to_end(key)
            return cached
    # Match the walk sequence builder (log_path_history_with_facts): --follow
    # over the full path history, no --first-parent (which git rejects with
    # --follow).  -m expands merge diffs so a merge that changed the path on its
    # first parent still contributes a patch; the walk keys by commit either way.
    args = [
        "log",
        "--follow",
        "--find-renames",
        "--unified={0}".format(int(unified or 0)),
        "--format=%x00commit %H",
        "-p",
        rev,
        "--",
        path,
    ]
    raw = run_git(repo_path, args, check=False)
    patches: Dict[str, str] = {}
    current: Optional[str] = None
    buf: List[str] = []
    total = 0
    max_bytes = _env_int("CAUSALWITNESS_PATH_PATCH_STREAM_MAX_BYTES", 24_000_000)
    for line in raw.splitlines():
        if line.startswith("\x00commit "):
            if current is not None:
                patches[current] = "\n".join(buf)
            current = line[len("\x00commit "):].strip().lower()
            buf = []
            continue
        if current is not None:
            buf.append(line)
            total += len(line) + 1
            if total > max_bytes:
                # Pathological history: fall back to per-commit forks by
                # returning what we have plus a sentinel-free partial map.  The
                # walk's _patch_for still forks for any commit missing here.
                break
    if current is not None and current not in patches:
        patches[current] = "\n".join(buf)
    with _PATH_PATCH_STREAM_LOCK:
        _PATH_PATCH_STREAM_CACHE[key] = patches
        _PATH_PATCH_STREAM_CACHE.move_to_end(key)
        while len(_PATH_PATCH_STREAM_CACHE) > _env_int("CAUSALWITNESS_PATH_PATCH_STREAM_MAX_PATHS", 48):
            _PATH_PATCH_STREAM_CACHE.popitem(last=False)
    return patches


def stream_path_had_commit(patches: Dict[str, str], commit: str) -> bool:
    return str(commit or "").lower() in patches




def log_commits_following_path(
    repo_path: str,
    rev_range: str,
    path: str,
    max_count: Optional[int] = None,
) -> List[str]:
    """Return commits touching a single path while following renames."""
    return list(_log_commits_following_path_cached(repo_path, rev_range, path, int(max_count or 0)))


@lru_cache(maxsize=2048)
def _log_commits_following_path_cached(
    repo_path: str,
    rev_range: str,
    path: str,
    max_count: int,
) -> Tuple[str, ...]:
    if not path or any(ch in path for ch in "*?[]"):
        return tuple()
    args = ["log", "--format=%H", "--no-merges", "--follow"]
    if max_count:
        args.append("--max-count={0}".format(max_count))
    args.extend([rev_range, "--", path])
    return tuple(line.strip() for line in run_git(repo_path, args, check=False).splitlines() if line.strip())


def log_function_history(
    repo_path: str,
    rev_range: str,
    file_path: str,
    function_name: str,
    max_count: Optional[int] = None,
) -> List[str]:
    """Return commits that changed a function body using git log -L."""
    return list(_log_function_history_cached(repo_path, rev_range, file_path, function_name, int(max_count or 0)))


@lru_cache(maxsize=2048)
def _log_function_history_cached(
    repo_path: str,
    rev_range: str,
    file_path: str,
    function_name: str,
    max_count: int,
) -> Tuple[str, ...]:
    """Cached backend for ``log_function_history``."""
    if not file_path or not function_name:
        return tuple()
    if any(ch in file_path for ch in "*?[]") or re.search(r"[^A-Za-z0-9_:$~<>.-]", function_name):
        return tuple()
    args = ["log", "--format=%H", "--no-merges"]
    if max_count:
        args.append("--max-count={0}".format(max_count))
    args.extend(["-L", ":{0}:{1}".format(function_name, file_path), rev_range])
    commits: List[str] = []
    for line in run_git(repo_path, args, check=False).splitlines():
        text = line.strip()
        if re.fullmatch(r"[0-9a-fA-F]{40}", text):
            commits.append(text)
    return tuple(commits)


def log_search(
    repo_path: str,
    term: str,
    rev_range: str,
    paths: Optional[Iterable[str]] = None,
    regex: bool = False,
    max_count: Optional[int] = None,
) -> List[str]:
    path_tuple = _effective_expensive_search_paths(paths)
    if not path_tuple and not _repository_wide_expensive_search_allowed():
        return []
    return list(_log_search_cached(repo_path, term, rev_range, path_tuple, bool(regex), int(max_count or 0)))


@lru_cache(maxsize=8192)
def _log_search_cached(
    repo_path: str,
    term: str,
    rev_range: str,
    paths: Tuple[str, ...],
    regex: bool,
    max_count: int,
) -> Tuple[str, ...]:
    if not term:
        return tuple()
    args = ["log", "--format=%H", "--no-merges"]
    if max_count:
        args.append("--max-count={0}".format(max_count))
    args.append("-G" + term if regex else "-S" + term)
    args.append(rev_range)
    if paths:
        args.append("--")
        args.extend(paths)
    return tuple(line.strip() for line in run_git(repo_path, args, check=False).splitlines() if line.strip())


def log_search_oldest(
    repo_path: str,
    term: str,
    rev_range: str,
    paths: Optional[Iterable[str]] = None,
    regex: bool = False,
    max_count: Optional[int] = None,
) -> List[str]:
    """Return oldest pickaxe hits for a bounded code term.

    ``git log --max-count=N --reverse -Sterm`` can still behave like "take the
    newest N then reverse" on some histories, which is not a true birth search.
    For path-bounded searches we therefore scan the matching history and take
    the tail ourselves.  For unbounded/global searches, keep the cheap recent
    window and reverse it rather than launching an expensive repository-wide
    full scan; callers should use this helper primarily with concrete paths.
    """

    path_tuple = _effective_expensive_search_paths(paths)
    if not path_tuple and not _repository_wide_expensive_search_allowed():
        return []
    return list(
        _log_search_oldest_cached(
            repo_path,
            term,
            rev_range,
            path_tuple,
            bool(regex),
            int(max_count or 0),
        )
    )


@lru_cache(maxsize=4096)
def _log_search_oldest_cached(
    repo_path: str,
    term: str,
    rev_range: str,
    paths: Tuple[str, ...],
    regex: bool,
    max_count: int,
) -> Tuple[str, ...]:
    if not term:
        return tuple()
    limit = max(1, int(max_count or 0)) if max_count else 0
    if not paths:
        recent = list(_log_search_cached(repo_path, term, rev_range, tuple(), regex, max(limit, 12)))
        return tuple(reversed(recent))[:limit] if limit else tuple(reversed(recent))
    args = ["log", "--format=%H", "--no-merges"]
    args.append("-G" + term if regex else "-S" + term)
    args.append(rev_range)
    args.append("--")
    args.extend(paths)
    hits = _dedupe_preserve_order(
        line.strip() for line in run_git(repo_path, args, check=False).splitlines() if line.strip()
    )
    oldest = list(reversed(hits))
    return tuple(oldest[:limit]) if limit else tuple(oldest)




def grep_files_at_commit(
    repo_path: str,
    commit: str,
    search_string: str,
    paths: Optional[Iterable[str]] = None,
    max_count: Optional[int] = None,
    repository_wide: bool = False,
) -> List[str]:
    """Return files containing a fixed string at a commit snapshot.

    ``repository_wide=True`` performs a deliberate whole-tree snapshot grep,
    bypassing the recall path-scope gate: cross-file observation resolution
    lives outside the fix path scope by definition, and a snapshot grep is a
    bounded single-tree scan, not a history pickaxe.
    """
    if repository_wide:
        path_tuple: Tuple[str, ...] = tuple()
    else:
        path_tuple = _effective_expensive_search_paths(paths)
        if not path_tuple and not _repository_wide_expensive_search_allowed():
            return []
    return list(_grep_files_at_commit_cached(repo_path, commit, search_string, path_tuple, int(max_count or 0)))


@lru_cache(maxsize=8192)
def _grep_files_at_commit_cached(
    repo_path: str,
    commit: str,
    search_string: str,
    paths: Tuple[str, ...],
    max_count: int,
) -> Tuple[str, ...]:
    if not commit or not search_string:
        return tuple()
    args = ["grep", "-l", "--fixed-strings", "-e", search_string, commit]
    if paths:
        args.append("--")
        args.extend(paths)
    output = run_git(repo_path, args, check=False)
    files: List[str] = []
    prefix = "{0}:".format(commit)
    for line in output.splitlines():
        text = line.strip()
        if not text:
            continue
        if text.startswith(prefix):
            text = text[len(prefix) :]
        if text and text not in files:
            files.append(text)
        if max_count and len(files) >= max_count:
            break
    return tuple(files)




def blame_lines(
    repo_path: str,
    commit: str,
    file_path: str,
    start_line: int,
    end_line: int,
) -> List[str]:
    return list(_blame_lines_cached(repo_path, commit, file_path, int(start_line), int(end_line)))


@lru_cache(maxsize=4096)
def _blame_lines_cached(
    repo_path: str,
    commit: str,
    file_path: str,
    start_line: int,
    end_line: int,
) -> Tuple[str, ...]:
    if start_line <= 0 or end_line < start_line:
        return tuple()
    output = run_git(
        repo_path,
        [
            "blame",
            "--porcelain",
            "-L",
            "{0},{1}".format(start_line, end_line),
            commit,
            "--",
            file_path,
        ],
        check=False,
    )
    commits = []
    for line in output.splitlines():
        if not line or line.startswith("\t"):
            continue
        parts = line.split()
        if len(parts) >= 4 and len(parts[0]) >= 7 and _looks_like_commit(parts[0]):
            commits.append(parts[0].lstrip("^"))
    return tuple(_dedupe_preserve_order(commits))


def is_ancestor(repo_path: str, ancestor: str, descendant: str) -> bool:
    return _is_ancestor_cached(repo_path, ancestor, descendant)


@lru_cache(maxsize=65536)
def _is_ancestor_cached(repo_path: str, ancestor: str, descendant: str) -> bool:
    timeout = _env_timeout("CAUSALWITNESS_GIT_ANCESTRY_TIMEOUT_SECONDS", 30)
    try:
        proc = subprocess.run(
            ["git", "-C", repo_path, "merge-base", "--is-ancestor", ancestor, descendant],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _looks_like_commit(value: str) -> bool:
    value = value.lstrip("^")
    return all(ch in "0123456789abcdefABCDEF" for ch in value)


def _dedupe_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out
