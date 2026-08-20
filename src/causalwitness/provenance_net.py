from __future__ import annotations

import copy
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from . import fix_ast
from . import git_utils
from .patch_parser import parse_patch_hunks
from .path_filter import is_production_source_path
from .schemas import FixInstance, PatchHunk, to_jsonable
from .universal_schema import CandidateOrigin
from .config import env_bool as _env_bool, env_int as _env_int


LANE_WEIGHTS = {
    "L2": 10,          # V-SZZ line-map: reliable default for delete/mixed
    "L1": 9,           # classic blame-last on deleted/modified operation line
    "L1C": 9,          # blame -C -C migration/copy source
    "L4": 5,           # bounded recent/oldest pickaxe
    "L3": 3,           # host/function -L history
    "L6_DISCOVERY": 3, # repository-wide symbol path discovery, recall-only
    "L7_LINEAGE": 2,   # structural/move/abstraction lineage, recall-only
    "L5": 1,           # file creation / one-hop call provenance
}
NEW_RECALL_LANES = {"L6_DISCOVERY", "L7_LINEAGE"}
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")
HUNK_RE = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

KEYWORDS = {
    "abstract", "and", "as", "assert", "auto", "bool", "boolean", "break", "byte", "case",
    "catch", "char", "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "extern", "false", "final", "finally", "float", "for", "goto", "if", "implements",
    "import", "inline", "instanceof", "int", "interface", "long", "native", "new", "null", "or",
    "package", "private", "protected", "public", "register", "return", "short", "signed", "sizeof",
    "static", "strictfp", "struct", "super", "switch", "synchronized", "this", "throw", "throws",
    "transient", "true", "try", "typedef", "union", "unsigned", "void", "volatile", "while",
    "likely", "unlikely", "offsetof", "container_of", "with", "without", "from", "into", "error",
}
LOW_INFO_NAMES = {
    "i", "j", "k", "n", "m", "p", "q", "r", "s", "t", "tmp", "ret", "err", "rc", "rv", "len",
    "size", "count", "idx", "index", "ctx", "dev", "obj", "node", "list", "map", "set", "val",
    "value", "data", "buf", "buffer", "ptr", "arg", "args", "type", "flags", "state", "get", "gets",
}
LOW_INFO_MACROS = {
    "EPERM", "EACCES", "EINVAL", "ENOMEM", "ENOENT", "EIO", "FMODE_READ", "FMODE_WRITE",
    "O_RDONLY", "O_WRONLY", "BPF_SIZE", "READ", "WRITE", "SIZE", "FLAG", "FLAGS", "MODE",
    "TRUE", "FALSE", "NULL",
}


@dataclass
class Anchor:
    kind: str  # del | ref | host | context | locus
    symbol: str
    file: str
    line_range: Optional[Tuple[int, int]] = None
    text_norm: Optional[str] = None
    hunk_index: int = 0
    degraded: bool = False
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def chain_id(self) -> str:
        file_key = _safe_key(self.file or "nofile")
        locus = str(
            (self.evidence or {}).get("locus_function")
            or (self.evidence or {}).get("top_function")
            or (self.evidence or {}).get("host_symbol")
            or ""
        ).strip()
        if locus:
            return f"locus:{file_key}:{_safe_key(locus)}"
        symbol = _safe_key(self.symbol or self.file or self.kind)
        if self.kind in {"locus", "ref", "context"}:
            return f"locus:{file_key}:{symbol}"
        return f"{self.kind}:{file_key}:{symbol}"


@dataclass
class ProvenanceCandidate:
    commit: str
    lanes: List[str] = field(default_factory=list)
    provenance_labels: List[str] = field(default_factory=list)
    evidence_anchor: Dict[str, Any] = field(default_factory=dict)
    chain_id: str = ""
    chain_ids: List[str] = field(default_factory=list)
    ancestry_rank: int = 0
    degraded: bool = False
    date: Optional[int] = None
    changed_files: List[str] = field(default_factory=list)
    lane_reliability: int = 0
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ProvenanceChain:
    chain_id: str
    anchor: Anchor
    commits: List[str]
    monotone_ok: bool = True
    degraded: bool = False


@dataclass
class ProvenanceNetResult:
    fix_commit: str
    fix_parent: str
    anchors: List[Anchor]
    candidates: List[ProvenanceCandidate]
    chains: List[ProvenanceChain]
    policy: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_artifact(self) -> Dict[str, Any]:
        return to_jsonable(self)


class _NetBuilder:
    def __init__(
        self,
        repo_path: str,
        fix_instance: FixInstance,
        *,
        top_k: int,
        extra_anchor_symbols: Optional[Sequence[str]] = None,
        focus_loci: Optional[Dict[str, Any]] = None,
        seed_only: bool = False,
        recall_route: str = "auto",
        change_type: str = "unknown",
    ) -> None:
        self.repo_path = repo_path
        self.fix_instance = fix_instance
        self.fix_parent = str(fix_instance.base_commit or "")
        self.fix_commit = str((fix_instance.commits or [fix_instance.patched_commit])[0] or fix_instance.patched_commit or "")
        self.top_k = max(1, int(top_k or _env_int("CAUSALWITNESS_PROVENANCE_POOL_K", 16)))
        self.focus_symbols = _focus_symbols(extra_anchor_symbols or [])
        self.recall_operation_symbols: List[str] = []
        self.focus_loci = focus_loci if isinstance(focus_loci, dict) else {}
        self.seed_only = bool(seed_only)
        self.recall_route = str(recall_route or "auto").strip().lower()
        self.change_type = str(change_type or "unknown").strip().lower() or "unknown"
        self.candidates: Dict[str, ProvenanceCandidate] = {}
        self.chain_commits: Dict[str, Set[str]] = {}
        self.anchors_by_chain: Dict[str, Anchor] = {}
        self._parent_ids: Optional[Set[str]] = None
        self._discovery_lane_depth = 0
        self._discovery_path_terms: Dict[str, List[str]] = {}
        self._region_history_seen: Set[str] = set()
        self.diagnostics: Dict[str, Any] = {
            "lane_counts": {},
            "degraded_facts": [],
            "focus_symbols": list(self.focus_symbols),
            "focus_loci": dict(self.focus_loci),
            "seed_only": self.seed_only,
            "recall_route": self.recall_route,
            "change_type": self.change_type,
        }

    def build(self) -> ProvenanceNetResult:
        git_utils.ensure_repo_acceleration(self.repo_path)
        hunks = parse_patch_hunks(self.fix_instance.patch_text or "")
        anchors = extract_anchors(
            self.repo_path,
            self.fix_instance,
            hunks,
            extra_symbols=self.focus_symbols,
            focus_loci=self.focus_loci,
            seed_only=self.seed_only,
        )
        for anchor in anchors:
            self.anchors_by_chain.setdefault(anchor.chain_id, anchor)
        self._run_lanes(anchors)
        self._rank_and_cap()
        chains = self._build_chains()
        return ProvenanceNetResult(
            fix_commit=self.fix_commit,
            fix_parent=self.fix_parent,
            anchors=anchors,
            candidates=sorted(self.candidates.values(), key=lambda c: (c.ancestry_rank, -c.lane_reliability, c.commit)),
            chains=chains,
            policy={
                "method": "recall_fusion_reliable_provenance_net",
                "seed_only": self.seed_only,
                "recall_route": self.recall_route,
                "change_type": self.change_type,
                "recall_identity": "route-independent git facts: Tier0 fix-local L1/L1C/L2/host/O-context, then on-demand L6 snapshot discovery and L7 structural/abstraction lineage",
                "admission_rule": "candidate admitted iff it has >=1 fix_parent-bounded git provenance fact and passes ancestry when strict admission is enabled; final S5 enforces is_ancestor(selected, fix_parent)",
                "semantic_similarity_thresholds": "none",
                "relation_tuple_gate": "disabled",
                "specificity_policy": "operation_O symbols pass specificity; generic macros/constants do not form standalone chains; locus chains are capped per file and per task",
                "lane_reliability_order": ["L2", "L1", "L1C", "L4", "L3", "L6_DISCOVERY", "L7_LINEAGE", "L5"],
                "cap_k": self.top_k,
                "recall_bridges": ["snapshot_symbol_path_discovery", "structural_lineage_oldest", "abstraction_bridge_oldest", "follow_migration_boundary", "operation_O_definition_site", "same_file_operation_dependency_history"],
                "recall_internal_floor": _internal_recall_floor(self.top_k),
                "max_chains_per_task": _env_int("CAUSALWITNESS_PROVENANCE_MAX_CHAINS_PER_TASK", 0),
            },
            diagnostics=self.diagnostics,
        )

    def _run_lanes(self, anchors: Sequence[Anchor]) -> None:
        profile = self._build_anchor_profile(anchors)
        escalation_floor = _escalation_recall_floor(self.top_k)
        changed_paths = _source_paths(self.fix_instance.changed_files or [a.file for a in anchors])
        timings = self.diagnostics.setdefault("lane_timings_seconds", {})
        with git_utils.scoped_git_search_paths(changed_paths):
            # Tier 0: fix-local reliable facts.  This tier is route-independent
            # and is the only tier paid by seed-only builds.
            t0 = time.perf_counter()
            for anchor in [a for a in anchors if a.kind == "del"][: _env_int("CAUSALWITNESS_PROVENANCE_MAX_DEL_ANCHORS", 8)]:
                self._lane_l1_blame(anchor)
                self._lane_l1_copy_blame(anchor)
                self._lane_l2_line_map(anchor)
            host_anchors = self._host_anchors(anchors)
            for anchor in host_anchors:
                self._lane_l3_host_history(anchor)
                self._lane_l5_file_and_one_hop(anchor)
            self._run_operation_bridges(self._locus_like(anchors))
            timings["tier0"] = round(time.perf_counter() - t0, 3)
            if self.seed_only:
                return

            # Tier 1: repository-wide symbol path discovery, then reuse
            # existing line-map/symbol/host lanes on discovered paths.
            if (
                _env_bool("CAUSALWITNESS_RECALL_ENABLE_DISCOVERY", True)
                and (not self._pool_ready_for_profile(profile, escalation_floor) or self._cross_file_signal(profile))
            ):
                t1 = time.perf_counter()
                self._lane_snapshot_discovery(profile)
                timings["tier1_discovery"] = round(time.perf_counter() - t1, 3)

            # Tier 2: structural lineage / abstraction bridge kernel.
            if (
                _env_bool("CAUSALWITNESS_RECALL_ENABLE_LINEAGE", True)
                and (not self._pool_ready_for_profile(profile, escalation_floor) or self._abstraction_bridge_signal(profile))
            ):
                t2 = time.perf_counter()
                if self._abstraction_bridge_signal(profile):
                    self._lane_abstraction_bridge(profile)
                self._lane_structural_lineage(profile)
                timings["tier2_lineage"] = round(time.perf_counter() - t2, 3)

    def _host_anchors(self, anchors: Sequence[Anchor]) -> List[Anchor]:
        return sorted(
            [a for a in anchors if a.kind == "host"],
            key=lambda a: (-_anchor_priority(a), a.file, a.symbol),
        )[: _env_int("CAUSALWITNESS_PROVENANCE_MAX_HOST_ANCHORS", 4)]

    def _locus_like(self, anchors: Sequence[Anchor]) -> List[Anchor]:
        return sorted(
            [a for a in anchors if a.kind in {"locus", "ref"}],
            key=lambda a: (-_anchor_priority(a), a.file, a.symbol),
        )[: _env_int("CAUSALWITNESS_PROVENANCE_MAX_LOCUS_ANCHORS", 24)]

    def _build_anchor_profile(self, anchors: Sequence[Anchor]) -> Dict[str, Any]:
        parent_ids = self._parent_identifiers()
        change_type = _recall_change_type(self.change_type)
        patch_symbols = self._patch_side_symbols()
        if change_type == "add_only":
            op_seed = (
                self._add_only_context_symbols()
                + list(self.focus_symbols)
                + [a.symbol for a in anchors if a.kind in {"del", "ref", "locus", "host"}]
            )
        else:
            op_seed = (
                list(self.focus_symbols)
                + [a.symbol for a in anchors if a.kind in {"del", "ref", "locus"}]
                + list(patch_symbols.get("added_calls", []))
                + list(patch_symbols.get("context_calls", []))
                + [a.symbol for a in anchors if a.kind == "host"]
            )
        op_symbols = _dedupe_strings(op_seed)
        op_symbols = [s for s in op_symbols if _useful_symbol(s, require_specific=True)]
        if change_type == "add_only":
            # Add-only repairs often introduce the guard/mediation M in F.  The
            # inducing state is tied to pre-existing O context, so exclude
            # symbols absent from parent(F).
            op_symbols = [s for s in op_symbols if s in parent_ids]
        fix_files = list(self.fix_instance.changed_files or [])
        profile = {
            "operation_symbols": op_symbols[: _env_int("CAUSALWITNESS_RECALL_OP_SYMBOL_LIMIT", 6)],
            "fix_files": fix_files,
            "fix_dirs": sorted({os.path.dirname(f) for f in fix_files if os.path.dirname(f)}),
            "host_functions": [a.symbol for a in anchors if a.kind == "host"],
            "change_type": change_type,
            "patch_symbols": patch_symbols,
            "discovered_paths": [],
        }
        self.recall_operation_symbols = list(profile["operation_symbols"])
        self.diagnostics["anchor_profile"] = {
            "operation_symbols": list(profile["operation_symbols"]),
            "fix_files": list(fix_files),
            "fix_dirs": list(profile["fix_dirs"]),
            "change_type": change_type,
        }
        return profile

    def _patch_side_symbols(self) -> Dict[str, List[str]]:
        """Extract bounded code atoms from patch sides.

        These terms are not semantic gates.  They only help the recall tiers
        find provider/caller paths when the deleted line itself is a generic
        variable/type and the inducing transition lives behind a helper/API.
        """

        try:
            hunks = parse_patch_hunks(self.fix_instance.patch_text or "")
        except Exception:
            hunks = []
        added_calls: List[str] = []
        added_symbols: List[str] = []
        context_calls: List[str] = []
        context_symbols: List[str] = []
        deleted_symbols: List[str] = []
        for hunk in hunks or []:
            if not _is_source(str(getattr(hunk, "file_path", "") or "")):
                continue
            for line in list(getattr(hunk, "added_lines", []) or []):
                added_calls.extend([c for c in CALL_RE.findall(line or "") if _useful_symbol(c, require_specific=True)])
                added_symbols.extend(_symbols_from_lines([line]))
            for line in list(getattr(hunk, "context_lines", []) or []):
                context_calls.extend([c for c in CALL_RE.findall(line or "") if _useful_symbol(c, require_specific=True)])
                context_symbols.extend(_symbols_from_lines([line]))
            for line in list(getattr(hunk, "deleted_lines", []) or []):
                deleted_symbols.extend(_symbols_from_lines([line]))
        return {
            "added_calls": _rank_recall_terms(added_calls)[:8],
            "added_symbols": _rank_recall_terms(added_symbols)[:12],
            "context_calls": _rank_recall_terms(context_calls)[:8],
            "context_symbols": _rank_recall_terms(context_symbols)[:12],
            "deleted_symbols": _rank_recall_terms(deleted_symbols)[:12],
        }

    def _add_only_context_symbols(self) -> List[str]:
        parent_ids = self._parent_identifiers()
        symbols: List[str] = []
        added_symbols: Set[str] = set()
        context_symbols: Set[str] = set()
        try:
            hunks = parse_patch_hunks(self.fix_instance.patch_text or "")
        except Exception:
            hunks = []
        for hunk in hunks or []:
            if not _is_source(str(getattr(hunk, "file_path", "") or "")):
                continue
            context = _symbols_from_lines(list(getattr(hunk, "context_lines", []) or []))
            added = _symbols_from_lines(list(getattr(hunk, "added_lines", []) or []))
            context_symbols.update(context)
            added_symbols.update(added)
            # O-context comes from the vulnerable parent-side context.  Symbols
            # that occur only in new lines are likely mediation M and are not
            # allowed to drive add-only recall.
            for symbol in context:
                if symbol in parent_ids and _useful_symbol(symbol, require_specific=True):
                    symbols.append(symbol)
        added_only = added_symbols - context_symbols
        symbols = [s for s in symbols if s not in added_only]
        context_and_added = context_symbols & added_symbols
        symbols.sort(key=lambda s: (-_add_only_context_symbol_score(s, context_and_added), s))
        return _dedupe_strings(symbols)[: _env_int("CAUSALWITNESS_RECALL_OP_SYMBOL_LIMIT", 6)]

    def _parent_identifiers(self) -> Set[str]:
        if self._parent_ids is not None:
            return set(self._parent_ids)
        ids: Set[str] = set()
        for file_path in _source_paths(self.fix_instance.changed_files or []):
            content = git_utils.read_file_at_commit(self.repo_path, self.fix_parent, file_path) or ""
            ids.update(_identifier_set(content))
        self._parent_ids = set(ids)
        return ids

    def _pool_ready(self, floor: int) -> bool:
        pool: Set[str] = set()
        for commits in self.chain_commits.values():
            pool.update(commits)
        return len(pool) >= max(1, int(floor or 0))

    def _pool_ready_for_profile(self, profile: Dict[str, Any], floor: int) -> bool:
        if not self._pool_ready(floor):
            return False
        if profile.get("change_type") != "add_only":
            return True
        op_symbols = set(profile.get("operation_symbols") or [])
        if not op_symbols:
            return True
        for cand in self.candidates.values():
            symbol = str((cand.evidence_anchor or {}).get("symbol") or "")
            labels = " ".join(cand.provenance_labels or [])
            if symbol in op_symbols or any(term and term in labels for term in op_symbols):
                if set(cand.lanes or []) & {"L2", "L4", "L7_LINEAGE"}:
                    return True
        self.diagnostics["add_only_host_pool_not_ready"] = int(self.diagnostics.get("add_only_host_pool_not_ready", 0)) + 1
        return False

    def _cross_file_signal(self, profile: Dict[str, Any]) -> bool:
        files = list(profile.get("fix_files") or [])
        if len(files) > 1:
            return True
        patch_symbols = profile.get("patch_symbols") if isinstance(profile.get("patch_symbols"), dict) else {}
        # Cheap signal for helper/API replacement: the added side names a
        # specific call not present in the deleted-side operation atoms.
        added = set(patch_symbols.get("added_calls") or [])
        deleted = set(patch_symbols.get("deleted_symbols") or [])
        return bool(added - deleted)



    def _abstraction_bridge_signal(self, profile: Dict[str, Any]) -> bool:
        if profile.get("change_type") != "mixed":
            return False
        patch_symbols = profile.get("patch_symbols") if isinstance(profile.get("patch_symbols"), dict) else {}
        return bool(patch_symbols.get("added_calls"))

    def _lane_snapshot_discovery(self, profile: Dict[str, Any]) -> None:
        terms = _discovery_seed_terms(profile)
        if not terms:
            self.diagnostics["discovered_paths"] = []
            return
        limit = _env_int("CAUSALWITNESS_RECALL_DISCOVERY_PATH_LIMIT", 8)
        if limit <= 0:
            self.diagnostics["discovered_paths"] = []
            return
        discovered: List[str] = []
        path_terms: Dict[str, List[str]] = {}
        skipped_generic: List[Dict[str, Any]] = []
        for term in terms[: _env_int("CAUSALWITNESS_RECALL_DISCOVERY_TERMS", 4)]:
            hits, generic = _grep_files_for_discovery_term(
                self.repo_path,
                self.fix_parent,
                term,
                max_count=limit * 4,
                generic_cutoff=_env_int("CAUSALWITNESS_RECALL_DISCOVERY_GENERIC_HIT_CUTOFF", 48),
            )
            if generic:
                skipped_generic.append({"term": term, "observed_hits": len(hits)})
                continue
            hits = [
                p for p in hits
                if _is_source(p) and not _is_test_path(p) and p not in set(profile.get("fix_files") or [])
            ]
            ranked = _rank_discovered_paths(hits, profile.get("fix_dirs") or [], profile.get("fix_files") or [], term)
            for path in ranked:
                path_terms.setdefault(path, []).append(term)
            discovered.extend(ranked)
        discovered = _dedupe_strings(discovered)[:limit]
        profile["discovered_paths"] = discovered
        self._discovery_path_terms = {path: _dedupe_strings(path_terms.get(path) or []) for path in discovered}
        self.diagnostics["discovered_paths"] = discovered
        if skipped_generic:
            self.diagnostics["discovery_generic_terms_skipped"] = skipped_generic[:20]
        if not discovered:
            return
        entered = self._discovery_lane_depth
        self._discovery_lane_depth += 1
        site_budget = max(1, _env_int("CAUSALWITNESS_RECALL_DISCOVERY_SITE_LIMIT", 3))
        linemap_budget = max(0, _env_int("CAUSALWITNESS_RECALL_DISCOVERY_LINEMAP_LIMIT", 1))
        site_used = 0
        linemap_used = 0
        try:
            host_paths_used = 0
            host_path_limit = max(0, _env_int("CAUSALWITNESS_RECALL_DISCOVERY_HOST_PATH_LIMIT", 0))
            for path in discovered:
                for term in (self._discovery_path_terms.get(path) or terms[:1]):
                    if site_used >= site_budget:
                        break
                    for site in _definition_sites_for_symbol(
                        self.repo_path,
                        self.fix_parent,
                        term,
                        paths=[path],
                        limit=2,
                    ):
                        anchor = _locus_anchor_from_site(self.repo_path, self.fix_parent, site, term)
                        if not anchor:
                            continue
                        site_used += 1
                        self.anchors_by_chain.setdefault(anchor.chain_id, anchor)
                        if linemap_used < linemap_budget:
                            self._lane_l2_line_map(anchor)
                            linemap_used += 1
                        self._lane_discovery_symbol_history(anchor)
                        if site_used >= site_budget:
                            break
                if terms and host_paths_used < host_path_limit:
                    host_paths_used += 1
                    host_anchor = _path_host_anchor(path, terms[0])
                    self.anchors_by_chain.setdefault(host_anchor.chain_id, host_anchor)
                    self._lane_l3_host_history(host_anchor)
        finally:
            self._discovery_lane_depth = entered

    def _lane_discovery_symbol_history(self, anchor: Anchor) -> None:
        """Use a bounded pickaxe window to surface path/provider births."""

        symbol = str(anchor.symbol or "").strip()
        if not _useful_symbol(symbol, require_specific=True) or not anchor.file:
            return
        limit_each = max(1, _env_int("CAUSALWITNESS_RECALL_DISCOVERY_HISTORY_LIMIT", 2))
        hits: List[Tuple[str, str]] = []
        try:
            for commit in git_utils.log_search_oldest(
                self.repo_path,
                symbol,
                self.fix_parent,
                paths=[anchor.file],
                regex=False,
                max_count=limit_each,
            ):
                hits.append((commit, "oldest"))
            for commit in git_utils.log_search(
                self.repo_path,
                symbol,
                self.fix_parent,
                paths=[anchor.file],
                regex=False,
                max_count=limit_each,
            ):
                hits.append((commit, "recent"))
        except Exception:
            hits = []
        seen: Set[str] = set()
        for commit, mode in hits:
            if commit in seen:
                continue
            seen.add(commit)
            self._add_candidate(commit, "L6_DISCOVERY", f"snapshot_discovery_bounded_pickaxe:{symbol}@{anchor.file}:mode={mode}", anchor, degraded=anchor.degraded)

    def _lane_structural_lineage(self, profile: Dict[str, Any]) -> None:
        paths = _dedupe_strings(list(profile.get("fix_files") or []) + list(profile.get("discovered_paths") or []))
        follow_budget = max(0, _env_int("CAUSALWITNESS_RECALL_LINEAGE_FOLLOW_QUERY_LIMIT", 2))
        follow_used = 0
        for term in _lineage_seed_terms(profile)[: _env_int("CAUSALWITNESS_RECALL_LINEAGE_TERMS", 4)]:
            follow_paths = _lineage_paths_for_term(
                self.repo_path,
                self.fix_parent,
                term,
                paths,
                self._discovery_path_terms,
                max_paths=_env_int("CAUSALWITNESS_RECALL_LINEAGE_PATHS_PER_TERM", 1),
            )
            oldest_paths = _lineage_paths_for_term(
                self.repo_path,
                self.fix_parent,
                term,
                paths,
                self._discovery_path_terms,
                max_paths=_env_int("CAUSALWITNESS_RECALL_LINEAGE_OLDEST_PATHS_PER_TERM", 5),
            )
            for path in follow_paths:
                if follow_budget and follow_used >= follow_budget:
                    break
                follow_used += 1
                for commit in _log_search_oldest_follow(
                    self.repo_path,
                    term,
                    self.fix_parent,
                    path,
                    max_count=_env_int("CAUSALWITNESS_RECALL_LINEAGE_LIMIT", 4),
                ):
                    chain_file = (list(profile.get("fix_files") or []) or [path])[0]
                    anchor = Anchor(
                        kind="locus",
                        symbol=term,
                        file=chain_file,
                        evidence={
                            "source": "structural_lineage_follow_oldest",
                            "locus_function": term,
                            "host_symbol": term,
                            "follow_path": path,
                        },
                    )
                    self.anchors_by_chain.setdefault(anchor.chain_id, anchor)
                    self._add_candidate(commit, "L7_LINEAGE", f"structural_lineage_follow_oldest:{term}:{path}", anchor)
            for commit in _log_search_oldest_exact_paths(
                self.repo_path,
                term,
                self.fix_parent,
                paths=oldest_paths or paths[: _env_int("CAUSALWITNESS_RECALL_LINEAGE_OLDEST_PATHS_PER_TERM", 5)],
                regex=False,
                max_count=_env_int("CAUSALWITNESS_RECALL_LINEAGE_LIMIT", 4),
                timeout_name="CAUSALWITNESS_RECALL_LINEAGE_PICKAXE_TIMEOUT",
                default_timeout=12,
            ):
                anchor = Anchor(
                    kind="locus",
                    symbol=term,
                    file=(paths[0] if paths else ""),
                    evidence={
                        "source": "structural_lineage_oldest",
                        "locus_function": term,
                        "host_symbol": term,
                    },
                )
                self.anchors_by_chain.setdefault(anchor.chain_id, anchor)
                self._add_candidate(commit, "L7_LINEAGE", f"structural_lineage_oldest:{term}", anchor)
        self.diagnostics["lineage_follow_queries"] = int(self.diagnostics.get("lineage_follow_queries", 0)) + follow_used
        for path in list(profile.get("discovered_paths") or [])[: _env_int("CAUSALWITNESS_RECALL_FOLLOW_PATH_LIMIT", 3)]:
            for commit in git_utils.log_commits_following_path(
                self.repo_path,
                self.fix_parent,
                path,
                max_count=_env_int("CAUSALWITNESS_RECALL_FOLLOW_LIMIT", 3),
            ):
                symbol = _file_symbol(path)
                anchor = Anchor(
                    kind="locus",
                    symbol=symbol,
                    file=path,
                    evidence={
                        "source": "follow_migration_boundary",
                        "locus_function": symbol,
                        "host_symbol": symbol,
                    },
                )
                self.anchors_by_chain.setdefault(anchor.chain_id, anchor)
                self._add_candidate(commit, "L7_LINEAGE", f"follow_migration:{path}", anchor)

    def _lane_abstraction_bridge(self, profile: Dict[str, Any]) -> None:
        patch_symbols = profile.get("patch_symbols") if isinstance(profile.get("patch_symbols"), dict) else {}
        seed_terms = _rank_recall_terms(
            list(patch_symbols.get("added_calls") or [])
            + list(profile.get("operation_symbols") or [])
            + list(patch_symbols.get("context_symbols") or [])
        )[: _env_int("CAUSALWITNESS_RECALL_ABSTRACTION_SEED_TERMS", 4)]
        if not seed_terms:
            return
        subsystem_paths = _subsystem_paths_for_terms(
            self.repo_path,
            self.fix_parent,
            seed_terms,
            limit=_env_int("CAUSALWITNESS_RECALL_ABSTRACTION_PATH_LIMIT", 8),
        )
        if not subsystem_paths:
            return
        bridge_paths = _augment_abstraction_bridge_paths(
            self.repo_path,
            self.fix_parent,
            subsystem_paths,
            seed_terms,
            limit=_env_int("CAUSALWITNESS_RECALL_ABSTRACTION_BODY_PATH_LIMIT", 4),
        )
        raw_bridge_terms = _abstraction_bridge_terms_from_paths(
            self.repo_path,
            self.fix_parent,
            bridge_paths,
            seed_terms,
            limit=_env_int("CAUSALWITNESS_RECALL_ABSTRACTION_BODY_TERMS", 4),
        )
        derived_bridge_terms = _rank_recall_terms(_derived_abstraction_bridge_terms(raw_bridge_terms))
        bridge_terms = _dedupe_strings(derived_bridge_terms + _rank_recall_terms(raw_bridge_terms))[
            : _env_int("CAUSALWITNESS_RECALL_ABSTRACTION_BODY_TERMS", 4)
        ]
        self.diagnostics["abstraction_bridge_paths"] = subsystem_paths
        self.diagnostics["abstraction_bridge_search_paths"] = bridge_paths
        self.diagnostics["abstraction_bridge_terms"] = bridge_terms
        bridge_hits: List[Dict[str, Any]] = []
        for term in bridge_terms:
            for commit in _log_search_oldest_exact_paths(
                self.repo_path,
                term,
                self.fix_parent,
                paths=bridge_paths,
                regex=False,
                max_count=_env_int("CAUSALWITNESS_RECALL_ABSTRACTION_HISTORY_LIMIT", 3),
                timeout_name="CAUSALWITNESS_RECALL_ABSTRACTION_PICKAXE_TIMEOUT",
                default_timeout=14,
            ):
                anchor = Anchor(
                    kind="locus",
                    symbol=term,
                    file=bridge_paths[0] if bridge_paths else (subsystem_paths[0] if subsystem_paths else ""),
                    evidence={
                        "source": "abstraction_bridge_oldest",
                        "locus_function": term,
                        "host_symbol": term,
                        "bridge_seed_terms": seed_terms[:6],
                    },
                )
                self.anchors_by_chain.setdefault(anchor.chain_id, anchor)
                self._add_candidate(commit, "L7_LINEAGE", f"abstraction_bridge_oldest:{term}", anchor)
                bridge_hits.append({"term": term, "commit": commit})
        if bridge_hits:
            self.diagnostics["abstraction_bridge_hits"] = bridge_hits[:40]

    def _lane_l1_blame(self, anchor: Anchor) -> None:
        if not anchor.file or not anchor.line_range:
            return
        start, end = anchor.line_range
        for commit in git_utils.blame_lines(self.repo_path, self.fix_parent, anchor.file, start, end):
            self._add_candidate(commit, "L1", f"blame_last:{anchor.file}:{start}-{end}", anchor, degraded=anchor.degraded)

    def _lane_l1_copy_blame(self, anchor: Anchor) -> None:
        if not anchor.file or not anchor.line_range:
            return
        start, end = anchor.line_range
        max_lines = max(1, _env_int("CAUSALWITNESS_PROVENANCE_COPY_BLAME_MAX_LINES", 3))
        if end - start + 1 > max_lines:
            end = start + max_lines - 1
            self.diagnostics["copy_blame_range_capped"] = int(self.diagnostics.get("copy_blame_range_capped", 0)) + 1
        for commit in _blame_lines_with_copy_detection(self.repo_path, self.fix_parent, anchor.file, start, end):
            self._add_candidate(commit, "L1C", f"copy_move_blame_CCC:{anchor.file}:{start}-{end}", anchor, degraded=anchor.degraded)

    def _lane_l2_line_map(self, anchor: Anchor) -> None:
        if not anchor.file or not anchor.line_range or not anchor.text_norm:
            return
        start, end = anchor.line_range
        blame = git_utils.blame_lines(self.repo_path, self.fix_parent, anchor.file, start, end)
        if not blame:
            return
        commit, degraded, trace = _vszz_line_map_earliest(
            repo_path=self.repo_path,
            start_commit=blame[0],
            file_path=anchor.file,
            line_text=anchor.evidence.get("line_text") or anchor.text_norm or "",
            anchor_symbol=anchor.symbol,
        )
        label = f"line_map_history_boundary:{anchor.file}:{anchor.symbol or 'line'}"
        if degraded:
            label += ":degraded_trace"
        self._add_candidate(commit, "L2", label, anchor, degraded=degraded, extra_evidence={"line_map_trace": trace[:32]})

    def _lane_l3_host_history(self, anchor: Anchor) -> None:
        if not anchor.file or not anchor.symbol or anchor.symbol == _file_symbol(anchor.file):
            return
        for idx, commit in enumerate(_log_function_history_full(self.repo_path, self.fix_parent, anchor.file, anchor.symbol, limit=_env_int("CAUSALWITNESS_PROVENANCE_LOG_L_LIMIT", 24))):
            self._add_candidate(commit, "L3", f"host_def_history:{anchor.symbol}@{anchor.file}:full_index={idx}", anchor, degraded=anchor.degraded)

    def _lane_l4_symbol_edges(self, anchor: Anchor) -> None:
        symbol = str(anchor.symbol or "").strip()
        if not _useful_symbol(symbol, require_specific=True):
            return
        paths = _symbol_search_paths(anchor.file, self.fix_instance.changed_files, self.focus_loci)
        limit_each = _env_int("CAUSALWITNESS_PROVENANCE_PICKAXE_EDGE_LIMIT", 4)
        hits: List[Tuple[str, str]] = []
        try:
            for commit in git_utils.log_search_oldest(self.repo_path, symbol, self.fix_parent, paths=paths, regex=False, max_count=limit_each):
                hits.append((commit, "oldest"))
            for commit in git_utils.log_search(self.repo_path, symbol, self.fix_parent, paths=paths, regex=False, max_count=limit_each):
                hits.append((commit, "recent"))
        except Exception:
            hits = []
        seen: Set[str] = set()
        for commit, mode in hits:
            if commit in seen:
                continue
            seen.add(commit)
            self._add_candidate(commit, "L4", f"pickaxe_edge:{symbol}@{anchor.file}:mode={mode}", anchor, degraded=anchor.degraded)

    def _lane_l5_file_and_one_hop(self, anchor: Anchor) -> None:
        if not anchor.file:
            return
        for commit in _log_file_creations(self.repo_path, self.fix_parent, anchor.file, max_count=_env_int("CAUSALWITNESS_PROVENANCE_FILE_CREATION_LIMIT", 4)):
            self._add_candidate(commit, "L5", f"file_creation_or_follow_activation_boundary:{anchor.file}", anchor, degraded=anchor.degraded)
        calls = _host_calls_at_parent(self.repo_path, self.fix_parent, anchor)
        for call in calls[: _env_int("CAUSALWITNESS_PROVENANCE_ONE_HOP_CALL_LIMIT", 2)]:
            if not _useful_symbol(call, require_specific=True):
                continue
            ref_anchor = Anchor(kind="locus", symbol=call, file=anchor.file, line_range=anchor.line_range, hunk_index=anchor.hunk_index, evidence={"source": "L5_one_hop_host_call"})
            self.anchors_by_chain.setdefault(ref_anchor.chain_id, ref_anchor)
            for commit in _log_search_full_bounded(self.repo_path, call, self.fix_parent, paths=_symbol_search_paths(anchor.file, self.fix_instance.changed_files, self.focus_loci), regex=False, limit=8):
                self._add_candidate(commit, "L5", f"one_hop_call_symbol:{call}@{anchor.file}", ref_anchor, degraded=anchor.degraded)

    def _run_operation_bridges(self, anchors: Sequence[Anchor]) -> None:
        if self.seed_only:
            return
        symbols = _dedupe_strings(list(self.focus_symbols) + [a.symbol for a in anchors or [] if a.kind in {"locus", "ref"}])
        usable = [s for s in symbols if _useful_symbol(s, require_specific=True)][: _env_int("CAUSALWITNESS_PROVENANCE_O_SYMBOL_LIMIT", 6)]
        if _recall_change_type(self.change_type) == "add_only":
            parent_ids = self._parent_identifiers()
            usable = [s for s in usable if s in parent_ids]
        for symbol in usable:
            self._lane_o_defsite(symbol)
        for anchor in sorted(list(anchors or []), key=lambda a: (-_anchor_priority(a), a.file, a.symbol))[: _env_int("CAUSALWITNESS_PROVENANCE_DEP_HOST_LIMIT", 3)]:
            self._lane_same_file_dependency_history(anchor)

    def _lane_o_defsite(self, symbol: str) -> None:
        if not _useful_symbol(symbol, require_specific=True):
            return
        sites = _definition_sites_for_symbol(
            self.repo_path,
            self.fix_parent,
            symbol,
            paths=_operation_search_paths(self.fix_instance.changed_files, self.focus_loci),
            limit=_env_int("CAUSALWITNESS_PROVENANCE_O_DEFSITE_FILE_LIMIT", 4),
        )
        for site in sites[: _env_int("CAUSALWITNESS_PROVENANCE_O_DEFSITE_FILE_LIMIT", 4)]:
            file_path = str(site.get("file") or "")
            line_no = int(site.get("line") or 0)
            text = str(site.get("text") or "")
            if not file_path or line_no <= 0:
                continue
            content = git_utils.read_file_at_commit(self.repo_path, self.fix_parent, file_path) or ""
            host, host_degraded = _infer_host_symbol(content, line_no, file_path)
            anchor = Anchor(
                kind="locus",
                symbol=symbol,
                file=file_path,
                line_range=(line_no, line_no),
                text_norm=normalize_line_identity(text),
                degraded=host_degraded,
                evidence={"source": "operation_O_definition_site", "locus_function": host or symbol, "host_symbol": host or symbol, "definition_line": line_no},
            )
            self.anchors_by_chain.setdefault(anchor.chain_id, anchor)
            # Definition-line L2 is the add-only default counterpart to deleted
            # line V-SZZ: it traces the definition text to its earliest reliable
            # introducer.
            self._lane_l2_line_map(anchor)
            self._lane_l4_symbol_edges(anchor)

    def _lane_same_file_dependency_history(self, anchor: Anchor) -> None:
        if not anchor.file:
            return
        content = git_utils.read_file_at_commit(self.repo_path, self.fix_parent, anchor.file) or ""
        if not content:
            return
        host = str((anchor.evidence or {}).get("host_symbol") or (anchor.evidence or {}).get("locus_function") or anchor.symbol or "")
        body = _extract_host_body(content, host, anchor.line_range[0] if anchor.line_range else None)
        dep_symbols = _dependency_symbols(body, exclude={anchor.symbol, host})[: _env_int("CAUSALWITNESS_PROVENANCE_DEP_SYMBOL_LIMIT", 4)]
        for dep in dep_symbols:
            ranges = _symbol_line_ranges(content, dep)[:1]
            line_range = ranges[0] if ranges else anchor.line_range
            dep_anchor = Anchor(
                kind="locus",
                symbol=dep,
                file=anchor.file,
                line_range=line_range,
                evidence={"source": "same_file_operation_dependency", "locus_function": dep, "host_symbol": host or anchor.symbol, "operation_symbol": anchor.symbol},
            )
            self.anchors_by_chain.setdefault(dep_anchor.chain_id, dep_anchor)
            commits = _log_region_history(
                self.repo_path,
                self.fix_parent,
                dep_anchor.file,
                dep_anchor.symbol,
                dep_anchor.line_range,
                limit=_env_int("CAUSALWITNESS_PROVENANCE_DEP_LOG_L_LIMIT", 16),
            )
            for idx, commit in enumerate(commits):
                self._add_candidate(commit, "L3", f"same_file_dependency_history:{dep}@{anchor.file}:index={idx}", dep_anchor, degraded=anchor.degraded)

    def _add_candidate(self, commit: str, lane: str, label: str, anchor: Anchor, *, degraded: bool = False, extra_evidence: Optional[Dict[str, Any]] = None) -> None:
        commit = str(commit or "").strip()
        if not _looks_like_commit(commit):
            return
        if self._discovery_lane_depth > 0 and lane in {"L2", "L4", "L3"}:
            label = f"snapshot_discovery:{lane}:{label}"
            lane = "L6_DISCOVERY"
        try:
            full = _normalize_commit_cached(self.repo_path, commit)
        except Exception:
            full = commit
        if _env_bool("CAUSALWITNESS_PROVENANCE_STRICT_ADMISSION_ANCESTRY_CHECK", True):
            try:
                if not _is_ancestor_cached(self.repo_path, full, self.fix_parent):
                    self.diagnostics["rejected_non_ancestor"] = int(self.diagnostics.get("rejected_non_ancestor", 0)) + 1
                    return
            except Exception:
                return
        item = self.candidates.get(full)
        if item is None:
            item = ProvenanceCandidate(
                commit=full,
                evidence_anchor=_anchor_evidence(anchor),
                chain_id=anchor.chain_id,
                date=None,
                changed_files=[],
            )
            self.candidates[full] = item
        if lane not in item.lanes:
            item.lanes.append(lane)
            item.lanes.sort(key=lambda x: (-LANE_WEIGHTS.get(x, 0), x))
        if label and label not in item.provenance_labels:
            item.provenance_labels.append(label)
        if anchor.chain_id not in item.chain_ids:
            item.chain_ids.append(anchor.chain_id)
            item.chain_ids.sort()
        item.degraded = bool(item.degraded or degraded)
        item.lane_reliability = max(item.lane_reliability, LANE_WEIGHTS.get(lane, 0))
        if extra_evidence:
            item.evidence.update(extra_evidence)
        if degraded:
            self.diagnostics.setdefault("degraded_facts", []).append({"commit": full, "lane": lane, "label": label})
        self.chain_commits.setdefault(anchor.chain_id, set()).add(full)
        lane_counts = self.diagnostics.setdefault("lane_counts", {})
        lane_counts[lane] = int(lane_counts.get(lane, 0)) + 1

    def _rank_and_cap(self) -> None:
        self._prune_low_specificity_standalone_chains()
        self._prune_chains_per_file()
        rank_paths = _dedupe_strings((cand.evidence_anchor or {}).get("file") for cand in self.candidates.values())
        ordered = _sort_commits_ancestry(self.repo_path, list(self.candidates), self.fix_parent, paths=rank_paths)
        rank = {commit: idx for idx, commit in enumerate(ordered)}
        for commit, item in self.candidates.items():
            item.ancestry_rank = rank.get(commit, 10**9)
        self._prune_total_chains()
        selected = _cap_candidates(self.candidates, self.chain_commits, self.top_k)
        if selected != set(self.candidates):
            self.diagnostics["cap_applied"] = {"before": len(self.candidates), "after": len(selected), "cap_k": self.top_k}
            self.candidates = {commit: cand for commit, cand in self.candidates.items() if commit in selected}
            for chain_id, commits in list(self.chain_commits.items()):
                kept = set(commits) & selected
                if kept:
                    self.chain_commits[chain_id] = kept
                else:
                    self.chain_commits.pop(chain_id, None)
        self._fill_selected_candidate_metadata()

    def _fill_selected_candidate_metadata(self) -> None:
        for commit, cand in list(self.candidates.items()):
            if cand.date is None:
                cand.date = _commit_timestamp_cached(self.repo_path, commit)
            if not cand.changed_files:
                cand.changed_files = list(_changed_files_cached(self.repo_path, commit))[:48]

    def _prune_low_specificity_standalone_chains(self) -> None:
        dropped: List[str] = []
        for chain_id in list(self.chain_commits):
            anchor = self.anchors_by_chain.get(chain_id)
            if not anchor:
                continue
            if anchor.kind in {"del", "context"}:
                continue
            lane_names = {lane for commit in self.chain_commits.get(chain_id, set()) for lane in self.candidates.get(commit, ProvenanceCandidate(commit=commit)).lanes}
            if lane_names & NEW_RECALL_LANES:
                continue
            if _symbol_specificity(anchor.symbol) >= _env_int("CAUSALWITNESS_PROVENANCE_SYMBOL_SPECIFICITY_MIN", 8):
                continue
            if anchor.kind == "host":
                continue
            self.chain_commits.pop(chain_id, None)
            dropped.append(chain_id)
        if dropped:
            self._remove_dropped_chains_from_candidates(set(dropped))
            self.diagnostics["low_specificity_chains_dropped"] = dropped[:80]

    def _prune_chains_per_file(self) -> None:
        limit = _env_int("CAUSALWITNESS_PROVENANCE_MAX_CHAINS_PER_FILE", 0)
        if limit <= 0:
            return
        chains_by_file: Dict[str, List[Tuple[int, str]]] = {}
        for chain_id in list(self.chain_commits):
            anchor = self.anchors_by_chain.get(chain_id)
            if not anchor:
                continue
            priority = _chain_score(chain_id, self.chain_commits.get(chain_id, set()), anchor, self.candidates, self._chain_focus_symbols())
            if anchor.symbol in set(self.recall_operation_symbols or []):
                priority += 1000 - min(100, 10 * list(self.recall_operation_symbols or []).index(anchor.symbol))
            chains_by_file.setdefault(anchor.file, []).append((priority, chain_id))
        dropped: List[str] = []
        for _file, rows in chains_by_file.items():
            rows.sort(key=lambda item: (-item[0], item[1]))
            for _, chain_id in rows[limit:]:
                self.chain_commits.pop(chain_id, None)
                dropped.append(chain_id)
        if dropped:
            keep_chains = set(self.chain_commits)
            for commit, cand in list(self.candidates.items()):
                cand.chain_ids = [cid for cid in cand.chain_ids if cid in keep_chains]
                if not cand.chain_ids and cand.chain_id not in keep_chains:
                    self.candidates.pop(commit, None)
            self.diagnostics["chain_cap_dropped"] = dropped[:80]

    def _prune_total_chains(self) -> None:
        limit = _env_int("CAUSALWITNESS_PROVENANCE_MAX_CHAINS_PER_TASK", 0)
        if limit <= 0 or len(self.chain_commits) <= limit:
            return
        rows = []
        for chain_id, commits in self.chain_commits.items():
            anchor = self.anchors_by_chain.get(chain_id)
            score = _chain_score(chain_id, commits, anchor, self.candidates, self._chain_focus_symbols())
            if anchor and anchor.symbol in set(self.recall_operation_symbols or []):
                score += 1000 - min(100, 10 * list(self.recall_operation_symbols or []).index(anchor.symbol))
            rows.append((score, chain_id))
        rows.sort(key=lambda item: (-item[0], item[1]))
        keep = {chain_id for _, chain_id in rows[:limit]}
        dropped = [chain_id for _, chain_id in rows[limit:]]
        for chain_id in dropped:
            self.chain_commits.pop(chain_id, None)
        self._remove_dropped_chains_from_candidates(set(dropped))
        self.diagnostics["task_chain_cap"] = {"limit": limit, "kept": sorted(keep), "dropped": dropped[:80], "before": len(rows)}

    def _remove_dropped_chains_from_candidates(self, dropped: Set[str]) -> None:
        keep_chains = set(self.chain_commits)
        for commit, cand in list(self.candidates.items()):
            cand.chain_ids = [cid for cid in cand.chain_ids if cid in keep_chains]
            if cand.chain_id in dropped:
                cand.chain_id = cand.chain_ids[0] if cand.chain_ids else ""
            if not cand.chain_ids and (not cand.chain_id or cand.chain_id in dropped):
                self.candidates.pop(commit, None)

    def _build_chains(self) -> List[ProvenanceChain]:
        chains: List[ProvenanceChain] = []
        for chain_id, commits in sorted(self.chain_commits.items()):
            anchor = self.anchors_by_chain.get(chain_id) or Anchor(kind="host", symbol=chain_id, file="")
            ordered = _sort_commits_ancestry(self.repo_path, list(commits), self.fix_parent, paths=[anchor.file] if anchor.file else None)
            degraded = bool(anchor.degraded or any(self.candidates[c].degraded for c in ordered if c in self.candidates))
            chains.append(ProvenanceChain(chain_id=chain_id, anchor=anchor, commits=ordered, degraded=degraded))
        chains.sort(key=lambda chain: (-_chain_score(chain.chain_id, set(chain.commits or []), chain.anchor, self.candidates, self._chain_focus_symbols()), chain.chain_id))
        return chains

    def _chain_focus_symbols(self) -> List[str]:
        return _dedupe_strings(list(self.focus_symbols or []) + list(self.recall_operation_symbols or []))


def build_provenance_net(
    repo_path: str,
    fix_instance: FixInstance,
    *,
    top_k: int = 16,
    extra_anchor_symbols: Optional[Sequence[str]] = None,
    focus_loci: Optional[Dict[str, Any]] = None,
    seed_only: bool = False,
    recall_route: str = "auto",
    change_type: str = "unknown",
) -> ProvenanceNetResult:
    return _NetBuilder(
        repo_path,
        fix_instance,
        top_k=top_k,
        extra_anchor_symbols=extra_anchor_symbols,
        focus_loci=focus_loci,
        seed_only=seed_only,
        recall_route=recall_route,
        change_type=change_type,
    ).build()


def provenance_candidates_to_origins(net: ProvenanceNetResult) -> List[CandidateOrigin]:
    origins: List[CandidateOrigin] = []
    for cand in sorted(net.candidates or [], key=lambda c: (c.ancestry_rank, -c.lane_reliability, c.commit)):
        origins.append(
            CandidateOrigin(
                commit=cand.commit,
                date=cand.date,
                subject="",
                changed_files=list(cand.changed_files or []),
                score=float(cand.lane_reliability or 0),
                retrieval_sources=list(cand.lanes or []),
                evidence={
                    "provenance_labels": list(cand.provenance_labels or []),
                    "evidence_anchor": dict(cand.evidence_anchor or {}),
                    "chain_id": cand.chain_id,
                    "chain_ids": list(cand.chain_ids or []),
                    "ancestry_rank": cand.ancestry_rank,
                    "degraded": cand.degraded,
                    "lane_reliability": cand.lane_reliability,
                    "recall_identity_policy": "activation-aware reliable git provenance fact only; no relation gate",
                },
            )
        )
    return origins


def extract_anchors(
    repo_path: str,
    fix_instance: FixInstance,
    hunks: Sequence[PatchHunk],
    *,
    extra_symbols: Optional[Sequence[str]] = None,
    focus_loci: Optional[Dict[str, Any]] = None,
    seed_only: bool = False,
) -> List[Anchor]:
    anchors: List[Anchor] = []
    seen: Set[Tuple[str, str, str, Optional[Tuple[int, int]], str]] = set()
    focus_symbols = _focus_symbols(extra_symbols or [])
    focus_loci = focus_loci if isinstance(focus_loci, dict) else {}
    parent_cache: Dict[str, str] = {}
    child_cache: Dict[str, str] = {}
    for idx, hunk in enumerate(hunks or []):
        file_path = str(getattr(hunk, "file_path", "") or "")
        if not _is_source(file_path):
            continue
        parent = parent_cache.setdefault(file_path, git_utils.read_file_at_commit(repo_path, fix_instance.base_commit, file_path) or "")
        child = child_cache.setdefault(file_path, git_utils.read_file_at_commit(repo_path, fix_instance.patched_commit, file_path) or "")
        parent_ids = _identifier_set(parent)
        host = str(getattr(hunk, "function", None) or "").strip()
        host_degraded = False
        if not host:
            host, host_degraded = _infer_host_symbol(parent or child, hunk.old_start or hunk.new_start or 1, file_path)
        if not host:
            host = _file_symbol(file_path)
            host_degraded = True
        locus_evidence = {"locus_function": host, "host_symbol": host}
        _append_anchor(anchors, seen, Anchor(kind="host", symbol=host, file=file_path, line_range=_hunk_line_range(hunk, old=True), hunk_index=idx, degraded=host_degraded, evidence={"source": "seed_hunk_host", **locus_evidence}))
        for line_no, line_text in zip(list(hunk.deleted_line_numbers or []), list(hunk.deleted_lines or [])):
            norm = normalize_line_identity(line_text)
            if not norm:
                continue
            symbol = _main_symbol(line_text) or host or _file_symbol(file_path)
            if _generic_macro_or_constant(symbol):
                symbol = host or _file_symbol(file_path)
            _append_anchor(anchors, seen, Anchor(kind="del", symbol=symbol, file=file_path, line_range=(int(line_no), int(line_no)), text_norm=norm, hunk_index=idx, evidence={"line_text": line_text, "source": "deleted_or_modified_fix_line", **locus_evidence}))
        if seed_only:
            continue
        # P2 L-context-blame: unchanged context lines around the newly added guard
        # that still reference operation O in parent(F).
        for symbol in focus_symbols:
            for line_no, text in zip(list(hunk.context_line_numbers or []), list(hunk.context_lines or [])):
                if _line_mentions_symbol(text, symbol):
                    _append_anchor(anchors, seen, Anchor(kind="context", symbol=symbol, file=file_path, line_range=(int(line_no), int(line_no)), text_norm=normalize_line_identity(text), hunk_index=idx, evidence={"line_text": text, "source": "context_line_references_operation_O", **locus_evidence}))
        # Admit only S1 operation symbols to A_ref.
        for symbol in focus_symbols:
            if symbol in parent_ids or symbol in _identifier_set(child):
                line_range = _hunk_line_range(hunk, old=False)
                _append_anchor(anchors, seen, Anchor(kind="ref", symbol=symbol, file=file_path, line_range=line_range, hunk_index=idx, evidence={"source": "S1_operation_symbol_in_fix_locus", **locus_evidence}))
    if not seed_only:
        _append_locus_anchors(repo_path, fix_instance, anchors, seen, focus_symbols, focus_loci)
    return _coalesce_adjacent_locus_anchors(anchors)


def _append_locus_anchors(repo_path: str, fix_instance: FixInstance, anchors: List[Anchor], seen: Set[Tuple[str, str, str, Optional[Tuple[int, int]], str]], focus_symbols: Sequence[str], focus_loci: Dict[str, Any]) -> None:
    locus_files = [p for p in list(focus_loci.get("locus_files") or []) if _is_source(str(p))]
    locus_functions = [str(v) for v in list(focus_loci.get("locus_functions") or []) if str(v).strip()]
    line_ranges = [row for row in list(focus_loci.get("locus_line_ranges") or []) if isinstance(row, dict)]
    for row in line_ranges[:16]:
        file_path = str(row.get("file") or "")
        if not _is_source(file_path):
            continue
        symbol = str(row.get("symbol") or (focus_symbols[0] if focus_symbols else _file_symbol(file_path)))
        try:
            start, end = int(row.get("start") or row.get("line_start") or 0), int(row.get("end") or row.get("line_end") or 0)
        except Exception:
            start = end = 0
        host, host_degraded = _infer_host_symbol(git_utils.read_file_at_commit(repo_path, fix_instance.base_commit, file_path) or "", start or 1, file_path)
        _append_anchor(anchors, seen, Anchor(kind="locus", symbol=symbol, file=file_path, line_range=(start, end) if start > 0 and end >= start else None, degraded=host_degraded, evidence={"source": "S1_locus_line_range", "locus_function": host or symbol, "host_symbol": host}))
    search_files = _dedupe_strings(locus_files + [a.file for a in anchors if a.kind in {"host", "del", "context", "ref"}] + list(fix_instance.changed_files or []))
    for symbol in focus_symbols:
        candidate_files = _dedupe_strings(_files_containing_symbol(repo_path, fix_instance.base_commit, symbol, search_files) + locus_files + search_files[:2])
        for file_path in candidate_files[: _env_int("CAUSALWITNESS_PROVENANCE_LOCUS_FILES_PER_SYMBOL", 4)]:
            if not _is_source(file_path):
                continue
            content = git_utils.read_file_at_commit(repo_path, fix_instance.base_commit, file_path) or ""
            for start, end in _symbol_line_ranges(content, symbol)[: _env_int("CAUSALWITNESS_PROVENANCE_LOCUS_RANGES_PER_FILE", 3)]:
                host, host_degraded = _infer_host_symbol(content, start, file_path)
                _append_anchor(anchors, seen, Anchor(kind="locus", symbol=symbol, file=file_path, line_range=(start, end), degraded=host_degraded, evidence={"source": "S1_operation_symbol_locus_search", "locus_function": host or symbol, "host_symbol": host}))
    for fn in locus_functions[:12]:
        for file_path in search_files[:8]:
            if _is_source(file_path):
                _append_anchor(anchors, seen, Anchor(kind="locus", symbol=fn, file=file_path, line_range=None, evidence={"source": "S1_locus_function", "locus_function": fn, "host_symbol": fn}))


def normalize_line_identity(line: str) -> str:
    return fix_ast.normalize_line_identity(line)


def structural_line_identity(line: str) -> str:
    # Single typed level-2 identity across the package: tree-sitter statement
    # role and node shape from fix_ast, not regex text abstraction.
    return fix_ast.structural_signature(str(line or ""))


def _vszz_line_map_earliest(*, repo_path: str, start_commit: str, file_path: str, line_text: str, anchor_symbol: str) -> Tuple[str, bool, List[Dict[str, Any]]]:
    current = start_commit
    current_file = file_path
    exact = normalize_line_identity(line_text)
    structural = structural_line_identity(line_text)
    degraded = False
    trace: List[Dict[str, Any]] = [{"commit": current, "file": current_file, "event": "start_blame"}]
    for _ in range(_env_int("CAUSALWITNESS_PROVENANCE_LINE_MAP_STEPS", 24)):
        parent = git_utils.get_first_parent(repo_path, current)
        if not parent:
            trace.append({"commit": current, "event": "history_boundary"})
            break
        content, resolved, info = git_utils.read_source_file_at_commit(repo_path, parent, current_file, expected_symbols=[anchor_symbol] if anchor_symbol else None)
        if not content or not resolved:
            # Rename/migration bridge: search structurally in the parent tree when
            # the exact old path is gone.  Unique structural match is reliable
            # enough to continue; ambiguity degrades and stops.
            found = _structural_search_at_commit(repo_path, parent, current_file, structural, expected_symbol=anchor_symbol)
            if found and not found.get("ambiguous"):
                resolved = str(found.get("file") or current_file)
                content = git_utils.read_file_at_commit(repo_path, parent, resolved) or ""
                trace.append({"commit": parent, "event": "rename_boundary_structural_bridge", "file": resolved, "line": found.get("line")})
            else:
                degraded = True
                trace.append({"commit": parent, "file": current_file, "event": "parent_file_unobserved_or_ambiguous_structural_bridge", "info": info, "bridge": found})
                break
        lines = content.splitlines()
        matches = [idx + 1 for idx, text in enumerate(lines) if normalize_line_identity(text) == exact]
        mode = "exact"
        if not matches and structural:
            matches = [idx + 1 for idx, text in enumerate(lines) if structural_line_identity(text) == structural]
            mode = "structural_alpha"
        if len(matches) > 1:
            degraded = True
            trace.append({"commit": parent, "file": resolved, "event": "ambiguous_line_map", "match_count": len(matches), "mode": mode})
            break
        if not matches:
            trace.append({"commit": parent, "file": resolved, "event": "line_not_found", "mode": mode})
            break
        line_no = matches[0]
        blame = git_utils.blame_lines(repo_path, parent, resolved, line_no, line_no)
        if not blame:
            degraded = True
            trace.append({"commit": parent, "file": resolved, "event": "blame_unobserved", "line": line_no})
            break
        earlier = blame[0]
        if earlier == current:
            trace.append({"commit": current, "event": "fixed_point", "parent": parent, "line": line_no})
            break
        trace.append({"from": current, "to": earlier, "parent": parent, "file": resolved, "line": line_no, "mode": mode})
        current = earlier
        current_file = resolved
        exact = normalize_line_identity(lines[line_no - 1])
        structural = structural_line_identity(lines[line_no - 1])
    return current, degraded, trace


def _internal_recall_floor(top_k: int) -> int:
    return max(int(top_k or 16), _env_int("CAUSALWITNESS_RECALL_INTERNAL_FLOOR", 24))


def _escalation_recall_floor(top_k: int) -> int:
    # Stop tier escalation once the visible pool has enough valid candidates.
    return max(1, _env_int("CAUSALWITNESS_RECALL_ESCALATION_FLOOR", int(top_k or 16)))


def _recall_change_type(change_type: str) -> str:
    text = str(change_type or "").strip().lower()
    if text in {"delete", "del_only", "delete_only"}:
        return "delete"
    if text == "add_only":
        return "add_only"
    if text == "mixed":
        return "mixed"
    return text or "unknown"


def _rank_recall_terms(values: Sequence[Any]) -> List[str]:
    terms = _dedupe_strings(str(v or "").strip() for v in values or [])
    terms = [term for term in terms if _useful_symbol(term, require_specific=True)]
    return sorted(terms, key=lambda term: (-_recall_term_score(term), len(term), term))


def _recall_term_score(term: str) -> int:
    score = _symbol_specificity(term)
    lower = str(term or "").lower()
    if any(root in lower for root in ("check", "valid", "verify", "read", "write", "copy", "alloc", "free", "release", "lock", "bound", "limit", "size", "len", "count", "mode")):
        score += 8
    if str(term or "").isupper():
        score -= 20
    if lower in {"inode", "file", "page", "mapping", "writeback_control", "address_space", "buffer_head"}:
        score -= 30
    return score


def _discovery_seed_terms(profile: Dict[str, Any]) -> List[str]:
    patch_symbols = profile.get("patch_symbols") if isinstance(profile.get("patch_symbols"), dict) else {}
    primary = [term for term in list(profile.get("operation_symbols") or []) if _useful_symbol(term, require_specific=True)]
    secondary = _rank_recall_terms(list(patch_symbols.get("added_calls") or []) + list(patch_symbols.get("context_calls") or []))
    if profile.get("change_type") == "add_only":
        terms = _dedupe_strings(primary + secondary)
    else:
        terms = _rank_recall_terms(_dedupe_strings(primary + secondary))
    return [term for term in terms if not _term_too_broad_for_discovery(term)]


def _lineage_seed_terms(profile: Dict[str, Any]) -> List[str]:
    patch_symbols = profile.get("patch_symbols") if isinstance(profile.get("patch_symbols"), dict) else {}
    if profile.get("change_type") == "add_only":
        return [term for term in list(profile.get("operation_symbols") or []) if _useful_symbol(term, require_specific=True)]
    else:
        terms = (
            list(profile.get("operation_symbols") or [])
            + list(patch_symbols.get("added_calls") or [])
            + list(patch_symbols.get("context_calls") or [])
        )
    return _rank_recall_terms(terms)


def _term_too_broad_for_discovery(term: str) -> bool:
    text = str(term or "")
    lower = text.lower()
    if lower in {"inode", "file", "page", "mapping", "data", "buffer", "writeback_control", "address_space"}:
        return True
    if text.isupper() and len(text) <= 14:
        return True
    return False


def _grep_files_for_discovery_term(
    repo_path: str,
    commit: str,
    term: str,
    *,
    max_count: int,
    generic_cutoff: int,
) -> Tuple[List[str], bool]:
    probe_limit = max(1, min(max_count, int(generic_cutoff or 0) + 1))
    hits = _grep_files_repo_wide_at_commit(repo_path, commit, term, max_count=probe_limit)
    source_hits = [p for p in hits if _is_source(p) and not _is_test_path(p)]
    generic = len(source_hits) > max(0, int(generic_cutoff or 0))
    if generic:
        return source_hits, True
    if len(source_hits) >= max_count:
        return source_hits[:max_count], False
    return source_hits, False


def _grep_files_repo_wide_at_commit(repo_path: str, commit: str, term: str, *, max_count: int) -> List[str]:
    """Repository-wide fixed-string grep at a snapshot, independent of scope."""

    if not commit or not term or max_count <= 0:
        return []
    try:
        output = git_utils.run_git(repo_path, ["grep", "-l", "--fixed-strings", "-e", term, commit], check=False)
    except Exception:
        return []
    prefix = f"{commit}:"
    files: List[str] = []
    for raw in output.splitlines():
        path = raw.strip()
        if not path:
            continue
        if path.startswith(prefix):
            path = path[len(prefix):]
        if path and path not in files:
            files.append(path)
        if len(files) >= max_count:
            break
    return files


def _rank_discovered_paths(hits: Sequence[str], fix_dirs: Sequence[str], fix_files: Sequence[str], term: str) -> List[str]:
    fix_basenames = {os.path.basename(f) for f in fix_files or []}
    scored: List[Tuple[float, int, str]] = []
    term_parts = set(_term_parts(term))
    for path in hits or []:
        dirname = os.path.dirname(path)
        dir_aff = max((_dir_affinity(dirname, d) for d in fix_dirs or []), default=0.0)
        basename = os.path.basename(path)
        same_tail = 0.0 if _common_source_basename(basename) else (1.0 if basename in fix_basenames else 0.0)
        path_parts = set(_term_parts(path.replace("/", "_")))
        term_aff = 0.35 if term_parts & path_parts else 0.0
        scored.append((-(dir_aff + same_tail + term_aff), len(path), path))
    scored.sort()
    return [path for _score, _length, path in scored]


def _common_source_basename(basename: str) -> bool:
    text = str(basename or "").lower()
    if text in {"inode.c", "file.c", "main.c", "core.c", "dev.c", "init.c", "util.c", "utils.c", "common.c", "helper.c"}:
        return True
    stem = os.path.splitext(text)[0]
    return stem in {"inode", "file", "main", "core", "dev", "init", "util", "utils", "common", "helper"}


def _lineage_paths_for_term(
    repo_path: str,
    commit: str,
    term: str,
    paths: Sequence[str],
    discovery_path_terms: Dict[str, List[str]],
    *,
    max_paths: int,
) -> List[str]:
    scored: List[Tuple[int, str]] = []
    for path in _dedupe_strings(paths or []):
        score = 0
        if term in set(discovery_path_terms.get(path) or []):
            score += 100
        try:
            content = git_utils.read_file_at_commit(repo_path, commit, path) or ""
        except Exception:
            content = ""
        if content and _line_mentions_symbol(content, term):
            score += 50
        if path.endswith((".c", ".cc", ".cpp", ".cxx", ".java")):
            score += 30
        elif path.endswith((".h", ".hh", ".hpp")):
            score -= 15
        if path in set(discovery_path_terms):
            score += 70 if path.endswith((".c", ".cc", ".cpp", ".cxx", ".java")) else 10
        if score > 0:
            scored.append((-score, path))
    scored.sort()
    return [path for _score, path in scored[: max(1, int(max_paths or 1))]]


@lru_cache(maxsize=1024)
def _source_tree_paths(repo_path: str, commit: str) -> Tuple[str, ...]:
    try:
        output = git_utils.run_git(repo_path, ["ls-tree", "-r", "--name-only", commit], check=False)
    except Exception:
        return tuple()
    return tuple(p for p in output.splitlines() if _is_source(p) and not _is_test_path(p))


def _subsystem_paths_for_terms(repo_path: str, commit: str, terms: Sequence[str], *, limit: int) -> List[str]:
    parts = _bridge_path_parts(terms)
    if not parts:
        return []
    scored: List[Tuple[int, int, str]] = []
    for path in _source_tree_paths(repo_path, commit):
        path_parts = set(_term_parts(path.replace("/", "_")))
        base = os.path.basename(path).lower()
        score = 0
        for part in parts:
            if part in path_parts or part in base:
                score += 60
            for alias in _bridge_aliases(part):
                if alias in path_parts or alias in base:
                    score += 45
        if "/mm/" in f"/{path}" or path.startswith("mm/"):
            score += 8
        if path.endswith((".c", ".cc", ".cpp", ".cxx", ".java")):
            score += 10
        if score > 0:
            scored.append((-score, len(path), path))
    scored.sort()
    return [path for _score, _length, path in scored[: max(0, int(limit or 0))]]


def _bridge_path_parts(terms: Sequence[str]) -> List[str]:
    out: List[str] = []
    for term in terms or []:
        for part in _term_parts(term):
            if len(part) < 5:
                continue
            if part in {"control", "writepage", "generic", "block", "buffer", "dirty"}:
                continue
            out.append(part)
            if part == "fdatawrite":
                out.append("writeback")
    return _dedupe_strings(out)[:8]


def _bridge_aliases(part: str) -> List[str]:
    aliases = {
        "writeback": ["wb", "backing", "bdi"],
        "fdatawrite": ["writeback", "wb"],
        "filemap": ["mapping", "page"],
        "page": ["folio"],
        "dirty": ["writeback", "wb"],
    }
    return aliases.get(str(part or "").lower(), [])


def _abstraction_bridge_terms_from_paths(
    repo_path: str,
    commit: str,
    paths: Sequence[str],
    seed_terms: Sequence[str],
    *,
    limit: int,
) -> List[str]:
    bridge_parts = set(_bridge_path_parts(seed_terms))
    aliases = set()
    for part in bridge_parts:
        aliases.update(_bridge_aliases(part))
    wanted = bridge_parts | aliases
    if "writeback" in bridge_parts or "wb" in aliases:
        wanted.update({"inode", "wb", "bdi", "backing"})
    scored: Dict[str, int] = {}
    for path in paths or []:
        content = git_utils.read_file_at_commit(repo_path, commit, path) or ""
        if not content:
            continue
        for symbol in _symbols_from_lines(content.splitlines()):
            if not _useful_symbol(symbol, require_specific=True):
                continue
            if symbol in set(seed_terms):
                continue
            lower = symbol.lower()
            parts = set(_term_parts(symbol))
            score = _symbol_specificity(symbol)
            if parts & wanted:
                score += 40
            if any(alias and alias in lower for alias in wanted):
                score += 24
            if re.search(r"\b(?:inode|file|page|mapping)_(?:to|attach|detach)_", lower) or re.search(r"_(?:to|attach|detach)_(?:wb|bdi)\b", lower):
                score += 80
            if lower.startswith(("locked_", "unlocked_")):
                score -= 35
            if len(symbol) > 30:
                score -= 20
            if lower.startswith(("trace_", "debug_", "sysctl_")) or symbol.isupper():
                score -= 30
            if score >= _env_int("CAUSALWITNESS_RECALL_ABSTRACTION_TERM_SCORE_MIN", 28):
                scored[symbol] = max(scored.get(symbol, 0), score)
    ranked = sorted(scored.items(), key=lambda item: (-item[1], len(item[0]), item[0]))
    return [term for term, _score in ranked[: max(0, int(limit or 0))]]


def _derived_abstraction_bridge_terms(terms: Sequence[str]) -> List[str]:
    """Derive concise provider/API atoms from wrapper helper names.

    The bridge is a recall-only git-fact lane.  Long wrappers such as
    ``inode_to_wb_and_lock_list`` often appear after the true API birth, while
    the shorter provider atom (``inode_to_wb``) points at the inducing
    subsystem transition.  This function performs only lexical shortening; the
    resulting terms still have to produce a bounded git pickaxe fact.
    """

    derived: List[str] = []
    for term in terms or []:
        text = str(term or "").strip()
        if not text:
            continue
        stripped = text.lstrip("_")
        if stripped and stripped != text and _useful_symbol(stripped, require_specific=True):
            derived.append(stripped)
        for marker in ("_and_", "_with_", "_locked", "_unlocked", "_is_", "_has_"):
            if marker in stripped:
                base = stripped.split(marker, 1)[0]
                if _useful_symbol(base, require_specific=True):
                    derived.append(base)
        parts = stripped.split("_")
        for width in (3, 4):
            if len(parts) >= width:
                if parts[width - 1] in {"and", "with", "is", "has", "or"}:
                    continue
                base = "_".join(parts[:width])
                if _useful_symbol(base, require_specific=True):
                    derived.append(base)
        # Frequent Linux provider naming: object_to_provider / object_attach_provider.
        m = re.match(r"^([A-Za-z0-9]+_(?:to|attach|detach)_[A-Za-z0-9]+)", stripped)
        if m and _useful_symbol(m.group(1), require_specific=True):
            derived.append(m.group(1))
    return _dedupe_strings(derived)


def _augment_abstraction_bridge_paths(
    repo_path: str,
    commit: str,
    subsystem_paths: Sequence[str],
    seed_terms: Sequence[str],
    *,
    limit: int,
) -> List[str]:
    """Pick a small, exact path set for abstraction lineage pickaxe.

    The general discovery tier must not guess by basename.  The abstraction
    bridge is different: it already has a subsystem signal from patch-side
    provider calls, so we may add a few exact provider/header paths whose names
    share the same bridge parts.  We deliberately return files, not directories,
    to avoid the expensive and noisy ``fs``/``mm`` directory expansion.
    """

    cap = max(0, int(limit or 0))
    if cap <= 0:
        return []
    existing = set(_source_tree_paths(repo_path, commit))
    parts = set(_bridge_path_parts(seed_terms))
    aliases: Set[str] = set()
    for part in parts:
        aliases.update(_bridge_aliases(part))
    wanted = parts | aliases
    preferred: List[str] = []
    if wanted & {"writeback", "wb", "backing", "bdi", "fdatawrite", "filemap", "dirty"}:
        preferred.extend(
            [
                "mm/page-writeback.c",
                "fs/fs-writeback.c",
                "fs/inode.c",
                "include/linux/backing-dev.h",
                "include/linux/backing-dev-defs.h",
                "include/linux/writeback.h",
                "include/linux/fs.h",
                "include/linux/pagemap.h",
            ]
        )
    ranked = _dedupe_strings(list(subsystem_paths or []) + [path for path in preferred if path in existing])
    if len(ranked) < cap and wanted:
        scored: List[Tuple[int, int, str]] = []
        for path in existing:
            if path in set(ranked):
                continue
            path_parts = set(_term_parts(path.replace("/", "_")))
            base = os.path.basename(path).lower()
            score = 0
            for token in wanted:
                if token in path_parts or token in base:
                    score += 40
            if path.startswith("include/"):
                score += 8
            if path.startswith(("fs/", "mm/")):
                score += 6
            if score > 0:
                scored.append((-score, len(path), path))
        scored.sort()
        ranked.extend(path for _score, _length, path in scored[: max(0, cap - len(ranked))])
    return _dedupe_strings(ranked)[:cap]


def _dir_affinity(path_dir: str, fix_dir: str) -> float:
    left = [p for p in str(path_dir or "").split("/") if p]
    right = [p for p in str(fix_dir or "").split("/") if p]
    if not left or not right:
        return 0.0
    common = 0
    for a, b in zip(left, right):
        if a != b:
            break
        common += 1
    if common:
        return min(1.0, common / float(max(len(left), len(right))))
    if set(left) & set(right):
        return 0.25
    return 0.0


def _term_parts(text: str) -> List[str]:
    parts = [p.lower() for p in re.split(r"[^A-Za-z0-9]+|_", str(text or "")) if len(p) >= 3]
    return _dedupe_strings(parts)


def _locus_anchor_from_site(repo_path: str, commit: str, site: Dict[str, Any], symbol: str) -> Optional[Anchor]:
    file_path = str(site.get("file") or "")
    try:
        line_no = int(site.get("line") or 0)
    except Exception:
        line_no = 0
    text = str(site.get("text") or "")
    if not file_path or line_no <= 0:
        return None
    content = git_utils.read_file_at_commit(repo_path, commit, file_path) or ""
    host, host_degraded = _infer_host_symbol(content, line_no, file_path)
    return Anchor(
        kind="locus",
        symbol=symbol,
        file=file_path,
        line_range=(line_no, line_no),
        text_norm=normalize_line_identity(text),
        degraded=host_degraded,
        evidence={
            "source": "snapshot_discovery_definition_site",
            "locus_function": host or symbol,
            "host_symbol": host or symbol,
            "definition_line": line_no,
        },
    )


def _path_host_anchor(path: str, symbol: str) -> Anchor:
    host = symbol if _useful_symbol(symbol, require_specific=True) else _file_symbol(path)
    return Anchor(
        kind="host",
        symbol=host,
        file=path,
        evidence={"source": "snapshot_discovery_path_host", "locus_function": host, "host_symbol": host},
    )


def _cap_candidates(candidates: Dict[str, ProvenanceCandidate], chain_commits: Dict[str, Set[str]], k: int) -> Set[str]:
    all_commits = set(candidates)
    if len(all_commits) <= k:
        return all_commits
    protected: Set[str] = set()
    for commits in chain_commits.values():
        ordered = sorted((candidates[c] for c in commits if c in candidates), key=lambda item: item.ancestry_rank)
        if not ordered:
            continue
        # Protect the strongest candidate and one ancestry boundary per chain.
        best = max(ordered, key=_candidate_recall_score)
        protected.add(best.commit)
        earliest_birth = [item for item in ordered if _candidate_has_oldest_birth_fact(item)]
        if earliest_birth:
            protected.add(earliest_birth[0].commit)
        reliable = [item for item in ordered if set(item.lanes or []) & {"L2", "L1", "L1C", "L4"}]
        if reliable:
            protected.add(max(reliable, key=_candidate_recall_score).commit)
        elif len(ordered) <= 4:
            protected.add(ordered[0].commit)
    selected = set(
        item.commit
        for item in sorted((candidates[c] for c in protected if c in candidates), key=lambda cand: (-_candidate_recall_score(cand), cand.ancestry_rank, cand.commit))[:k]
    )
    room = max(0, k - len(selected))
    remaining = [c for c in candidates.values() if c.commit not in selected]
    remaining.sort(key=lambda item: (-_candidate_recall_score(item), item.ancestry_rank, item.commit))
    for item in remaining[:room]:
        selected.add(item.commit)
    return selected if selected else set(list(all_commits)[:k])


def _candidate_recall_score(candidate: ProvenanceCandidate) -> int:
    lanes = set(candidate.lanes or [])
    labels = " ".join(candidate.provenance_labels or [])
    anchor = candidate.evidence_anchor or {}
    score = int(candidate.lane_reliability or 0) * 100
    if lanes & {"L2", "L1", "L1C"}:
        score += 450
    if "L4" in lanes:
        score += 120
    if "L3" in lanes:
        score += 80
    if lanes & NEW_RECALL_LANES:
        score += 70
    if "line_map_history_boundary" in labels:
        score += 180
    if "snapshot_discovery:L2:" in labels or "snapshot_discovery_bounded_pickaxe" in labels:
        score += 90
    if "abstraction_bridge_oldest" in labels:
        score += 260
    if "structural_lineage_follow_oldest" in labels:
        score += 140
    elif "structural_lineage_oldest" in labels:
        score += 80
    if _candidate_has_oldest_birth_fact(candidate):
        score += 90
    symbol = str(anchor.get("symbol") or "")
    score += min(80, max(0, _symbol_specificity(symbol)) * 4)
    if _generic_macro_or_constant(symbol):
        score -= 120
    if candidate.degraded:
        score -= 45
    # Do not punish interior births: a discovery/pickaxe chain's true birth may
    # be neither newest nor oldest.  Only use ancestry rank as a weak tie-break
    # outside this score.
    return score


def _candidate_has_oldest_birth_fact(candidate: ProvenanceCandidate) -> bool:
    labels = " ".join(candidate.provenance_labels or [])
    return bool(
        "abstraction_bridge_oldest" in labels
        or "structural_lineage_follow_oldest" in labels
        or "structural_lineage_oldest" in labels
        or ":mode=oldest" in labels
        or "line_map_history_boundary" in labels
    )


def _chain_score(
    chain_id: str,
    commits: Set[str],
    anchor: Optional[Anchor],
    candidates: Dict[str, ProvenanceCandidate],
    focus_symbols: Sequence[str],
) -> int:
    anchor = anchor or Anchor(kind="host", symbol=chain_id, file="")
    lane_score = max((candidates[c].lane_reliability for c in commits if c in candidates), default=0) * 10
    specificity = max(_symbol_specificity(anchor.symbol), 0)
    focus = 0
    labels = " ".join(" ".join(candidates[c].provenance_labels or []) for c in commits if c in candidates)
    for sym in focus_symbols or []:
        if sym and (sym == anchor.symbol or sym in labels):
            focus = max(focus, 40 + min(20, _symbol_specificity(sym)))
    lane_names = {lane for c in commits if c in candidates for lane in candidates[c].lanes}
    specific_lane = 0
    if lane_names & {"L2", "L1", "L1C"}:
        specific_lane += 35
    if lane_names & NEW_RECALL_LANES:
        specific_lane += 10
    if "structural_lineage_follow_oldest" in labels:
        specific_lane += 45
    elif "structural_lineage_oldest" in labels:
        specific_lane += 20
    if "abstraction_bridge_oldest" in labels:
        specific_lane += 70
    if anchor.kind in {"del", "context"}:
        specific_lane += 20
    generic_penalty = 35 if _generic_macro_or_constant(anchor.symbol) else 0
    size_penalty = max(0, len(commits) - 8)
    return lane_score + specificity + focus + specific_lane - generic_penalty - size_penalty




def _sort_commits_ancestry(repo_path: str, commits: Sequence[str], fix_parent: str, paths: Optional[Sequence[str]] = None) -> List[str]:
    uniq = _dedupe_strings(commits)
    if len(uniq) <= 1:
        return uniq
    rank = _topo_rank_map(repo_path, fix_parent, uniq, paths=paths)
    dates = {c: git_utils.get_commit_timestamp(repo_path, c, "%ct") or 0 for c in uniq}
    return sorted(uniq, key=lambda c: (rank.get(c, 10**12), dates.get(c, 0), c))


def _topo_rank_map(repo_path: str, fix_parent: str, commits: Sequence[str], paths: Optional[Sequence[str]] = None) -> Dict[str, int]:
    wanted = set(commits or [])
    if not wanted or not fix_parent:
        return {}
    path_list = [p for p in _dedupe_strings(paths or []) if p]
    args = ["rev-list", "--topo-order", "--reverse", fix_parent]
    if path_list:
        args.append("--")
        args.extend(path_list[: _env_int("CAUSALWITNESS_PROVENANCE_RANK_PATH_LIMIT", 24)])
    try:
        proc = subprocess.run(["git", "-C", repo_path] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=max(1, _env_int("CAUSALWITNESS_PROVENANCE_RANK_TIMEOUT", 8)), check=False)
    except subprocess.TimeoutExpired:
        return {}
    rank: Dict[str, int] = {}
    for idx, line in enumerate((proc.stdout or b"").decode("utf-8", errors="replace").splitlines()):
        commit = line.strip()
        if commit in wanted and commit not in rank:
            rank[commit] = idx
            if len(rank) == len(wanted):
                break
    return rank


@lru_cache(maxsize=2048)
def _log_function_history_full(repo_path: str, rev: str, file_path: str, function_name: str, *, limit: int) -> Tuple[str, ...]:
    if not file_path or not function_name:
        return tuple()
    args = ["log", "--format=%H", "--no-merges", "-L", f":{function_name}:{file_path}", rev]
    if limit and limit > 0:
        args.insert(1, f"--max-count={int(limit)}")
    return tuple(_run_log_collect(repo_path, args, limit=limit, timeout_name="CAUSALWITNESS_PROVENANCE_REGION_TIMEOUT", default_timeout=12))


def _log_region_history(repo_path: str, rev: str, file_path: str, symbol: str, line_range: Optional[Sequence[int]], *, limit: int) -> List[str]:
    if not file_path:
        return []
    if symbol and _identifier(symbol):
        hits = _log_function_history_full(repo_path, rev, file_path, symbol, limit=limit)
        if hits:
            return hits
    if line_range and len(line_range) >= 2:
        try:
            start, end = int(line_range[0]), int(line_range[1])
        except Exception:
            start = end = 0
        if start > 0 and end >= start:
            args = ["log", "--format=%H", "--no-merges", "-L", f"{start},{end}:{file_path}", rev]
            if limit and limit > 0:
                args.insert(1, f"--max-count={int(limit)}")
            return _run_log_collect(repo_path, args, limit=limit, timeout_name="CAUSALWITNESS_PROVENANCE_REGION_TIMEOUT", default_timeout=12)
    return []


def _log_search_full_bounded(repo_path: str, term: str, rev: str, *, paths: Sequence[str], regex: bool, limit: int) -> List[str]:
    if not term:
        return []
    path_tuple = _dedupe_strings(paths or [])
    if not path_tuple and _env_bool("CAUSALWITNESS_GIT_REQUIRE_PATH_SCOPE_FOR_EXPENSIVE_SEARCH", True):
        return []
    args = ["log", "--format=%H", "--no-merges", ("-G" + term if regex else "-S" + term), rev]
    if path_tuple:
        args.append("--")
        args.extend(path_tuple[: _env_int("CAUSALWITNESS_PROVENANCE_PATH_SCOPE_LIMIT", 24)])
    return _run_log_collect(repo_path, args, limit=limit, timeout_name="CAUSALWITNESS_PROVENANCE_PICKAXE_FULL_TIMEOUT", default_timeout=12)


@lru_cache(maxsize=4096)
def _log_search_oldest_exact_paths_cached(
    repo_path: str,
    term: str,
    rev: str,
    paths: Tuple[str, ...],
    regex: bool,
    max_count: int,
    timeout_name: str,
    default_timeout: int,
) -> Tuple[str, ...]:
    if not term or not paths:
        return tuple()
    args = ["log", "--format=%H", "--no-merges", ("-G" + term if regex else "-S" + term), rev, "--"]
    args.extend(paths)
    hits = _run_log_collect(
        repo_path,
        args,
        limit=0,
        timeout_name=timeout_name,
        default_timeout=default_timeout,
    )
    oldest = list(reversed(hits))
    limit = max(0, int(max_count or 0))
    return tuple(oldest[:limit] if limit else oldest)


def _log_search_oldest_exact_paths(
    repo_path: str,
    term: str,
    rev: str,
    *,
    paths: Sequence[str],
    regex: bool,
    max_count: int,
    timeout_name: str,
    default_timeout: int,
) -> List[str]:
    path_tuple = tuple(_dedupe_strings(p for p in paths or [] if _is_source(str(p))))
    return list(
        _log_search_oldest_exact_paths_cached(
            repo_path,
            term,
            rev,
            path_tuple,
            bool(regex),
            int(max_count or 0),
            str(timeout_name or "CAUSALWITNESS_GIT_LOG_TIMEOUT_SECONDS"),
            int(default_timeout or 12),
        )
    )


@lru_cache(maxsize=4096)
def _log_search_oldest_follow(repo_path: str, term: str, rev: str, path: str, *, max_count: int) -> Tuple[str, ...]:
    if not term or not path:
        return tuple()
    args = ["log", "--format=%H", "--no-merges", "--follow", "-S" + term, rev, "--", path]
    hits = _run_log_collect(
        repo_path,
        args,
        limit=0,
        timeout_name="CAUSALWITNESS_RECALL_FOLLOW_PICKAXE_TIMEOUT",
        default_timeout=12,
    )
    oldest = list(reversed(hits))
    limit = max(0, int(max_count or 0))
    return tuple(oldest[:limit] if limit else oldest)


def _run_log_collect(repo_path: str, args: Sequence[str], *, limit: int, timeout_name: str, default_timeout: int) -> List[str]:
    try:
        proc = subprocess.run(["git", "-C", repo_path] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=max(1, _env_int(timeout_name, default_timeout)), check=False)
    except subprocess.TimeoutExpired:
        return []
    hits = _dedupe_strings(line.strip() for line in (proc.stdout or b"").decode("utf-8", errors="replace").splitlines() if re.fullmatch(r"[0-9a-fA-F]{40}", line.strip()))
    if not limit or len(hits) <= limit:
        return hits
    # git log returns newest -> oldest.  Keep newest, oldest, and evenly spaced
    # middle commits so modification/exposure activation transitions are not cut away.
    out: List[str] = []
    newest = hits[: max(1, limit // 4)]
    oldest = hits[-max(1, limit // 4):]
    mid_room = max(0, limit - len(newest) - len(oldest))
    mids: List[str] = []
    if mid_room:
        step = max(1, len(hits) // (mid_room + 1))
        for i in range(step, len(hits) - len(oldest), step):
            mids.append(hits[i])
            if len(mids) >= mid_room:
                break
    return _dedupe_strings(newest + mids + oldest)


def _blame_lines_with_copy_detection(repo_path: str, commit: str, file_path: str, start_line: int, end_line: int) -> List[str]:
    if start_line <= 0 or end_line < start_line:
        return []
    args = ["blame", "-C", "-C", "-C", "--porcelain", "-L", f"{start_line},{end_line}", commit, "--", file_path]
    try:
        proc = subprocess.run(["git", "-C", repo_path] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=max(1, _env_int("CAUSALWITNESS_GIT_BLAME_TIMEOUT_SECONDS", 10)), check=False)
    except subprocess.TimeoutExpired:
        return []
    commits: List[str] = []
    for line in (proc.stdout or b"").decode("utf-8", errors="replace").splitlines():
        if not line or line.startswith("\t"):
            continue
        parts = line.split()
        if len(parts) >= 4 and _looks_like_commit(parts[0]):
            commits.append(parts[0].lstrip("^"))
    return _dedupe_strings(commits)


def _structural_search_at_commit(repo_path: str, commit: str, old_file: str, structural: str, *, expected_symbol: str = "") -> Optional[Dict[str, Any]]:
    if not structural:
        return None
    dirname = os.path.dirname(old_file)
    paths = [dirname] if dirname else []
    try:
        files = git_utils.grep_files_at_commit(repo_path, commit, expected_symbol, paths=paths, max_count=24) if expected_symbol else []
    except Exception:
        files = []
    if not files:
        try:
            files = [p for p in git_utils.run_git(repo_path, ["ls-tree", "-r", "--name-only", commit] + (["--", dirname] if dirname else []), check=False).splitlines() if _is_source(p)][:80]
        except Exception:
            files = []
    matches: List[Dict[str, Any]] = []
    for file_path in files:
        content = git_utils.read_file_at_commit(repo_path, commit, file_path) or ""
        for idx, line in enumerate(content.splitlines(), start=1):
            if structural_line_identity(line) == structural:
                matches.append({"file": file_path, "line": idx})
                if len(matches) > 1:
                    return {"ambiguous": True, "match_count": len(matches)}
    return matches[0] if matches else None


def _log_file_creations(repo_path: str, rev: str, file_path: str, *, max_count: int) -> List[str]:
    args = ["log", "--format=%H", "--no-merges", "--diff-filter=A"]
    if _env_bool("CAUSALWITNESS_PROVENANCE_FOLLOW_FILE_CREATION", True):
        args.insert(3, "--follow")
    if max_count:
        args.append(f"--max-count={max_count}")
    args.extend([rev, "--", file_path])
    try:
        proc = subprocess.run(["git", "-C", repo_path] + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=max(1, _env_int("CAUSALWITNESS_PROVENANCE_FILE_CREATION_TIMEOUT", 4)), check=False)
    except subprocess.TimeoutExpired:
        return []
    return _dedupe_strings(line.strip() for line in (proc.stdout or b"").decode("utf-8", errors="replace").splitlines() if line.strip())


def _append_anchor(anchors: List[Anchor], seen: Set[Tuple[str, str, str, Optional[Tuple[int, int]], str]], anchor: Anchor) -> None:
    if not anchor.file or not anchor.symbol:
        return
    key = (anchor.kind, anchor.file, anchor.symbol, anchor.line_range, anchor.text_norm or "")
    if key in seen:
        return
    seen.add(key)
    anchors.append(anchor)


def _anchor_identity(anchor: Anchor) -> Tuple[str, str, str, Optional[Tuple[int, int]], str]:
    return (anchor.kind, anchor.file, anchor.symbol, anchor.line_range, anchor.text_norm or "")


def _dedupe_anchors(anchors: Sequence[Anchor]) -> List[Anchor]:
    out: List[Anchor] = []
    seen: Set[Tuple[str, str, str, Optional[Tuple[int, int]], str]] = set()
    for anchor in anchors or []:
        key = _anchor_identity(anchor)
        if key in seen:
            continue
        seen.add(key)
        out.append(anchor)
    return out


def _coalesce_adjacent_locus_anchors(anchors: Sequence[Anchor]) -> List[Anchor]:
    gap = _env_int("CAUSALWITNESS_PROVENANCE_REGION_MERGE_GAP", 8)
    if gap < 0:
        return list(anchors or [])
    passthrough: List[Anchor] = []
    groups: Dict[Tuple[str, str, str], List[Anchor]] = {}
    for anchor in anchors or []:
        if anchor.kind not in {"locus", "ref", "context"} or not anchor.line_range:
            passthrough.append(anchor)
            continue
        locus = str((anchor.evidence or {}).get("locus_function") or anchor.symbol or "").strip()
        groups.setdefault((anchor.kind, anchor.file, locus), []).append(anchor)
    merged: List[Anchor] = []
    for (_kind, _file, _locus), rows in groups.items():
        rows.sort(key=lambda a: (a.line_range[0] if a.line_range else 0, a.line_range[1] if a.line_range else 0, -_symbol_specificity(a.symbol)))
        current: Optional[Anchor] = None
        symbols: List[str] = []
        for anchor in rows:
            if current is None:
                current = copy.deepcopy(anchor)
                symbols = [anchor.symbol]
                continue
            assert current.line_range is not None and anchor.line_range is not None
            if anchor.line_range[0] <= current.line_range[1] + gap and anchor.chain_id == current.chain_id:
                current.line_range = (current.line_range[0], max(current.line_range[1], anchor.line_range[1]))
                current.degraded = bool(current.degraded or anchor.degraded)
                if anchor.symbol not in symbols:
                    symbols.append(anchor.symbol)
                if _symbol_specificity(anchor.symbol) > _symbol_specificity(current.symbol):
                    current.symbol = anchor.symbol
                current.evidence["merged_anchor_count"] = int(current.evidence.get("merged_anchor_count", 1)) + 1
                current.evidence["merged_symbols"] = _dedupe_strings(symbols)[:12]
            else:
                merged.append(current)
                current = copy.deepcopy(anchor)
                symbols = [anchor.symbol]
        if current is not None:
            merged.append(current)
    out = passthrough + merged
    out.sort(key=lambda a: (a.file, a.hunk_index, a.kind, a.line_range or (0, 0), a.symbol))
    return _dedupe_anchors(out)


def _anchor_evidence(anchor: Anchor) -> Dict[str, Any]:
    return {"kind": anchor.kind, "file": anchor.file, "symbol": anchor.symbol, "line_range": list(anchor.line_range) if anchor.line_range else None, "chain_id": anchor.chain_id, "degraded": anchor.degraded, "source": anchor.evidence.get("source")}


def _anchor_priority(anchor: Anchor) -> int:
    kind_score = {"locus": 100, "context": 90, "ref": 80, "del": 60, "host": 40}.get(anchor.kind, 10)
    return kind_score + min(40, _symbol_specificity(anchor.symbol))


def _hunk_line_range(hunk: PatchHunk, *, old: bool) -> Optional[Tuple[int, int]]:
    start = int(hunk.old_start if old else hunk.new_start)
    count = int(hunk.old_count if old else hunk.new_count)
    if start <= 0:
        return None
    return (start, max(start, start + max(1, count) - 1))


def _identifier_set(content: str) -> Set[str]:
    return {item for item in IDENT_RE.findall(content or "") if _useful_symbol(item)}


def _symbols_from_lines(lines: Sequence[str]) -> List[str]:
    symbols: List[str] = []
    for line in lines or []:
        for call in CALL_RE.findall(line or ""):
            if _useful_symbol(call):
                symbols.append(call)
        for ident in IDENT_RE.findall(line or ""):
            if _useful_symbol(ident):
                symbols.append(ident)
    symbols.sort(key=lambda s: (-_symbol_specificity(s), s))
    return _dedupe_strings(symbols)


def _main_symbol(line: str) -> str:
    calls = [c for c in CALL_RE.findall(line or "") if _useful_symbol(c)]
    if calls:
        return calls[-1]
    symbols = [s for s in IDENT_RE.findall(line or "") if _useful_symbol(s)]
    if not symbols:
        return ""
    symbols.sort(key=lambda s: (_symbol_specificity(s), len(s)))
    return symbols[-1]


def _symbol_line_ranges(content: str, symbol: str) -> List[Tuple[int, int]]:
    lines = (content or "").splitlines()
    ranges: List[Tuple[int, int]] = []
    for idx, line in enumerate(lines, start=1):
        if _line_mentions_symbol(line, symbol):
            ranges.append((max(1, idx - 3), min(len(lines), idx + 3)))
            if len(ranges) >= 8:
                break
    return ranges


def _infer_host_symbol(content: str, line_no: int, file_path: str) -> Tuple[str, bool]:
    local = _local_enclosing_function_name(content, line_no)
    if local:
        return local, False
    try:
        stmt = fix_ast.source_index(content or "", file_path).statement_at(int(line_no or 0))
        if stmt.host_function:
            return str(stmt.host_function), False
    except Exception:
        pass
    lines = (content or "").splitlines()
    idx = max(0, min(len(lines) - 1, int(line_no or 1) - 1)) if lines else 0
    for pos in range(idx, max(-1, idx - 160), -1):
        name = _function_name_from_header(lines[pos] if 0 <= pos < len(lines) else "")
        if name:
            return name, True
    return "", True


def _local_enclosing_function_name(content: str, line_no: int) -> str:
    lines = (content or "").splitlines()
    if not lines:
        return ""
    idx = max(0, min(len(lines) - 1, int(line_no or 1) - 1))
    depth = 0
    for pos in range(idx, max(-1, idx - 260), -1):
        text = lines[pos]
        # Count braces while walking upward from the target line.  A function
        # header is useful only when it encloses the target, not merely when it
        # is the previous top-level function.
        depth += text.count("}") - text.count("{")
        name = _function_name_from_header(text)
        if name and ("{" in text or _header_continues_to_open_brace(lines, pos)):
            if depth <= 0:
                return name
    return ""


def _header_continues_to_open_brace(lines: Sequence[str], pos: int) -> bool:
    for off in range(pos + 1, min(len(lines), pos + 8)):
        text = str(lines[off] or "").strip()
        if not text:
            continue
        if "{" in text:
            return True
        if text.endswith(";"):
            return False
    return False


def _function_name_from_header(line: str) -> str:
    text = str(line or "").strip()
    if "(" not in text or text.startswith(("if", "for", "while", "switch", "catch")):
        return ""
    before = text.split("(", 1)[0].replace("*", " ").strip()
    tokens = before.split()
    if not tokens:
        return ""
    name = tokens[-1].split("::")[-1]
    return name if _useful_symbol(name) else ""


def _host_calls_at_parent(repo_path: str, fix_parent: str, anchor: Anchor) -> List[str]:
    content = git_utils.read_file_at_commit(repo_path, fix_parent, anchor.file) or ""
    body = _extract_host_body(content, anchor.symbol, anchor.line_range[0] if anchor.line_range else None)
    return [call for call in _symbols_from_lines(body.splitlines()) if call != anchor.symbol]


def _extract_host_body(content: str, symbol: str, near_line: Optional[int]) -> str:
    if not content:
        return ""
    lines = content.splitlines()
    start_line = 0
    if symbol:
        pattern = re.compile(r"\b{0}\b\s*\(".format(re.escape(symbol)))
        order: Iterable[int] = range(len(lines))
        if near_line:
            idx = max(0, min(len(lines) - 1, int(near_line) - 1))
            order = list(range(idx, max(-1, idx - 160), -1)) + list(range(idx + 1, min(len(lines), idx + 160)))
        for pos in order:
            if pattern.search(lines[pos]):
                start_line = pos
                break
    start_offset = sum(len(line) + 1 for line in lines[:start_line])
    brace = content.find("{", start_offset, min(len(content), start_offset + 1200))
    if brace < 0:
        return "\n".join(lines[start_line:start_line + 80])
    depth = 0
    for idx in range(brace, len(content)):
        ch = content[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return content[start_offset:idx + 1]
    return content[start_offset:start_offset + 8000]


def _files_containing_symbol(repo_path: str, commit: str, symbol: str, paths: Sequence[str]) -> List[str]:
    scoped = _source_paths(paths)
    try:
        return [p for p in git_utils.grep_files_at_commit(repo_path, commit, symbol, paths=scoped, max_count=16) if _is_source(p)]
    except Exception:
        return []


def _definition_sites_for_symbol(repo_path: str, commit: str, symbol: str, *, paths: Sequence[str], limit: int) -> List[Dict[str, Any]]:
    if not _useful_symbol(symbol, require_specific=True):
        return []
    files = _files_containing_symbol(repo_path, commit, symbol, paths)[: max(1, limit * 3)]
    sites: List[Dict[str, Any]] = []
    for file_path in files:
        content = git_utils.read_file_at_commit(repo_path, commit, file_path) or ""
        if not content:
            continue
        lines = content.splitlines()
        for idx, line in enumerate(lines, start=1):
            if not _looks_like_definition_line(line, symbol):
                continue
            sites.append({"file": file_path, "line": idx, "text": line})
            break
        if len(sites) >= limit:
            break
    if sites:
        return sites
    # Fallback: if no definition-looking line is visible, use the first specific
    # occurrence as a bounded pickaxe anchor rather than scanning per candidate.
    for file_path in files[:limit]:
        content = git_utils.read_file_at_commit(repo_path, commit, file_path) or ""
        for idx, line in enumerate(content.splitlines(), start=1):
            if _line_mentions_symbol(line, symbol):
                sites.append({"file": file_path, "line": idx, "text": line, "first_occurrence_anchor": True})
                break
    return sites[:limit]


def _looks_like_definition_line(line: str, symbol: str) -> bool:
    return fix_ast.looks_like_definition_line(line, symbol)


def _operation_search_paths(changed_files: Sequence[str], focus_loci: Optional[Dict[str, Any]]) -> List[str]:
    paths: List[str] = []
    if isinstance(focus_loci, dict):
        paths.extend(str(p) for p in list(focus_loci.get("locus_files") or []) if _is_source(str(p)))
    for item in changed_files or []:
        text = str(item or "")
        if _is_source(text):
            paths.append(text)
            dirname = os.path.dirname(text)
            if dirname:
                paths.append(dirname)
    return _dedupe_strings(paths)[: _env_int("CAUSALWITNESS_PROVENANCE_PATH_SCOPE_LIMIT", 24)]


def _dependency_symbols(body: str, *, exclude: Set[str]) -> List[str]:
    symbols: List[str] = []
    text = body or ""
    # Prefer structural state/field/lock-like dependencies over arbitrary calls.
    for item in re.findall(r"(?:->|\.)\s*([A-Za-z_][A-Za-z0-9_]*)", text):
        if _useful_symbol(item, require_specific=True) and item not in exclude:
            symbols.append(item)
    for item in CALL_RE.findall(text):
        low = item.lower()
        if any(token in low for token in ("lock", "unlock", "state", "ref", "get", "put", "check", "valid")) and _useful_symbol(item, require_specific=True) and item not in exclude:
            symbols.append(item)
    for item in IDENT_RE.findall(text):
        low = item.lower()
        if any(token in low for token in ("lock", "state", "flag", "mode", "status", "refcnt", "count")) and _useful_symbol(item, require_specific=True) and item not in exclude:
            symbols.append(item)
    symbols.sort(key=lambda s: (-_symbol_specificity(s), s))
    return _dedupe_strings(symbols)


def _symbol_search_paths(file_path: str, changed_files: Sequence[str], focus_loci: Optional[Dict[str, Any]] = None) -> List[str]:
    paths = [file_path] if file_path else []
    if file_path and os.path.dirname(file_path):
        paths.append(os.path.dirname(file_path))
    if isinstance(focus_loci, dict):
        paths.extend(str(p) for p in list(focus_loci.get("locus_files") or []) if _is_source(str(p)))
    for item in changed_files or []:
        if _is_source(str(item)):
            paths.append(str(item))
    return _dedupe_strings(paths)[: _env_int("CAUSALWITNESS_PROVENANCE_PATH_SCOPE_LIMIT", 24)]


def _source_paths(paths: Sequence[Any]) -> List[str]:
    return _dedupe_strings(str(p) for p in paths or [] if _is_source(str(p)))


@lru_cache(maxsize=65536)
def _normalize_commit_cached(repo_path: str, commit: str) -> str:
    if _looks_like_commit(commit) and len(str(commit).strip().lstrip("^")) == 40:
        return str(commit).strip().lstrip("^")
    return git_utils.normalize_commit(repo_path, commit)


@lru_cache(maxsize=65536)
def _is_ancestor_cached(repo_path: str, ancestor: str, descendant: str) -> bool:
    return git_utils.is_ancestor(repo_path, ancestor, descendant)


@lru_cache(maxsize=65536)
def _commit_timestamp_cached(repo_path: str, commit: str) -> Optional[int]:
    return git_utils.get_commit_timestamp(repo_path, commit, "%ct")


@lru_cache(maxsize=32768)
def _changed_files_cached(repo_path: str, commit: str) -> Tuple[str, ...]:
    try:
        return tuple(git_utils.get_commit_changed_files(repo_path, commit)[:48])
    except Exception:
        return tuple()




def _focus_symbols(values: Sequence[Any]) -> List[str]:
    out: List[str] = []
    for value in values or []:
        text = str(value or "").strip()
        if _useful_symbol(text, require_specific=True) and text not in out:
            out.append(text)
    return out[: _env_int("CAUSALWITNESS_PROVENANCE_FOCUS_SYMBOL_LIMIT", 12)]


def _line_mentions_symbol(line: str, symbol: str) -> bool:
    return bool(symbol and re.search(r"\b{0}\b".format(re.escape(symbol)), str(line or "")))


def _looks_like_commit(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-fA-F]{7,40}", str(value or "").strip().lstrip("^")))


def _identifier(symbol: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(symbol or "")))


def _useful_symbol(symbol: str, *, require_specific: bool = False) -> bool:
    text = str(symbol or "").strip()
    if not _identifier(text):
        return False
    if text in KEYWORDS or text.lower() in KEYWORDS:
        return False
    if require_specific and _generic_macro_or_constant(text):
        return False
    if len(text) < 3 or (text.lower() in LOW_INFO_NAMES and len(text) <= 6):
        return False
    if require_specific and _symbol_specificity(text) < _env_int("CAUSALWITNESS_PROVENANCE_SYMBOL_SPECIFICITY_MIN", 8):
        return False
    return True


def _symbol_specificity(symbol: str) -> int:
    text = str(symbol or "")
    if _generic_macro_or_constant(text):
        return 0
    score = len(text)
    if "_" in text:
        score += 5
    if any(ch.isupper() for ch in text):
        score += 2
    if text.isupper() and "_" not in text and len(text) <= 8:
        score -= 4
    if text.lower() in LOW_INFO_NAMES:
        score -= 20
    return score


def _add_only_context_symbol_score(symbol: str, context_and_added: Set[str]) -> int:
    score = _symbol_specificity(symbol)
    text = str(symbol or "")
    if text in context_and_added:
        score += 30
    if "_" in text and any(ch.islower() for ch in text):
        score += 8
    if text.isupper():
        score -= 24
    if text.startswith("Opt_"):
        score += 6
    return score


def _generic_macro_or_constant(symbol: str) -> bool:
    text = str(symbol or "").strip()
    upper = text.upper()
    if upper in LOW_INFO_MACROS:
        return True
    parts = [p for p in re.split(r"[_\W]+", upper) if p]
    if not parts:
        return False
    generic_parts = {"READ", "WRITE", "SIZE", "LEN", "COUNT", "MODE", "FLAG", "FLAGS", "ERR", "ERROR", "TYPE", "MASK", "MAX", "MIN"}
    if upper.isupper() and len(text) <= 12 and any(part in generic_parts for part in parts):
        return True
    if upper.startswith("E") and upper[1:] in {"PERM", "ACCES", "INVAL", "NOMEM", "NOENT", "IO"}:
        return True
    return False


def _is_source(path: str) -> bool:
    return is_production_source_path(path)


def _is_test_path(path: str) -> bool:
    text = str(path or "").replace("\\", "/").lower()
    parts = [p for p in text.split("/") if p]
    base = os.path.basename(text)
    return (
        "test" in parts
        or "tests" in parts
        or "selftests" in parts
        or base.startswith("test_")
        or base.endswith("_test.c")
        or base.endswith("_test.java")
    )


def _file_symbol(file_path: str) -> str:
    base = os.path.basename(str(file_path or "file"))
    return os.path.splitext(base)[0] or "file"


def _safe_key(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:-]+", "_", str(value or "").strip())[:120] or "unknown"


def _dedupe_strings(values: Iterable[Any]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for value in values or []:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out
