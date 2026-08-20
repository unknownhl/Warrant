from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple


TREE_SITTER_MODULE_BY_LANGUAGE = {
    "c": "tree_sitter_c",
    "cpp": "tree_sitter_cpp",
    "java": "tree_sitter_java",
}

FUNCTION_TYPES = {"function_definition", "method_declaration", "constructor_declaration"}
CLASS_TYPES = {"class_declaration", "interface_declaration", "enum_declaration", "struct_specifier"}
DECLARATION_TYPES = {"declaration", "field_declaration", "local_variable_declaration", "variable_declarator"}
CALL_TYPES = {"call_expression", "method_invocation", "object_creation_expression"}
ASSIGNMENT_TYPES = {"assignment_expression", "init_declarator", "variable_declarator"}
FIELD_TYPES = {"field_expression", "field_access", "pointer_expression", "subscript_expression", "array_access"}
GUARD_TYPES = {
    "if_statement",
    "while_statement",
    "for_statement",
    "enhanced_for_statement",
    "do_statement",
    "switch_statement",
    "switch_expression",
    "case_statement",
}
EARLY_EXIT_TYPES = {"return_statement", "goto_statement", "break_statement", "continue_statement", "throw_statement"}
INITIALIZER_TYPES = {"initializer_pair", "pair", "array_initializer"}
BLOCK_TYPES = {"compound_statement", "block", "switch_block", "class_body"}
COMMENT_TYPES = {"comment", "line_comment", "block_comment"}
IDENTIFIER_TYPES = {
    "identifier",
    "field_identifier",
    "type_identifier",
    "scoped_identifier",
    "property_identifier",
}
LITERAL_TYPES = {
    "number_literal",
    "decimal_integer_literal",
    "hex_integer_literal",
    "string_literal",
    "character_literal",
    "true",
    "false",
    "null_literal",
    "NULL",
}

REGISTER_API_NAMES = {
    "proc_create",
    "proc_create_data",
    "debugfs_create_file",
    "debugfs_create_file_unsafe",
    "debugfs_create_dir",
    "sysfs_create_file",
    "device_create_file",
    "class_create_file",
    "platform_driver_register",
    "pci_register_driver",
    "usb_register",
    "misc_register",
    "register_netdevice",
    "register_chrdev",
}


@dataclass(frozen=True)
class FunctionRange:
    name: str
    start_line: int
    end_line: int
    body_start_line: int = 0
    node_type: str = ""


@dataclass(frozen=True)
class RegionRange:
    name: str
    kind: str
    start_line: int
    end_line: int
    owner_type: str = ""
    node_type: str = ""


@dataclass
class TypedStmt:
    role: str
    line_no: int
    text: str
    text_norm: str
    symbol: str = ""
    host_function: str = ""
    host_start: int = 0
    host_end: int = 0
    region_name: str = ""
    region_kind: str = ""
    region_start: int = 0
    region_end: int = 0
    calls: List[str] = field(default_factory=list)
    identifiers: List[str] = field(default_factory=list)
    fields: List[str] = field(default_factory=list)
    assignment_operator: str = ""
    lhs_identifiers: List[str] = field(default_factory=list)
    lhs_fields: List[str] = field(default_factory=list)
    rhs_identifiers: List[str] = field(default_factory=list)
    rhs_fields: List[str] = field(default_factory=list)
    guard_operands: List[str] = field(default_factory=list)
    block_end_line: int = 0
    has_blocking_exit: bool = False
    statement_start_line: int = 0
    statement_end_line: int = 0
    edge: Dict[str, Any] = field(default_factory=dict)
    degraded_reason: str = ""
    node_type: str = ""
    node_types: List[str] = field(default_factory=list)
    parser_reason: str = ""
    language: str = ""
    start_byte: int = 0
    end_byte: int = 0

    def as_anchor_evidence(self) -> Dict[str, Any]:
        return {
            "stmt_role": self.role,
            "node_type": self.node_type,
            "node_types": list(self.node_types or []),
            "parser_reason": self.parser_reason,
            "language": self.language,
            "host_function": self.host_function,
            "host_range": [self.host_start, self.host_end] if self.host_start and self.host_end else [],
            "region_name": self.region_name,
            "region_kind": self.region_kind,
            "region_range": [self.region_start, self.region_end] if self.region_start and self.region_end else [],
            "calls": list(self.calls),
            "identifiers": list(self.identifiers),
            "fields": list(self.fields),
            "assignment_operator": self.assignment_operator,
            "lhs_identifiers": list(self.lhs_identifiers),
            "lhs_fields": list(self.lhs_fields),
            "rhs_identifiers": list(self.rhs_identifiers),
            "rhs_fields": list(self.rhs_fields),
            "guard_operands": list(self.guard_operands),
            "block_end_line": self.block_end_line,
            "has_blocking_exit": self.has_blocking_exit,
            "statement_range": [self.statement_start_line, self.statement_end_line]
            if self.statement_start_line and self.statement_end_line
            else [],
            "edge": dict(self.edge or {}),
            "degraded_reason": self.degraded_reason,
        }


class SourceIndex:
    """A tree-sitter parsed snapshot plus line/scope indices."""

    def __init__(self, content: str, file_path: str = "") -> None:
        self.content = str(content or "")
        self.file_path = str(file_path or "")
        self.lines = self.content.splitlines()
        self.source_bytes = self.content.encode("utf-8", errors="replace")
        self.language = _detect_language_from_path(file_path) or _detect_language_from_content(self.content) or "c"
        self.parser, self.parser_reason = _tree_sitter_parser(self.language)
        self.tree = None
        self.root = None
        self.parse_error = ""
        if self.parser is None:
            self.parse_error = self.parser_reason
        else:
            try:
                self.tree = self.parser.parse(self.source_bytes)
                self.root = self.tree.root_node
            except Exception as exc:  # pragma: no cover - depends on bindings
                self.parse_error = "tree_sitter_parse_failed:{0}".format(type(exc).__name__)
        self.functions: List[FunctionRange] = []
        self.regions: List[RegionRange] = []
        self._function_nodes: Dict[str, Any] = {}
        self._region_nodes: Dict[str, Any] = {}
        self._candidate_nodes_by_line: Dict[int, List[Any]] = {}
        self._function_by_line: Dict[int, FunctionRange] = {}
        self._region_by_line: Dict[int, RegionRange] = {}
        if self.root is not None and not self.parse_error:
            self._discover_functions()
            self._discover_initializer_regions()
            self._discover_control_regions()
            self._index_statement_candidates()
        for fn in self.functions:
            for line_no in range(max(1, fn.start_line), max(fn.start_line, fn.end_line) + 1):
                self._function_by_line.setdefault(line_no, fn)
        for region in self.regions:
            for line_no in range(max(1, region.start_line), max(region.start_line, region.end_line) + 1):
                self._region_by_line.setdefault(line_no, region)

    def function_at(self, line_no: int) -> Optional[FunctionRange]:
        return self._function_by_line.get(int(line_no or 0))

    def region_at(self, line_no: int) -> Optional[RegionRange]:
        return self._region_by_line.get(int(line_no or 0))

    def statement_at(self, line_no: int, override_text: Optional[str] = None) -> TypedStmt:
        idx = int(line_no or 0)
        if self.root is None or self.parse_error:
            raw = str(override_text or (self.lines[idx - 1] if 1 <= idx <= len(self.lines) else ""))
            return _unobserved_stmt(raw, idx, self.parse_error or "tree_sitter_unavailable", self.language, self.parser_reason)
        node = self._statement_node_for_line(idx)
        if node is None:
            raw = str(override_text or (self.lines[idx - 1] if 1 <= idx <= len(self.lines) else ""))
            return _unobserved_stmt(raw, idx, "no_tree_sitter_statement_node", self.language, self.parser_reason)
        return self._typed_stmt_from_node(node, idx)



    def scope_lines(
        self,
        *,
        host_function: str = "",
        region_name: str = "",
        region_kind: str = "",
    ) -> Tuple[int, int, str, str]:
        host_fn = None
        if host_function:
            host_fn = next((fn for fn in self.functions if fn.name == host_function), None)
        if region_name:
            matches = [
                region
                for region in self.regions
                if region.name == region_name and (not region_kind or region.kind == region_kind)
            ]
            if matches and host_fn is not None:
                # Region names such as case labels repeat across switch
                # statements in different functions.  A name-only first match
                # can land in the wrong function and turn every downstream
                # presence verdict into a false absent, so the declared host
                # constrains region resolution whenever it exists.
                inside = [
                    region
                    for region in matches
                    if region.start_line >= host_fn.start_line and region.end_line <= host_fn.end_line
                ]
                if inside:
                    matches = inside
                else:
                    return (
                        host_fn.start_line,
                        host_fn.end_line,
                        _join_line_slice(self.lines, host_fn.start_line, host_fn.end_line),
                        "function",
                    )
            if matches:
                # Without a host to disambiguate, the union of all same-name
                # regions is the safe scope: an anchor is only judged absent
                # when it appears in none of them.
                start = min(region.start_line for region in matches)
                end = max(region.end_line for region in matches)
                return start, end, _join_line_slice(self.lines, start, end), "region"
        if host_fn is not None:
            return (
                host_fn.start_line,
                host_fn.end_line,
                _join_line_slice(self.lines, host_fn.start_line, host_fn.end_line),
                "function",
            )
        return 1, len(self.lines), "\n".join(self.lines), "file"

    def _discover_functions(self) -> None:
        for node in _walk(self.root):
            node_type = _type(node)
            if node_type not in FUNCTION_TYPES:
                continue
            name = _node_name(node, self.source_bytes)
            if not name:
                continue
            body = _first_child_of_types(node, BLOCK_TYPES)
            body_start = _start_line(body) if body is not None else _start_line(node)
            fn = FunctionRange(
                name=name,
                start_line=_start_line(node),
                end_line=_end_line(node),
                body_start_line=body_start,
                node_type=node_type,
            )
            self.functions.append(fn)
            self._function_nodes[name] = node

    def _discover_initializer_regions(self) -> None:
        for node in _walk(self.root):
            if _inside_node_type(node, FUNCTION_TYPES):
                continue
            if _type(node) not in {"init_declarator", "variable_declarator"}:
                continue
            init = _first_descendant_of_types(node, {"initializer_list", "array_initializer"})
            if init is None:
                continue
            name = _first_identifier_text(node, self.source_bytes, stop_before=init.start_byte)
            if not name:
                continue
            parent = getattr(node, "parent", None)
            owner = _declaration_owner_type(parent, node, self.source_bytes)
            region = RegionRange(
                name=name,
                kind="initializer",
                start_line=_start_line(parent or node),
                end_line=_end_line(parent or node),
                owner_type=owner,
                node_type=_type(node),
            )
            self.regions.append(region)
            self._region_nodes[name] = node

    def _discover_control_regions(self) -> None:
        for node in _walk(self.root):
            node_type = _type(node)
            if node_type not in {"case_statement", "switch_label"}:
                continue
            name = _control_region_name(node, self.source_bytes)
            if not name:
                continue
            parent_switch = _nearest_parent_of_types(node, {"switch_statement", "switch_expression"})
            owner = ""
            if parent_switch is not None:
                cond = _guard_condition_node(parent_switch)
                owner = normalize_line_identity(_node_text(cond, self.source_bytes))[:120] if cond is not None else ""
            region = RegionRange(
                name=name,
                kind="case",
                start_line=_start_line(node),
                end_line=_end_line(node),
                owner_type=owner,
                node_type=node_type,
            )
            self.regions.append(region)
            self._region_nodes[name] = node

    def _statement_node_for_line(self, line_no: int):
        if line_no <= 0 or self.root is None:
            return None
        containing = [node for node in self._candidate_nodes_by_line.get(line_no, []) if bool(getattr(node, "is_named", True))]
        if not containing:
            return None
        for fn_node in (n for n in containing if _type(n) in FUNCTION_TYPES):
            body = _first_child_of_types(fn_node, BLOCK_TYPES)
            if body is not None and line_no <= _start_line(body):
                return fn_node
        priorities: List[Tuple[int, int, int, Any]] = []
        for node in containing:
            node_type = _type(node)
            priority = 99
            if node_type in INITIALIZER_TYPES:
                priority = 1
            elif node_type in GUARD_TYPES and _start_line(node) == line_no:
                priority = 2
            elif node_type in EARLY_EXIT_TYPES and _start_line(node) == line_no:
                priority = 3
            elif node_type in {"expression_statement", "statement_expression"}:
                priority = 4
            elif node_type in DECLARATION_TYPES:
                priority = 5
            elif node_type in ASSIGNMENT_TYPES | CALL_TYPES | FIELD_TYPES:
                priority = 6
            elif _is_direct_initializer_identifier(node):
                priority = 2
            elif node_type in FUNCTION_TYPES:
                priority = 20
            elif node_type in COMMENT_TYPES:
                # Comments are real tree-sitter nodes, but on a line such as
                # ``size += x; /* segment count */`` they coexist with the
                # expression_statement.  Prefer the executable statement and
                # only classify as comment when no statement node exists.
                priority = 90
            if priority < 99:
                span = max(1, int(getattr(node, "end_byte", 0)) - int(getattr(node, "start_byte", 0)))
                priorities.append((priority, span, _start_line(node), node))
        if not priorities:
            return min(containing, key=lambda n: (int(getattr(n, "end_byte", 0)) - int(getattr(n, "start_byte", 0)), _start_line(n)))
        priorities.sort(key=lambda item: (item[0], item[1], item[2]))
        return priorities[0][3]

    def _index_statement_candidates(self) -> None:
        for node in _walk(self.root):
            if not bool(getattr(node, "is_named", True)):
                continue
            node_type = _type(node)
            if not _candidate_priority_type(node):
                continue
            start = _start_line(node)
            end = _end_line(node)
            if node_type in FUNCTION_TYPES:
                body = _first_child_of_types(node, BLOCK_TYPES)
                end = _start_line(body) if body is not None else start
            elif node_type in GUARD_TYPES:
                end = start
            elif end - start > 120:
                end = start
            for line_no in range(max(1, start), max(start, end) + 1):
                self._candidate_nodes_by_line.setdefault(line_no, []).append(node)

    def _typed_stmt_from_node(self, node: Any, probe_line: int) -> TypedStmt:
        node_type = _type(node)
        text = _node_text(node, self.source_bytes)
        fn = self.function_at(probe_line)
        region = self.region_at(probe_line)
        calls = _call_names(node, self.source_bytes)
        identifiers = _identifier_texts(node, self.source_bytes, include_fields=False)
        fields = _field_texts(node, self.source_bytes)
        assignment = _assignment_parts(node, self.source_bytes)
        guard_operands: List[str] = []
        edge: Dict[str, Any] = {}
        role = "other"
        symbol = ""
        block_end = 0
        has_exit = False

        if node_type in COMMENT_TYPES:
            role = "comment"
        elif node_type in FUNCTION_TYPES:
            role = "func_definition"
            symbol = _node_name(node, self.source_bytes)
        elif node_type in DECLARATION_TYPES and not _contains_initializer_pair_for_line(node, probe_line):
            role = "declaration"
            symbol = _node_name(node, self.source_bytes) or _best_symbol(identifiers)
        elif node_type in {"if_statement"}:
            role = "if_guard"
            cond = _guard_condition_node(node)
            guard_operands = _identifier_texts(cond, self.source_bytes, include_fields=True) if cond is not None else identifiers
            symbol = _best_symbol(guard_operands)
            block_end, has_exit = _guard_block_summary(node)
        elif node_type in {"while_statement", "for_statement", "enhanced_for_statement", "do_statement"}:
            role = "loop_guard"
            cond = _guard_condition_node(node)
            guard_operands = _identifier_texts(cond, self.source_bytes, include_fields=True) if cond is not None else identifiers
            symbol = _best_symbol(guard_operands)
            block_end, has_exit = _guard_block_summary(node)
        elif node_type in {"switch_statement", "switch_expression", "case_statement"}:
            role = "switch_case"
            cond = _guard_condition_node(node)
            guard_operands = _identifier_texts(cond, self.source_bytes, include_fields=True) if cond is not None else identifiers
            symbol = _best_symbol(guard_operands)
            block_end, has_exit = _guard_block_summary(node)
        elif node_type in EARLY_EXIT_TYPES:
            role = "early_return"
            symbol = _best_symbol(identifiers or fields)
        else:
            edge = _edge_from_node(node, self.source_bytes, region=region, host=fn, function_names=set(self._function_nodes))
            if edge.get("k2_template") == "ops_register":
                role = "ops_initializer"
                symbol = str(edge.get("callee") or edge.get("field") or "")
            elif edge.get("k2_template") == "dispatch_table":
                role = "dispatch_initializer"
                symbol = str(edge.get("callee") or "")
            elif _has_descendant_type(node, CALL_TYPES):
                role = "call_expr"
                symbol = calls[0] if calls else _best_symbol(identifiers)
                if not edge:
                    edge = {"k2_template": "call", "callee": symbol, "edge_id": "|".join(v for v in ("call", symbol) if v)}
            elif _has_descendant_type(node, ASSIGNMENT_TYPES):
                role = "field_write" if _assignment_lhs_has_field(node) else "assignment"
                symbol = _best_symbol(fields or identifiers)
            elif _has_descendant_type(node, FIELD_TYPES):
                role = "deref"
                symbol = _best_symbol(fields or identifiers)
            elif _is_direct_initializer_identifier(node):
                edge = _dispatch_edge_from_identifier(node, self.source_bytes, region=region)
                if edge:
                    role = "dispatch_initializer"
                    symbol = str(edge.get("callee") or "")
            else:
                symbol = _best_symbol(identifiers or fields)

        if not symbol:
            symbol = _best_symbol(calls or fields or identifiers)
        return TypedStmt(
            role=role,
            line_no=int(probe_line or _start_line(node)),
            text=text,
            text_norm=normalize_line_identity(text),
            symbol=symbol,
            host_function=fn.name if fn else "",
            host_start=fn.start_line if fn else 0,
            host_end=fn.end_line if fn else 0,
            region_name=region.name if region else "",
            region_kind=region.kind if region else "",
            region_start=region.start_line if region else 0,
            region_end=region.end_line if region else 0,
            calls=_dedupe(calls),
            identifiers=_dedupe(identifiers),
            fields=_dedupe(fields),
            assignment_operator=str(assignment.get("operator") or ""),
            lhs_identifiers=list(assignment.get("lhs_identifiers") or []),
            lhs_fields=list(assignment.get("lhs_fields") or []),
            rhs_identifiers=list(assignment.get("rhs_identifiers") or []),
            rhs_fields=list(assignment.get("rhs_fields") or []),
            guard_operands=_dedupe(guard_operands),
            block_end_line=block_end,
            has_blocking_exit=has_exit,
            statement_start_line=_start_line(node),
            statement_end_line=_end_line(node),
            edge=dict(edge or {}),
            node_type=node_type,
            node_types=_node_shape(node),
            parser_reason=self.parser_reason,
            language=self.language,
            start_byte=int(getattr(node, "start_byte", 0) or 0),
            end_byte=int(getattr(node, "end_byte", 0) or 0),
        )


@lru_cache(maxsize=128)
def source_index(content: str, file_path: str = "") -> SourceIndex:
    # The cache key retains the full file content and the value holds a typed
    # statement index (both megabytes for large files); full-history walks
    # index many distinct snapshot versions, so retention must stay small.
    return SourceIndex(content, file_path)


def enclosing_function_range(content: str, line: int, file_path: str = "") -> Dict[str, Any]:
    idx = source_index(str(content or ""), str(file_path or ""))
    fn = idx.function_at(int(line or 0))
    if not fn:
        return {
            "kind": "unobserved",
            "name": "",
            "start_line": 0,
            "end_line": 0,
            "text": "",
            "parser_reason": idx.parse_error or idx.parser_reason,
        }
    return {
        "kind": "present",
        "name": fn.name,
        "start_line": fn.start_line,
        "end_line": fn.end_line,
        "body_start_line": fn.body_start_line,
        "text": _join_line_slice(idx.lines, fn.start_line, fn.end_line),
        "parser_reason": idx.parser_reason,
    }


def classify_stmt(text_or_stmt: Any) -> str:
    if isinstance(text_or_stmt, TypedStmt):
        return text_or_stmt.role
    return classify_text(str(text_or_stmt or "")).role


def classify_text(
    text: str,
    *,
    line_no: int = 0,
    function: Optional[FunctionRange] = None,
    region: Optional[RegionRange] = None,
    index: Optional[SourceIndex] = None,
    file_path: str = "",
) -> TypedStmt:
    del function, region
    raw = str(text or "")
    if index is not None and line_no:
        return index.statement_at(line_no, override_text=raw)
    for wrapped, probe, path in _snippet_wrappers(raw, file_path):
        idx = SourceIndex(wrapped, path)
        stmt = idx.statement_at(probe)
        if stmt.role != "unobserved" and stmt.role != "other":
            stmt.text = raw
            stmt.text_norm = normalize_line_identity(raw)
            stmt.line_no = int(line_no or 0)
            stmt.statement_start_line = int(line_no or 0)
            stmt.statement_end_line = int(line_no or 0)
            return stmt
    return _unobserved_stmt(raw, int(line_no or 0), "tree_sitter_could_not_classify_snippet", _detect_language_from_path(file_path) or "c", "")


def structural_signature(text: str, file_path: str = "") -> str:
    stmt = classify_text(str(text or ""), file_path=file_path)
    if stmt.role == "unobserved":
        digest = hashlib.sha1(normalize_line_identity(text).encode("utf-8", errors="replace")).hexdigest()[:12]
        return "unobserved:{0}".format(digest)
    edge = stmt.edge or {}
    edge_bits = [str(edge.get(k) or "") for k in ("k2_template", "owner", "field", "callee", "api", "handler") if edge.get(k)]
    return "|".join(
        [
            "role=" + stmt.role,
            "node=" + stmt.node_type,
            "shape=" + ",".join(stmt.node_types[:48]),
            "calls=" + ",".join(stmt.calls[:6]),
            "fields=" + ",".join(stmt.fields[:6]),
            "guards=" + ",".join(stmt.guard_operands[:6]),
            "assign_op=" + str(stmt.assignment_operator or ""),
            "lhs=" + ",".join((stmt.lhs_identifiers + stmt.lhs_fields)[:6]),
            "rhs=" + ",".join((stmt.rhs_identifiers + stmt.rhs_fields)[:6]),
            "edge=" + ",".join(edge_bits),
        ]
    )


def ops_edge(stmt_or_text: Any) -> Optional[Tuple[str, str, str]]:
    edge = _edge_dict(stmt_or_text)
    if edge.get("k2_template") == "ops_register":
        return str(edge.get("owner") or ""), str(edge.get("field") or ""), str(edge.get("callee") or "")
    return None


def register_api_edge(stmt_or_text: Any, register_families: Optional[Sequence[str]] = None) -> Optional[Tuple[str, str]]:
    edge = _edge_dict(stmt_or_text)
    if edge.get("k2_template") != "register_api":
        return None
    if register_families and str(edge.get("api") or "") not in set(register_families):
        return None
    return str(edge.get("api") or ""), str(edge.get("handler") or "")


def dispatch_entry(stmt_or_text: Any) -> Optional[str]:
    edge = _edge_dict(stmt_or_text)
    if edge.get("k2_template") == "dispatch_table":
        return str(edge.get("callee") or "")
    return None


def dominates(guard: TypedStmt, target: TypedStmt) -> bool:
    if not guard or not target or guard.role not in {"if_guard", "loop_guard", "switch_case"}:
        return False
    if not _same_scope(guard, target):
        return False
    if guard.line_no <= 0 or target.line_no <= 0 or guard.line_no >= target.line_no:
        return False
    return bool(guard.block_end_line and guard.line_no < target.line_no <= guard.block_end_line)


def blocks_via_early_return(guard: TypedStmt, target: TypedStmt) -> bool:
    if not guard or not target:
        return False
    if guard.role not in {"if_guard", "loop_guard", "switch_case", "early_return"}:
        return False
    if not _same_scope(guard, target):
        return False
    if guard.role == "early_return":
        return 0 < guard.line_no < target.line_no
    if not guard.has_blocking_exit:
        return False
    block_end = guard.block_end_line or guard.line_no
    return guard.line_no < block_end < target.line_no


def _validates_result_of(guard: TypedStmt, target: TypedStmt) -> bool:
    """True when a guard checks a value the earlier statement O produced.

    Post-validation fixes (compute ``res``, then reject it with a new check)
    put M after O in program order, so dominance/blocking never hold.  The
    typed proof is: same local scope, O precedes the guard, and O writes one
    of the guard's operands (assignment LHS or a call result binding).
    """

    if not guard or not target or guard.role not in {"if_guard", "loop_guard", "switch_case"}:
        return False
    if not _same_scope(guard, target):
        return False
    if guard.line_no <= 0 or target.line_no <= 0 or target.line_no >= guard.line_no:
        return False
    if target.role not in {"assignment", "field_write", "call_expr", "declaration"}:
        return False
    produced = {
        s
        for s in list(target.lhs_identifiers or []) + list(target.lhs_fields or [])
        if _identifier_like(s)
    }
    if not produced:
        return False
    return bool(produced & {s for s in (guard.guard_operands or []) if _identifier_like(s)})


def def_use(var_symbol: Any, o_stmt: TypedStmt) -> bool:
    if not o_stmt:
        return False
    if isinstance(var_symbol, (list, tuple, set)):
        vars_ = {str(v) for v in var_symbol if str(v)}
    else:
        vars_ = {str(var_symbol or "")}
    vars_ = {v for v in vars_ if _identifier_like(v)}
    if not vars_:
        return False
    target = set(o_stmt.identifiers or []) | set(o_stmt.fields or [])
    # A callee name alone is not an operand, so calls are excluded from def-use.
    return bool(vars_ & target)


def relation_verdict(m_stmt: TypedStmt, o_stmt: TypedStmt) -> Dict[str, Any]:
    """Return a local tree-sitter relation verdict for an M→O pair."""

    if not m_stmt or not o_stmt:
        return {"ok": False, "relation_type": "", "score": 0.0, "reasons": ["missing_typed_statement"]}
    reasons: List[str] = []
    if m_stmt.role == "unobserved" or o_stmt.role == "unobserved":
        return {"ok": False, "relation_type": "", "score": 0.0, "reasons": ["tree_sitter_unobserved_statement"]}
    if not _same_scope(m_stmt, o_stmt):
        return {"ok": False, "relation_type": "", "score": 0.0, "reasons": ["different_local_scope"]}
    if o_stmt.role in {"func_definition", "declaration", "comment", "other"}:
        return {"ok": False, "relation_type": "", "score": 0.0, "reasons": ["O_not_typed_operation"]}
    if m_stmt.role in {"if_guard", "loop_guard", "switch_case"}:
        if def_use(m_stmt.guard_operands, o_stmt):
            reasons.append("guard_operand_used_by_O")
            if dominates(m_stmt, o_stmt):
                return {"ok": True, "relation_type": "def_use_constrains", "score": 0.93, "reasons": reasons + ["guard_dominates_O"]}
            if blocks_via_early_return(m_stmt, o_stmt):
                return {"ok": True, "relation_type": "blocks", "score": 0.90, "reasons": reasons + ["guard_blocks_path_to_O"]}
            if _validates_result_of(m_stmt, o_stmt):
                return {"ok": True, "relation_type": "validates_result", "score": 0.80, "reasons": reasons + ["guard_checks_result_produced_by_O"]}
            return {"ok": False, "relation_type": "", "score": 0.0, "reasons": reasons + ["guard_does_not_dominate_or_block_O"]}
        if blocks_via_early_return(m_stmt, o_stmt):
            return {"ok": True, "relation_type": "blocks", "score": 0.78, "reasons": ["guard_branch_has_early_exit_before_O"]}
        if dominates(m_stmt, o_stmt):
            return {"ok": True, "relation_type": "dominates", "score": 0.72, "reasons": ["guard_structurally_dominates_O"]}
    if m_stmt.role == "early_return" and blocks_via_early_return(m_stmt, o_stmt):
        return {"ok": True, "relation_type": "blocks", "score": 0.74, "reasons": ["early_exit_before_O_in_same_scope"]}
    if m_stmt.role in {"assignment", "field_write"} and o_stmt.role in {"assignment", "field_write"}:
        lhs_m = {s for s in list(m_stmt.lhs_identifiers or []) + list(m_stmt.lhs_fields or []) if _identifier_like(s)}
        lhs_o = {s for s in list(o_stmt.lhs_identifiers or []) + list(o_stmt.lhs_fields or []) if _identifier_like(s)}
        shared_lhs = sorted(lhs_m & lhs_o)
        rhs_m = {
            s
            for s in list(m_stmt.rhs_identifiers or []) + list(m_stmt.rhs_fields or []) + list(m_stmt.calls or [])
            if _identifier_like(s)
        }
        rhs_o = {
            s
            for s in list(o_stmt.rhs_identifiers or []) + list(o_stmt.rhs_fields or []) + list(o_stmt.calls or [])
            if _identifier_like(s)
        }
        shared_rhs = sorted((rhs_m & rhs_o) - set(shared_lhs))
        op_m = str(m_stmt.assignment_operator or "")
        op_o = str(o_stmt.assignment_operator or "")
        operator_changed = bool(op_m and op_o and op_m != op_o)
        if shared_lhs and (shared_rhs or operator_changed):
            score = 0.86
            reasons = ["typed_same_assignment_lhs:" + ",".join(shared_lhs[:3])]
            if shared_rhs:
                score += 0.04
                reasons.append("typed_shared_rhs_terms:" + ",".join(shared_rhs[:4]))
            if operator_changed:
                score += 0.04
                reasons.append("typed_assignment_operator_changed:{0}->{1}".format(op_o, op_m))
            return {
                "ok": True,
                "relation_type": "calc_repair_constrains",
                "score": min(0.94, score),
                "reasons": reasons,
            }
    edge = dict(m_stmt.edge or {})
    if edge and _edge_related(edge, o_stmt.edge or {}, o_stmt):
        template = str(edge.get("k2_template") or "")
        relation = {
            "ops_register": "ops_edge",
            "register_api": "register_edge",
            "dispatch_table": "dispatch_edge",
            "call": "call_edge",
        }.get(template, "exposure_edge")
        score = 0.88 if relation != "call_edge" else 0.82
        return {"ok": True, "relation_type": relation, "score": score, "reasons": [f"typed_{template}_edge_related_to_O"]}
    return {"ok": False, "relation_type": "", "score": 0.0, "reasons": ["no_tree_sitter_dependency_or_edge"]}


def find_edge_in_scope(
    content: str,
    file_path: str,
    edge: Dict[str, Any],
    *,
    host_function: str = "",
    region_name: str = "",
    region_kind: str = "",
) -> Tuple[bool, int, str]:
    if not edge:
        return False, 0, "missing_edge"
    idx = source_index(str(content or ""), str(file_path or ""))
    if idx.root is None or idx.parse_error:
        return False, 0, idx.parse_error or idx.parser_reason
    start, end, _text, reason = idx.scope_lines(host_function=host_function, region_name=region_name, region_kind=region_kind)
    seen: Set[int] = set()
    for line_no in range(start, end + 1):
        stmt = idx.statement_at(line_no)
        stmt_start = int(stmt.statement_start_line or line_no)
        if stmt_start in seen:
            continue
        seen.add(stmt_start)
        if _edge_matches(edge, stmt.edge or {}):
            return True, line_no, reason
    return False, 0, reason


def normalize_line_identity(line: str) -> str:
    text = _strip_line_comments(str(line or "")).strip()
    return " ".join(text.split()) if text else ""


def looks_like_definition_line(line: str, symbol: str) -> bool:
    """Text-level test that a physical line defines ``symbol``.

    Complements tree-sitter function spans for macro-generated or truncated
    definitions where a parse-based span is unavailable.
    """

    text = str(line or "").strip()
    if not text or not symbol or text.startswith(("#", "//", "/*", "*")):
        return False
    if not re.search(r"\b{0}\b".format(re.escape(symbol)), text):
        return False
    if re.search(r"\b{0}\b\s*\(".format(re.escape(symbol)), text):
        if text.endswith(";") and "{" not in text:
            return False
        if re.match(r"\s*(if|for|while|switch|return|sizeof)\b", text):
            return False
        return True
    return bool(
        re.search(
            r"\b(struct|enum|union|class|interface|static|const|volatile|int|long|void|bool|boolean|char|unsigned|signed)\b.*\b{0}\b".format(re.escape(symbol)),
            text,
        )
    )


def is_operation_role(role: str) -> bool:
    return role in {"call_expr", "assignment", "field_write", "deref", "ops_initializer", "dispatch_initializer"}


def is_mediation_role(role: str) -> bool:
    return role in {"if_guard", "loop_guard", "switch_case", "early_return", "ops_initializer", "dispatch_initializer", "call_expr"}


def is_exposure_edge(stmt: TypedStmt) -> bool:
    return bool(stmt and stmt.edge and stmt.edge.get("k2_template") in {"ops_register", "dispatch_table", "register_api"})


@lru_cache(maxsize=16)
def _tree_sitter_parser(language: str):
    try:
        from tree_sitter import Language, Parser  # type: ignore
    except Exception as exc:
        return _parser_unavailable("tree_sitter_binding_unavailable:{0}".format(type(exc).__name__))
    module_name = TREE_SITTER_MODULE_BY_LANGUAGE.get(language)
    if not module_name:
        return _parser_unavailable("no_tree_sitter_grammar_mapping:{0}".format(language))
    try:
        module = __import__(module_name)
        lang_obj = module.language()
        try:
            lang_obj = Language(lang_obj)
        except Exception:
            pass
        parser = Parser()
        if hasattr(parser, "set_language"):
            parser.set_language(lang_obj)
        else:
            parser.language = lang_obj
        return parser, module_name
    except Exception as exc:
        return _parser_unavailable("tree_sitter_grammar_unavailable:{0}:{1}".format(module_name, type(exc).__name__))


def _parser_unavailable(reason: str):
    """A missing binding/grammar is an environment error, not an observation.

    Silently degrading every statement to ``unobserved`` poisons all presence
    and relation verdicts downstream while producing plausible-looking empty
    results.  Fail loudly unless the caller explicitly opted into degraded
    parsing (only sensible for text-only tooling, never for runs).
    """

    if str(os.environ.get("CAUSALWITNESS_ALLOW_DEGRADED_PARSER", "")).strip().lower() in {"1", "true", "yes", "on"}:
        return None, reason
    raise RuntimeError(
        "CausalWitness requires the tree-sitter runtime ({0}); install tree_sitter/"
        "tree_sitter_c/tree_sitter_cpp/tree_sitter_java in the active interpreter or set "
        "CAUSALWITNESS_ALLOW_DEGRADED_PARSER=1 to accept unobserved-only classification.".format(reason)
    )


def _detect_language_from_path(file_path: str) -> str:
    ext = os.path.splitext(str(file_path or "").lower())[1]
    if ext in {".c", ".h"}:
        return "c"
    if ext in {".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"}:
        return "cpp"
    if ext == ".java":
        return "java"
    return ""


def _detect_language_from_content(content: str) -> str:
    prefix = str(content or "")[:2000]
    if " class " in prefix or prefix.lstrip().startswith(("class ", "interface ", "enum ")):
        return "java"
    return "c"


def _snippet_wrappers(text: str, file_path: str) -> List[Tuple[str, int, str]]:
    lang = _detect_language_from_path(file_path) or _detect_language_from_content(text)
    if lang == "java":
        return [
            ("class __CW { void __cw() {\n" + text + "\n} }", 2, file_path or "__cw.java"),
            ("class __CW {\n" + text + "\n}", 2, file_path or "__cw.java"),
        ]
    stripped = str(text or "").lstrip()
    init = ("struct __cw_ops __cw = {\n" + text + "\n};", 2, file_path or "__cw.c")
    stmt = ("void __cw(void) {\n" + text + "\n}", 2, file_path or "__cw.c")
    plain = (text, 1, file_path or "__cw.c")
    if stripped.startswith((".", "[")):
        return [init, stmt, plain]
    return [stmt, init, plain]


def _unobserved_stmt(raw: str, line_no: int, reason: str, language: str, parser_reason: str) -> TypedStmt:
    return TypedStmt(
        role="unobserved",
        line_no=int(line_no or 0),
        text=str(raw or ""),
        text_norm=normalize_line_identity(raw),
        degraded_reason=reason,
        node_type="",
        node_types=[],
        parser_reason=parser_reason or reason,
        language=language,
        statement_start_line=int(line_no or 0),
        statement_end_line=int(line_no or 0),
    )


def _walk(node: Any) -> Iterator[Any]:
    if node is None:
        return
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        children = list(getattr(current, "children", []) or [])
        stack.extend(reversed(children))


def _type(node: Any) -> str:
    return str(getattr(node, "type", "") or "")


def _point_row(point: Any) -> int:
    if hasattr(point, "row"):
        return int(point.row)
    return int(point[0])


def _start_line(node: Any) -> int:
    return _point_row(getattr(node, "start_point", (0, 0))) + 1 if node is not None else 0


def _end_line(node: Any) -> int:
    return _point_row(getattr(node, "end_point", (0, 0))) + 1 if node is not None else 0


def _contains_line(node: Any, line_no: int) -> bool:
    return _start_line(node) <= int(line_no or 0) <= _end_line(node)


def _candidate_priority_type(node: Any) -> bool:
    node_type = _type(node)
    return bool(
        node_type in COMMENT_TYPES
        or node_type in INITIALIZER_TYPES
        or node_type in GUARD_TYPES
        or node_type in EARLY_EXIT_TYPES
        or node_type in {"expression_statement", "statement_expression"}
        or node_type in DECLARATION_TYPES
        or node_type in ASSIGNMENT_TYPES
        or node_type in CALL_TYPES
        or node_type in FIELD_TYPES
        or node_type in FUNCTION_TYPES
        or _is_direct_initializer_identifier(node)
    )


def _node_text(node: Any, source: bytes) -> str:
    if node is None:
        return ""
    start = int(getattr(node, "start_byte", 0) or 0)
    end = int(getattr(node, "end_byte", start) or start)
    return source[start:end].decode("utf-8", errors="replace")


def _node_shape(node: Any, max_nodes: int = 96) -> List[str]:
    out: List[str] = []
    for child in _walk(node):
        if len(out) >= max_nodes:
            break
        if getattr(child, "is_named", True):
            out.append(_type(child))
    return out


def _first_child_of_types(node: Any, types: Set[str]):
    for child in getattr(node, "children", []) or []:
        if _type(child) in types:
            return child
    return None


def _first_descendant_of_types(node: Any, types: Set[str]):
    for child in _walk(node):
        if child is not node and _type(child) in types:
            return child
    return None


def _has_descendant_type(node: Any, types: Set[str]) -> bool:
    return _first_descendant_of_types(node, types) is not None or _type(node) in types


def _inside_node_type(node: Any, types: Set[str]) -> bool:
    cur = getattr(node, "parent", None)
    while cur is not None:
        if _type(cur) in types:
            return True
        cur = getattr(cur, "parent", None)
    return False


def _nearest_parent_of_types(node: Any, types: Set[str]):
    cur = getattr(node, "parent", None)
    while cur is not None:
        if _type(cur) in types:
            return cur
        cur = getattr(cur, "parent", None)
    return None


def _node_name(node: Any, source: bytes) -> str:
    named = _field_child(node, "name")
    if named is not None and _type(named) in IDENTIFIER_TYPES:
        return _node_text(named, source).strip()
    declarator = _field_child(node, "declarator")
    if declarator is not None:
        found = _first_identifier_text(declarator, source)
        if found:
            return found
    for child in getattr(node, "children", []) or []:
        if _type(child) in IDENTIFIER_TYPES:
            return _node_text(child, source).strip().split("::")[-1]
    return _first_identifier_text(node, source)


def _control_region_name(node: Any, source: bytes) -> str:
    node_type = _type(node)
    if node_type == "case_statement":
        label = ""
        for child in getattr(node, "children", []) or []:
            child_type = _type(child)
            if child_type in {"case", ":"}:
                continue
            if child_type in {"identifier", "field_identifier", "number_literal", "char_literal", "string_literal"}:
                label = _node_text(child, source).strip()
                break
            if child_type == "default":
                label = "default"
                break
        if not label:
            label = _first_identifier_text(node, source) or "case"
        return "case:" + normalize_line_identity(label)
    if node_type == "switch_label":
        text = normalize_line_identity(_node_text(node, source))
        return "case:" + (text or str(_start_line(node)))
    return ""


def _field_child(node: Any, name: str):
    try:
        return node.child_by_field_name(name)
    except Exception:
        return None


def _first_identifier_text(node: Any, source: bytes, *, stop_before: int = 0) -> str:
    for child in _walk(node):
        if child is node:
            continue
        if stop_before and int(getattr(child, "start_byte", 0) or 0) >= stop_before:
            continue
        if _type(child) in IDENTIFIER_TYPES:
            return _node_text(child, source).strip().split("::")[-1]
    return ""


def _identifier_texts(node: Any, source: bytes, *, include_fields: bool = True) -> List[str]:
    if node is None:
        return []
    out: List[str] = []
    for child in _walk(node):
        if _type(child) in IDENTIFIER_TYPES:
            if not include_fields and _type(child) == "field_identifier":
                continue
            text = _node_text(child, source).strip().split("::")[-1]
            if _identifier_like(text):
                out.append(text)
    return _dedupe(out)


def _field_texts(node: Any, source: bytes) -> List[str]:
    if node is None:
        return []
    out: List[str] = []
    for child in _walk(node):
        if _type(child) in {"field_identifier", "property_identifier"}:
            text = _node_text(child, source).strip()
            if _identifier_like(text):
                out.append(text)
        if _type(child) == "field_access":
            kids = [k for k in getattr(child, "children", []) or [] if _type(k) in IDENTIFIER_TYPES]
            if kids:
                out.append(_node_text(kids[-1], source).strip())
    return _dedupe(out)


def _call_names(node: Any, source: bytes) -> List[str]:
    out: List[str] = []
    for child in _walk(node):
        if _type(child) not in CALL_TYPES:
            continue
        name = _callee_name(child, source)
        if name:
            out.append(name)
    return _dedupe(out)


def _callee_name(call_node: Any, source: bytes) -> str:
    for field_name in ("function", "name"):
        fn = _field_child(call_node, field_name)
        if fn is not None:
            text = _callable_name_from_node(fn, source)
            if text:
                return text
    for child in getattr(call_node, "children", []) or []:
        if _type(child) in IDENTIFIER_TYPES | FIELD_TYPES:
            text = _callable_name_from_node(child, source)
            if text:
                return text
    return ""


def _callable_name_from_node(node: Any, source: bytes) -> str:
    if _type(node) in IDENTIFIER_TYPES:
        return _node_text(node, source).strip().split("::")[-1]
    ids = _identifier_texts(node, source, include_fields=True)
    return ids[-1] if ids else ""


def _guard_condition_node(node: Any):
    for field_name in ("condition", "value"):
        cond = _field_child(node, field_name)
        if cond is not None:
            return cond
    for child in getattr(node, "children", []) or []:
        if _type(child) in {"parenthesized_expression", "binary_expression", "unary_expression", "condition"}:
            return child
    return None


def _guard_block_summary(node: Any) -> Tuple[int, bool]:
    consequence = _field_child(node, "consequence") or _field_child(node, "body")
    if consequence is None:
        for child in getattr(node, "children", []) or []:
            if _type(child) in BLOCK_TYPES or _type(child) in EARLY_EXIT_TYPES or _type(child).endswith("_statement"):
                if child is not node and _start_line(child) >= _start_line(node):
                    consequence = child
                    break
    if consequence is None:
        return _end_line(node), _has_descendant_type(node, EARLY_EXIT_TYPES)
    return _end_line(consequence), _has_descendant_type(consequence, EARLY_EXIT_TYPES)


def _contains_initializer_pair_for_line(node: Any, line_no: int) -> bool:
    return any(_type(child) in INITIALIZER_TYPES and _contains_line(child, line_no) for child in _walk(node))


def _is_direct_initializer_identifier(node: Any) -> bool:
    if _type(node) not in IDENTIFIER_TYPES:
        return False
    parent = getattr(node, "parent", None)
    return bool(parent is not None and _type(parent) in {"initializer_list", "array_initializer"})


def _dispatch_edge_from_identifier(node: Any, source: bytes, *, region: Optional[RegionRange]) -> Dict[str, Any]:
    callee = _node_text(node, source).strip().lstrip("&")
    if not _identifier_like(callee):
        return {}
    owner = region.name if region else ""
    return {
        "k2_template": "dispatch_table",
        "owner": owner,
        "callee": callee,
        "edge_id": "|".join(v for v in ("dispatch_table", owner, callee) if v),
    }


def _edge_from_node(
    node: Any,
    source: bytes,
    *,
    region: Optional[RegionRange],
    host: Optional[FunctionRange],
    function_names: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    init_edge = _initializer_edge(node, source, region=region)
    if init_edge:
        return init_edge
    assign_edge = _assignment_edge(node, source, region=region, host=host, function_names=function_names)
    if assign_edge:
        return assign_edge
    call = _first_call_node(node)
    if call is not None:
        callee = _callee_name(call, source)
        if _is_register_api(callee):
            handler = _last_callable_argument(call, source)
            if handler:
                return {
                    "k2_template": "register_api",
                    "api": callee,
                    "handler": handler,
                    "callee": handler,
                    "edge_id": "|".join(("register_api", callee, handler)),
                }
        if callee:
            return {"k2_template": "call", "callee": callee, "edge_id": "|".join(("call", callee))}
    if _is_direct_initializer_identifier(node):
        return _dispatch_edge_from_identifier(node, source, region=region)
    return {}


def _initializer_edge(node: Any, source: bytes, *, region: Optional[RegionRange]) -> Dict[str, Any]:
    target = node
    if _type(target) not in INITIALIZER_TYPES:
        target = _first_descendant_of_types(node, INITIALIZER_TYPES)
    if target is None:
        return {}
    field = ""
    callee = ""
    for child in getattr(target, "children", []) or []:
        if _type(child) == "field_designator":
            ids = _identifier_texts(child, source, include_fields=True)
            field = ids[-1] if ids else ""
        elif _type(child) == "subscript_designator":
            field = ""
        elif _type(child) in IDENTIFIER_TYPES | CALL_TYPES | FIELD_TYPES:
            callee = _callable_name_from_node(child, source) or callee
    if not callee:
        ids = _identifier_texts(target, source, include_fields=True)
        if ids:
            callee = ids[-1]
    owner = region.name if region else ""
    owner_type = region.owner_type if region else ""
    has_subscript = any(_type(child) == "subscript_designator" for child in getattr(target, "children", []) or [])
    if field and callee:
        return {
            "k2_template": "ops_register",
            "owner": owner,
            "owner_type": owner_type,
            "field": field,
            "callee": callee,
            "edge_id": "|".join(v for v in ("ops_register", owner, field, callee) if v),
        }
    if has_subscript and callee:
        return {
            "k2_template": "dispatch_table",
            "owner": owner,
            "callee": callee,
            "edge_id": "|".join(v for v in ("dispatch_table", owner, callee) if v),
        }
    return {}


def _assignment_edge(
    node: Any,
    source: bytes,
    *,
    region: Optional[RegionRange],
    host: Optional[FunctionRange],
    function_names: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    assign = node if _type(node) == "assignment_expression" else _first_descendant_of_types(node, {"assignment_expression"})
    if assign is None:
        return {}
    left = _field_child(assign, "left")
    right = _field_child(assign, "right")
    if left is None or right is None:
        children = [c for c in getattr(assign, "children", []) or [] if getattr(c, "is_named", True)]
        if len(children) >= 2:
            left, right = children[0], children[-1]
    field = _field_texts(left, source)
    callee = _rhs_function_symbol(right, source) if right is not None else ""
    if field and callee:
        # Runtime structure-field writes are common data flow, not necessarily
        # function-pointer registration.  Without type information the stable
        # typed proof available here is: RHS names a function defined in this
        # translation unit and is not merely copying a same-named data value
        # into a field.  Initializer-list registrations are handled by
        # _initializer_edge above and are unaffected by this precision gate.
        if field[-1] == callee:
            return {}
        if function_names is not None and callee not in function_names:
            return {}
        owner = region.name if region else (host.name if host else "")
        return {
            "k2_template": "ops_register",
            "owner": owner,
            "field": field[-1],
            "callee": callee,
            "edge_id": "|".join(v for v in ("ops_register", owner, field[-1], callee) if v),
        }
    return {}


def _assignment_parts(node: Any, source: bytes) -> Dict[str, Any]:
    """Return tree-sitter assignment operator and typed LHS/RHS operands."""

    assign = node if _type(node) == "assignment_expression" else _first_descendant_of_types(node, {"assignment_expression"})
    if assign is None:
        return {}
    left = _field_child(assign, "left")
    right = _field_child(assign, "right")
    named_children = [c for c in getattr(assign, "children", []) or [] if getattr(c, "is_named", True)]
    if left is None and named_children:
        left = named_children[0]
    if right is None and len(named_children) >= 2:
        right = named_children[-1]
    operator = ""
    for child in getattr(assign, "children", []) or []:
        if getattr(child, "is_named", True):
            continue
        text = _node_text(child, source).strip()
        if text.endswith("="):
            operator = text
            break
    return {
        "operator": operator,
        "lhs_identifiers": _identifier_texts(left, source, include_fields=False),
        "lhs_fields": _field_texts(left, source),
        "rhs_identifiers": _identifier_texts(right, source, include_fields=False),
        "rhs_fields": _field_texts(right, source),
    }


def _rhs_function_symbol(node: Any, source: bytes) -> str:
    """Return a function-pointer RHS symbol, not an arbitrary field value."""

    if node is None:
        return ""
    if _type(node) in IDENTIFIER_TYPES:
        return _node_text(node, source).strip().split("::")[-1]
    if _type(node) == "unary_expression":
        ids = [child for child in _walk(node) if _type(child) in IDENTIFIER_TYPES]
        if ids:
            return _node_text(ids[-1], source).strip().split("::")[-1]
    return ""


def _first_call_node(node: Any):
    for child in _walk(node):
        if _type(child) in CALL_TYPES:
            return child
    return None


def _last_callable_argument(call_node: Any, source: bytes) -> str:
    args_node = _first_child_of_types(call_node, {"argument_list", "arguments"})
    candidates: List[str] = []
    if args_node is not None:
        for child in _walk(args_node):
            if child is args_node:
                continue
            if _type(child) in IDENTIFIER_TYPES | CALL_TYPES | FIELD_TYPES:
                text = _callable_name_from_node(child, source)
                if text and _identifier_like(text) and not text.isupper():
                    candidates.append(text)
    return candidates[-1] if candidates else ""


def _is_register_api(callee: str) -> bool:
    name = str(callee or "")
    return bool(
        name in REGISTER_API_NAMES
        or name.startswith("register_")
        or name.startswith("unregister_")
        or name.startswith("devm_")
        and "register" in name
        or name.endswith("_register")
        or name.startswith(("proc_create", "debugfs_create", "sysfs_create"))
    )


def _assignment_lhs_has_field(node: Any) -> bool:
    assign = node if _type(node) == "assignment_expression" else _first_descendant_of_types(node, {"assignment_expression"})
    if assign is None:
        return False
    left = _field_child(assign, "left")
    if left is None:
        children = [c for c in getattr(assign, "children", []) or [] if getattr(c, "is_named", True)]
        left = children[0] if children else None
    return bool(left is not None and _has_descendant_type(left, FIELD_TYPES))


def _declaration_owner_type(parent: Any, declarator: Any, source: bytes) -> str:
    if parent is None:
        return ""
    pieces: List[str] = []
    for child in getattr(parent, "children", []) or []:
        if child is declarator or (
            int(getattr(child, "start_byte", -1)) == int(getattr(declarator, "start_byte", -2))
            and int(getattr(child, "end_byte", -1)) == int(getattr(declarator, "end_byte", -2))
        ):
            break
        if _type(child) in {"storage_class_specifier", "type_qualifier"}:
            continue
        if getattr(child, "is_named", True):
            text = normalize_line_identity(_node_text(child, source))
            if text:
                pieces.append(text)
    return " ".join(pieces)[:120]


def _edge_dict(stmt_or_text: Any) -> Dict[str, Any]:
    if isinstance(stmt_or_text, TypedStmt):
        return dict(stmt_or_text.edge or {})
    return dict(classify_text(str(stmt_or_text or "")).edge or {})


def _edge_related(m_edge: Dict[str, Any], o_edge: Dict[str, Any], o_stmt: TypedStmt) -> bool:
    if not m_edge:
        return False
    if _edge_matches(m_edge, o_edge):
        return True
    # A shared owner or initializer region is not a causal M→O relation;
    # verification requires a concrete edge, field, callee, or handler.
    edge_templates = {"ops_register", "dispatch_table", "register_api"}
    if str(m_edge.get("k2_template") or "") in edge_templates and str(o_edge.get("k2_template") or "") in edge_templates:
        return False
    callee = str(m_edge.get("callee") or m_edge.get("handler") or "")
    if callee and callee in set(o_stmt.identifiers or []) | set(o_stmt.calls or []):
        return True
    field = str(m_edge.get("field") or "")
    if field and field in set(o_stmt.fields or []) | set(o_stmt.identifiers or []):
        return True
    return False


def _edge_matches(lhs: Dict[str, Any], rhs: Dict[str, Any]) -> bool:
    if not lhs or not rhs:
        return False
    if lhs.get("edge_id") and rhs.get("edge_id") and lhs.get("edge_id") == rhs.get("edge_id"):
        return True
    if lhs.get("k2_template") != rhs.get("k2_template"):
        return False
    if lhs.get("k2_template") == "ops_register":
        owner_ok = str(lhs.get("owner") or "") and str(lhs.get("owner") or "") == str(rhs.get("owner") or "")
        field_ok = str(lhs.get("field") or "") and str(lhs.get("field") or "") == str(rhs.get("field") or "")
        if owner_ok and field_ok:
            return True
    keys = ["owner", "field", "callee", "api", "handler"]
    common = [key for key in keys if lhs.get(key) and rhs.get(key)]
    return bool(common and all(str(lhs.get(key) or "") == str(rhs.get(key) or "") for key in common))


def _same_scope(lhs: TypedStmt, rhs: TypedStmt) -> bool:
    if lhs.host_function and rhs.host_function and lhs.host_function != rhs.host_function:
        return False
    if lhs.region_kind == "case" or rhs.region_kind == "case":
        if lhs.region_name and rhs.region_name:
            return lhs.region_name == rhs.region_name
        outer = lhs if not lhs.region_name else rhs
        inner = rhs if outer is lhs else lhs
        if outer.host_function and inner.host_function and outer.host_function == inner.host_function:
            # A guard before a switch can constrain operations inside its cases;
            # a guard inside one case must not leak into sibling cases.
            if outer.role in {"if_guard", "loop_guard", "switch_case", "early_return"} and outer.line_no and inner.line_no:
                return outer.line_no < inner.line_no
            if inner.role in {"if_guard", "loop_guard", "switch_case", "early_return"} and outer.line_no and inner.line_no:
                return inner.line_no < outer.line_no
        return False
    if lhs.host_function and rhs.host_function:
        return lhs.host_function == rhs.host_function
    if lhs.region_name and rhs.region_name:
        return lhs.region_name == rhs.region_name
    return False


def _best_symbol(items: Sequence[str]) -> str:
    vals = [str(item or "") for item in items if _identifier_like(str(item or ""))]
    if not vals:
        return ""
    vals.sort(key=lambda s: (len(s), "_" in s, s))
    return vals[-1]


def _identifier_like(value: str) -> bool:
    text = str(value or "")
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text))


def _strip_line_comments(line: str) -> str:
    text = str(line or "")
    out = []
    in_string = False
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if in_string:
            out.append(ch)
            if ch == "\\":
                if i + 1 < len(text):
                    out.append(text[i + 1])
                    i += 2
                    continue
            elif ch == quote:
                in_string = False
            i += 1
            continue
        if ch in {"'", '"'}:
            in_string = True
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt in {"/", "*"}:
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _join_line_slice(lines: Sequence[str], start: int, end: int) -> str:
    if not lines:
        return ""
    lo = max(1, int(start or 1))
    hi = min(len(lines), int(end or len(lines)))
    return "\n".join(lines[lo - 1 : hi])


def _dedupe(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()
    for value in values or []:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


__all__ = [
    "FunctionRange",
    "RegionRange",
    "SourceIndex",
    "TypedStmt",
    "blocks_via_early_return",
    "classify_stmt",
    "classify_text",
    "def_use",
    "dispatch_entry",
    "dominates",
    "enclosing_function_range",
    "find_edge_in_scope",
    "is_exposure_edge",
    "is_mediation_role",
    "is_operation_role",
    "normalize_line_identity",
    "ops_edge",
    "register_api_edge",
    "relation_verdict",
    "source_index",
    "structural_signature",
]
