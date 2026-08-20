"""Unified diff hunk parsing for task reports and patch profiles."""

from __future__ import annotations

import re
from typing import List, Optional

from .schemas import PatchHunk


HUNK_RE = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:\s*(.*))?")
CONTROL_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "return",
    "sizeof",
    "case",
    "catch",
    "do",
    "else",
    "try",
}


def parse_patch_hunks(patch_text: str) -> List[PatchHunk]:
    hunks = []
    current_file = None
    current_hunk = None
    old_line = 0
    new_line = 0

    for raw_line in patch_text.splitlines():
        line = raw_line.rstrip("\n")
        if line.startswith("diff --git "):
            current_file = _file_from_diff_header(line)
            current_hunk = None
            continue
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            continue
        if line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
            current_file = line[4:].strip()
            if current_file.startswith("b/"):
                current_file = current_file[2:]
            continue

        match = HUNK_RE.match(line)
        if match and current_file:
            old_start = int(match.group(1))
            old_count = int(match.group(2) or "1")
            new_start = int(match.group(3))
            new_count = int(match.group(4) or "1")
            current_hunk = PatchHunk(
                file_path=current_file,
                old_start=old_start,
                old_count=old_count,
                new_start=new_start,
                new_count=new_count,
                function=_extract_function_from_hunk_context(match.group(5) or ""),
            )
            hunks.append(current_hunk)
            old_line = old_start
            new_line = new_start
            continue

        if current_hunk is None:
            continue
        if old_line >= current_hunk.old_start + current_hunk.old_count and new_line >= current_hunk.new_start + current_hunk.new_count:
            current_hunk = None
            continue
        if line.startswith("\\ No newline"):
            continue
        if line.startswith("+") and not line.startswith("+++"):
            current_hunk.added_lines.append(line[1:])
            current_hunk.added_line_numbers.append(new_line)
            new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            current_hunk.deleted_lines.append(line[1:])
            current_hunk.deleted_line_numbers.append(old_line)
            old_line += 1
        else:
            content = line[1:] if line.startswith(" ") else line
            current_hunk.context_lines.append(content)
            current_hunk.context_line_numbers.append(old_line)
            old_line += 1
            new_line += 1

    return hunks


def _file_from_diff_header(line: str) -> Optional[str]:
    parts = line.split()
    if len(parts) >= 4:
        path = parts[3]
        return path[2:] if path.startswith("b/") else path
    return None


def _extract_function_from_hunk_context(context: str) -> Optional[str]:
    if not context or "(" not in context:
        return None
    before = context.split("(", 1)[0].strip()
    if not before:
        return None
    tokens = before.replace("*", " ").split()
    if not tokens:
        return None
    name = tokens[-1]
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name) and name not in CONTROL_KEYWORDS:
        return name
    return None
