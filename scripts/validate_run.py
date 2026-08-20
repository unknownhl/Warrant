#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def _load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate(run_dir: Path, expected: int) -> Dict[str, Any]:
    problems: List[str] = []
    task_paths = sorted((run_dir / "tasks").glob("*.json"))
    if len(task_paths) != expected:
        problems.append("expected {} task files, found {}".format(expected, len(task_paths)))
    calls = prompt = completion = 0
    for path in task_paths:
        try:
            task = _load(path)
        except Exception as exc:
            problems.append("{}: unreadable JSON ({})".format(path.name, exc))
            continue
        if not task.get("complete"):
            problems.append("{}: incomplete ({})".format(path.name, task.get("err")))
            continue
        if not str(task.get("final") or "").strip():
            problems.append("{}: no final prediction".format(path.name))
        serialized = json.dumps(task, sort_keys=True).lower()
        for forbidden in ("bug_commit_hash", '"truth"', '"final_ok"', "repo_path", "manifest_path"):
            if forbidden in serialized:
                problems.append("{}: prediction artifact contains forbidden field {}".format(path.name, forbidden))
        verification = task.get("verify") or []
        if not verification:
            problems.append("{}: no admission records".format(path.name))
        for item in verification:
            if item.get("error"):
                problems.append("{}: admission error: {}".format(path.name, item.get("error")))
        for name, duel in (task.get("duels") or {}).items():
            rounds = duel.get("rounds") or []
            if len(rounds) != 2 or any(not value for value in rounds):
                problems.append("{}: {} has incomplete paired-order outputs".format(path.name, name))
        usage = task.get("usage") or {}
        calls += int(usage.get("calls") or 0)
        prompt += int(usage.get("prompt_tokens") or 0)
        completion += int(usage.get("completion_tokens") or 0)
        if int(usage.get("calls") or 0) <= 0:
            problems.append("{}: no LLM calls recorded".format(path.name))
        if int(usage.get("prompt_tokens") or 0) <= 0:
            problems.append("{}: no prompt tokens recorded".format(path.name))
        if int(usage.get("completion_tokens") or 0) <= 0:
            problems.append("{}: no completion tokens recorded".format(path.name))

    summary_path = run_dir / "cra_summary.json"
    if not summary_path.is_file():
        problems.append("missing cra_summary.json")
        summary = {}
    else:
        summary = _load(summary_path)
        if int(summary.get("n") or 0) != expected:
            problems.append("summary n={} (expected {})".format(summary.get("n"), expected))
        if int(summary.get("errors") or 0) != 0:
            problems.append("summary reports {} errors".format(summary.get("errors")))
    return {
        "ok": not problems,
        "run": run_dir.name,
        "expected_tasks": expected,
        "task_files": len(task_paths),
        "usage": {"calls": calls, "prompt_tokens": prompt, "completion_tokens": completion},
        "problems": problems,
        "summary": summary,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--expected", required=True, type=int)
    args = parser.parse_args(argv)
    report = validate(args.run.resolve(), args.expected)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["ok"]:
        print("ERROR: fresh run failed strict validation", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
