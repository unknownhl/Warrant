#!/usr/bin/env python3
"""Score completed Warrant predictions against dataset labels."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


class ScoreError(RuntimeError):
    pass


def _load_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ScoreError("cannot read JSON {}: {}".format(path.name, exc)) from exc


def _commit_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    text = str(value or "").strip().lower()
    return [text] if text else []


def _same_commit(left: Any, right: Any, minimum: int = 7) -> bool:
    a = str(left or "").strip().lower()
    b = str(right or "").strip().lower()
    return len(a) >= minimum and len(b) >= minimum and (
        a.startswith(b) or b.startswith(a)
    )


def _dataset_index(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = _load_json(path)
    if not isinstance(rows, list) or not rows:
        raise ScoreError("dataset must be a non-empty JSON array")

    index: Dict[str, Dict[str, Any]] = {}
    for position, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ScoreError("dataset row {} is not an object".format(position))
        fix = str(row.get("fix_commit_hash") or "").strip().lower()
        truths = _commit_list(row.get("bug_commit_hash"))
        if len(fix) < 12 or not truths:
            raise ScoreError(
                "dataset row {} lacks fix_commit_hash or bug_commit_hash".format(
                    position
                )
            )
        key = fix[:12]
        if key in index:
            raise ScoreError("duplicate fix commit prefix: {}".format(key))
        index[key] = {"fix": fix, "truths": truths}
    return index


def _result_key(fix: str, expected: Dict[str, Dict[str, Any]]) -> str:
    matches = [
        key
        for key, record in expected.items()
        if _same_commit(fix, record["fix"])
    ]
    if len(matches) != 1:
        raise ScoreError("result fx does not uniquely match the dataset: {}".format(fix))
    return matches[0]


def _result_index(
    directory: Path, expected: Dict[str, Dict[str, Any]]
) -> Dict[str, Dict[str, Any]]:
    if not directory.is_dir():
        raise ScoreError("results directory does not exist")

    index: Dict[str, Dict[str, Any]] = {}
    for path in sorted(directory.glob("*.json")):
        value = _load_json(path)
        if not isinstance(value, dict):
            raise ScoreError("result {} is not an object".format(path.name))
        fix = str(value.get("fx") or "").strip().lower()
        if len(fix) < 7:
            raise ScoreError("result {} lacks a usable fx".format(path.name))
        key = _result_key(fix, expected)
        if key in index:
            raise ScoreError("duplicate result for {}".format(key))
        index[key] = value
    return index


def score(dataset: Path, results: Path) -> Dict[str, Any]:
    expected = _dataset_index(dataset)
    observed = _result_index(results, expected)

    exact = wrong = no_output = incomplete = 0
    for key, task in observed.items():
        complete = task.get("complete") is True
        prediction = str(task.get("final") or "").strip().lower()
        if not complete:
            incomplete += 1
        if not complete or not prediction:
            no_output += 1
        elif any(_same_commit(prediction, truth) for truth in expected[key]["truths"]):
            exact += 1
        else:
            wrong += 1

    dataset_records = len(expected)
    result_records = len(observed)
    return {
        "dataset_records": dataset_records,
        "result_records": result_records,
        "exact": exact,
        "wrong": wrong,
        "no_output": no_output,
        "incomplete": incomplete,
        "coverage": result_records / dataset_records,
        "exact_at_1": exact / result_records if result_records else 0.0,
    }


def _emit(report: Dict[str, Any], output: Optional[Path]) -> None:
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    sys.stdout.write(rendered)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expected-results", type=int)
    parser.add_argument("--reference-exact", type=int)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.expected_results is not None and args.expected_results < 0:
            raise ScoreError("--expected-results must be non-negative")
        if args.reference_exact is not None and args.reference_exact < 0:
            raise ScoreError("--reference-exact must be non-negative")
        report = score(args.dataset, args.results)
        failures = []
        if (
            not args.allow_partial
            and report["result_records"] != report["dataset_records"]
        ):
            failures.append("result coverage is incomplete")
        if (
            args.expected_results is not None
            and report["result_records"] != args.expected_results
        ):
            failures.append(
                "expected {} results, found {}".format(
                    args.expected_results, report["result_records"]
                )
            )
        if args.reference_exact is not None:
            report["reported_main_exact"] = args.reference_exact
            report["matches_reported_main_result"] = (
                report["exact"] == args.reference_exact
            )
        _emit(report, args.out)
        for failure in failures:
            print("ERROR: " + failure, file=sys.stderr)
        return 1 if failures else 0
    except ScoreError as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
