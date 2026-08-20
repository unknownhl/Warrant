#!/usr/bin/env python
"""Run the four-stage Warrant selection pipeline on generated recall inputs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from typing import Dict, List

from causalwitness import cra, metrics, vszz
from causalwitness.lve.llm_client import OFFICIAL_OPENAI_MODEL, ask_json
from causalwitness.repo_resolver import resolve_repo_path


TOPK = 6
VERIFY_DEPTH = 16
VERIFY_EXTEND = 24
MAX_SELECTION_DUELS = 5
BLAME_WEIGHT = 2.0
MESSAGE_WEIGHT = 2.0

ARGS = None
DIRS: Dict[str, str] = {}
POOLDIRS: List[Dict[str, str]] = []
POOLWEIGHTS: List[float] = []

MESSAGE_SYSTEM = (
    "You are ranking candidate commits by how likely each INTRODUCED the vulnerability "
    "that a security fix repairs. You get the fix's description (identifiers removed) and "
    "a numbered list of candidate commit subject lines (each describes that commit's own "
    "intent). Vulnerabilities are usually introduced by commits that ADD the feature, "
    "driver, code path, or handling that the flaw lives in — not by later cleanups, "
    "renames, or unrelated work in the same area. Rank by plausibility of having created "
    "the flawed code or path. Respond with strict JSON: "
    '{"top": [<up to 8 candidate numbers, most likely first>]}.'
)


def message_rerank(repo: str, fix: str, candidates: List[str]):
    listing = []
    for index, commit in enumerate(candidates, start=1):
        try:
            subject = subprocess.check_output(
                ["git", "-C", repo, "log", "-1", "--format=%s", commit],
                stderr=subprocess.DEVNULL,
            ).decode("utf-8", "replace").strip()[:110]
        except Exception:
            subject = ""
        listing.append({"n": index, "subject": subject})
    try:
        response = ask_json(
            {
                "security_fix_description_sanitized": cra.sanitized_message(repo, fix),
                "candidates": listing,
                "answer_format": {"top": "up to 8 numbers, most likely first"},
            },
            MESSAGE_SYSTEM,
        )
        positions = [int(value) for value in (response.get("top") or []) if str(value).isdigit()]
        ordered = [candidates[position - 1] for position in positions if 1 <= position <= len(candidates)]
        return ordered, cra._usage_of(response, calls=1)
    except Exception:
        return [], cra._zero_usage(calls=1)


def _rrf(weighted_lists, k: float = 6.0) -> List[str]:
    scores: Dict[str, float] = {}
    for weight, ordered in weighted_lists:
        for position, commit in enumerate(ordered):
            scores[commit] = scores.get(commit, 0.0) + weight / (k + position + 1)
    return sorted(scores, key=lambda commit: -scores[commit])


def _safe_error(exc: Exception) -> str:
    text = str(exc)
    for value in (ARGS.repo_root, ARGS.rec_root, ARGS.pool_root, ARGS.out):
        if value:
            text = text.replace(os.path.abspath(value), "<local-path>")
    return text[:200]


def work(fix_prefix: str):
    out_path = os.path.join(ARGS.out, "tasks", fix_prefix + ".json")
    task_dir = DIRS[fix_prefix]
    started = time.time()
    usage = cra._zero_usage()
    try:
        with open(os.path.join(task_dir, "task.json"), "r", encoding="utf-8") as handle:
            task = json.load(handle)
        with open(os.path.join(task_dir, "patch_profile.json"), "r", encoding="utf-8") as handle:
            profile = json.load(handle)
        with open(os.path.join(task_dir, "patch_hunks.json"), "r", encoding="utf-8") as handle:
            hunks = json.load(handle)
        fix = str(task["fix_group"]["commits"][0])
        repo = resolve_repo_path(
            str(task["repo_name"]),
            repo_root=ARGS.repo_root,
            expected_commit=fix,
        )
        source_file = cra.pick_source_file(hunks, profile)

        channel_orders = []
        for channel_index, channel in enumerate(POOLDIRS):
            channel_task = channel.get(fix_prefix)
            if not channel_task:
                continue
            with open(
                os.path.join(channel_task, "candidate_retrieval_summary.json"),
                "r",
                encoding="utf-8",
            ) as handle:
                candidates = json.load(handle).get("candidates", [])
            order: List[str] = []
            seen = set()
            for candidate in candidates:
                commit = str(candidate.get("commit") or "")[:12]
                if commit and commit not in seen:
                    seen.add(commit)
                    order.append(commit)
            if order:
                weight = POOLWEIGHTS[channel_index] if channel_index < len(POOLWEIGHTS) else 1.0
                channel_orders.append((weight, order))

        blame_order: List[str] = []
        blame = vszz.vszz_candidates(repo, fix, hunks)
        for commit in (
            [
                vszz.vszz_pick(repo, blame, "last_newest") or "",
                vszz.vszz_pick(repo, blame, "origin_oldest") or "",
            ]
            + blame.get("lasts", [])
            + blame.get("origins", [])
        ):
            commit = commit[:12]
            if commit and commit != fix_prefix and commit not in blame_order:
                blame_order.append(commit)

        fusion_inputs = list(channel_orders)
        if blame_order:
            fusion_inputs.append((BLAME_WEIGHT, blame_order))
        provisional = _rrf(fusion_inputs)
        message_order: List[str] = []
        if provisional:
            message_order, message_usage = message_rerank(repo, fix, provisional[:40])
            cra._add_usage(usage, message_usage)
        ranked = _rrf(
            fusion_inputs
            + ([(MESSAGE_WEIGHT, message_order)] if message_order else [])
        )
        shortlist = ranked[:TOPK]
        incumbent = shortlist[0] if shortlist else ""

        verification = []

        def verify_one(commit: str, position: int) -> None:
            if not source_file:
                result = {
                    "introduced": False,
                    "confidence": 0.0,
                    "evidence": "",
                    "score": 0.0,
                    "error": "no_source_file",
                }
            else:
                result = cra.verify_candidate_v3(repo, fix, hunks, source_file, commit)
                cra._add_usage(usage, result.get("usage") or {})
            result.update(commit=commit, shortlist_pos=position)
            verification.append(result)

        depth_used = min(VERIFY_DEPTH, len(ranked))
        for position, commit in enumerate(ranked[:depth_used]):
            verify_one(commit, position)
        if not any(item.get("introduced") for item in verification) and VERIFY_EXTEND > depth_used:
            extended_depth = min(VERIFY_EXTEND, len(ranked))
            for position, commit in enumerate(ranked[depth_used:extended_depth], depth_used):
                verify_one(commit, position)
            depth_used = extended_depth

        positives = [item for item in verification if item.get("introduced")]
        evidence = {item["commit"]: item.get("evidence", "") for item in verification}
        duel_log = {}

        def play(first: str, second: str):
            if not source_file:
                return {"winner": None, "consistent": False, "rounds": []}
            result = cra.duel(
                repo,
                fix,
                hunks,
                source_file,
                first,
                second,
                evidence.get(first, ""),
                evidence.get(second, ""),
            )
            cra._add_usage(usage, result.get("usage") or {})
            return result

        challenger = positives[0]["commit"] if positives else None
        final = incumbent
        if challenger:
            for duel_index, item in enumerate(positives[1:1 + MAX_SELECTION_DUELS], start=1):
                duel_result = play(challenger, item["commit"])
                duel_log["selection_{0}".format(duel_index)] = duel_result
                if duel_result.get("winner") == item["commit"]:
                    challenger = item["commit"]
            if challenger != incumbent:
                duel_result = play(challenger, incumbent)
                duel_log["dethrone"] = duel_result
                if duel_result.get("winner") == challenger:
                    final = challenger

        output = {
            "fx": fix_prefix,
            "pool_size": len(ranked),
            "shortlist": shortlist,
            "incumbent": incumbent,
            "verify_depth_used": depth_used,
            "n_positives": len(positives),
            "verify": verification,
            "duels": duel_log,
            "final": final,
            "wall_seconds": round(time.time() - started, 3),
            "usage": usage,
            "usd": round(metrics.price_usage(usage, OFFICIAL_OPENAI_MODEL)["usd"], 6),
            "complete": bool(final),
        }
        if not final:
            output["err"] = "no_prediction"
    except Exception as exc:
        output = {
            "fx": fix_prefix,
            "err": _safe_error(exc),
            "wall_seconds": round(time.time() - started, 3),
            "usage": usage,
            "complete": False,
        }
    temp_path = out_path + ".tmp"
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=1)
    os.replace(temp_path, out_path)
    return output


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default="repositories")
    parser.add_argument("--rec-root", required=True)
    parser.add_argument("--pool-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    return parser


def main(argv=None):
    global ARGS, DIRS, POOLDIRS, POOLWEIGHTS
    ARGS = build_argparser().parse_args(argv)
    if ARGS.workers < 1 or ARGS.limit < 0:
        raise SystemExit("workers must be positive and limit must be non-negative")
    os.makedirs(os.path.join(ARGS.out, "tasks"), exist_ok=True)
    DIRS = cra.collect_task_dirs(ARGS.rec_root)

    roots = [root.strip() for root in ARGS.pool_root.split(",") if root.strip()]
    manifest_weights: List[float] = []
    if len(roots) == 1:
        manifest_path = os.path.join(roots[0], "channels_manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, "r", encoding="utf-8") as handle:
                entries = json.load(handle).get("channels") or []
            base = roots[0]
            roots = [os.path.join(base, str(entry["name"])) for entry in entries]
            manifest_weights = [float(entry.get("weight", 1.0)) for entry in entries]
    if not roots:
        raise SystemExit("no recall channels found")
    POOLDIRS = [cra.collect_task_dirs(root) for root in roots]
    POOLWEIGHTS = manifest_weights or [1.0] * len(POOLDIRS)

    todo = sorted(DIRS)
    if ARGS.limit:
        todo = todo[:ARGS.limit]
    if not todo:
        raise SystemExit("no recall tasks found")
    print("tasks={0} channels={1}".format(len(todo), len(POOLDIRS)), flush=True)

    outputs = []
    wall_started = time.time()
    if ARGS.workers == 1:
        for position, fix_prefix in enumerate(todo, start=1):
            outputs.append(work(fix_prefix))
            if position % 25 == 0:
                print("progress {0}/{1}".format(position, len(todo)), flush=True)
    else:
        with Pool(ARGS.workers) as pool:
            for position, output in enumerate(pool.imap_unordered(work, todo), start=1):
                outputs.append(output)
                if position % 25 == 0:
                    print("progress {0}/{1}".format(position, len(todo)), flush=True)

    complete = [output for output in outputs if output and output.get("complete")]
    effectiveness = metrics.summarize_effectiveness(
        [output.get("wall_seconds") for output in complete],
        task_calls=[int((output.get("usage") or {}).get("calls", 0)) for output in complete],
        wall_seconds=time.time() - wall_started,
    )
    cost = metrics.summarize_cost(
        [output.get("usage") or {} for output in complete], OFFICIAL_OPENAI_MODEL
    )
    summary = {
        "n": len(complete),
        "errors": len(outputs) - len(complete),
        "config": {
            "topk": TOPK,
            "verify_depth": VERIFY_DEPTH,
            "verify_extend": VERIFY_EXTEND,
            "max_selection_duels": MAX_SELECTION_DUELS,
            "blame_weight": BLAME_WEIGHT,
            "message_weight": MESSAGE_WEIGHT,
            "channels": len(POOLDIRS),
            "model": OFFICIAL_OPENAI_MODEL,
        },
        "effectiveness": effectiveness,
        "cost": cost,
    }
    with open(os.path.join(ARGS.out, "cra_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=1)
    print("Warrant completed={0}/{1} errors={2}".format(len(complete), len(outputs), summary["errors"]))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
