"""Patch-profile and runtime cost helpers used by the Warrant pipeline."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from .schemas import FixInstance, PatchHunk, PatchProfile

def build_patch_profile(fix_instance: FixInstance, patch_hunks: Sequence[PatchHunk]) -> PatchProfile:
    added = sum(len(hunk.added_lines) for hunk in patch_hunks)
    deleted = sum(len(hunk.deleted_lines) for hunk in patch_hunks)
    files = sorted({hunk.file_path for hunk in patch_hunks if hunk.file_path})
    functions = sorted({hunk.function for hunk in patch_hunks if hunk.function})
    return PatchProfile(
        task_id=fix_instance.task_id,
        group_id=fix_instance.group_id,
        added_lines=added,
        deleted_lines=deleted,
        files=files,
        functions=functions,
        change_type=classify_change_type(added, deleted),
        scope=classify_scope(files, functions),
    )


def classify_change_type(added_lines: int, deleted_lines: int) -> str:
    if added_lines > 0 and deleted_lines == 0:
        return "add_only"
    if deleted_lines > 0 and added_lines == 0:
        return "del_only"
    if added_lines > 0 and deleted_lines > 0:
        return "mixed"
    return "no_code_change"


def classify_scope(files: Sequence[str], functions: Sequence[str]) -> str:
    if len(files) <= 1 and len(functions) <= 1:
        return "single_function"
    if len(files) <= 1:
        return "single_file"
    return "multi_file"

# Fixed USD-per-million-token rates used for artifact cost estimates.
LLM_PRICING = {
    "gpt-5.5": {
        "input": 0,
        "cached_input": 0,
        "cache_write": 0,
        "output": 0,
    },
}
_DEFAULT_PRICING_MODEL = "gpt-5.5"


def _rates_for(model: Optional[str]) -> Tuple[Dict[str, float], str]:
    name = str(model or "").strip().lower()
    for key, rates in LLM_PRICING.items():
        if name == key.lower():
            return rates, key
    return LLM_PRICING[_DEFAULT_PRICING_MODEL], _DEFAULT_PRICING_MODEL


def price_usage(usage: Dict[str, int], model: Optional[str]) -> Dict[str, object]:
    rates, priced_as = _rates_for(model)
    prompt = int((usage or {}).get("prompt_tokens", 0))
    completion = int((usage or {}).get("completion_tokens", 0))
    cached = int((usage or {}).get("cached_tokens", 0))
    cache_write = int((usage or {}).get("cache_write_tokens", 0))
    uncached_input = max(0, prompt - cached - cache_write)
    usd = (
        uncached_input * rates["input"]
        + cached * rates["cached_input"]
        + cache_write * rates["cache_write"]
        + completion * rates["output"]
    ) / 1_000_000.0
    return {
        "usd": usd,
        "priced_as": priced_as,
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "cache_write_tokens": cache_write,
        "uncached_input_tokens": uncached_input,
        "completion_tokens": completion,
    }


def summarize_cost(task_usages: Sequence[Dict[str, int]], model: Optional[str]) -> Dict[str, object]:
    """Aggregate per-task usage records into total tokens and USD."""
    total = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
             "cached_tokens": 0, "cache_write_tokens": 0}
    for u in task_usages or []:
        for k in total:
            total[k] += int((u or {}).get(k, 0))
    priced = price_usage(total, model)
    n = max(1, len(task_usages or []))
    rates, priced_as = _rates_for(model)
    return {
        "model": str(model or ""),
        "priced_as": priced_as,
        "pricing_usd_per_mtok": rates,
        "llm_calls": total["calls"],
        "prompt_tokens": total["prompt_tokens"],
        "completion_tokens": total["completion_tokens"],
        "cached_tokens": total["cached_tokens"],
        "cache_write_tokens": total["cache_write_tokens"],
        "cache_hit_rate": round(total["cached_tokens"] / float(total["prompt_tokens"]), 4) if total["prompt_tokens"] else 0.0,
        "total_usd": round(priced["usd"], 4),
        "usd_per_task": round(priced["usd"] / n, 6),
        "usd_per_1k_tasks": round(priced["usd"] / n * 1000, 4),
    }


def _percentile(values: Sequence[float], q: float) -> float:
    xs = sorted(float(v) for v in values if v is not None)
    if not xs:
        return 0.0
    idx = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[idx]


def summarize_effectiveness(task_seconds: Sequence[float],
                            task_calls: Optional[Sequence[int]] = None,
                            wall_seconds: Optional[float] = None) -> Dict[str, object]:
    """Summarize selection-stage latency and throughput."""
    secs = [float(s) for s in (task_seconds or []) if s is not None]
    n = len(secs)
    out = {
        "num_tasks": n,
        "per_sample_seconds_mean": round(sum(secs) / n, 3) if n else 0.0,
        "per_sample_seconds_median": round(_percentile(secs, 0.5), 3),
        "per_sample_seconds_p90": round(_percentile(secs, 0.9), 3),
        "per_sample_seconds_max": round(max(secs), 3) if secs else 0.0,
        "cpu_seconds_total": round(sum(secs), 1),
        "note": "per-sample wall time of the selection pipeline; recall/candidate-generation time is measured separately",
    }
    if task_calls:
        calls = [int(c) for c in task_calls]
        out["llm_calls_per_sample_mean"] = round(sum(calls) / float(len(calls)), 2) if calls else 0.0
        out["llm_calls_per_sample_max"] = max(calls) if calls else 0
    if wall_seconds is not None:
        out["wall_seconds_total"] = round(float(wall_seconds), 1)
        out["throughput_tasks_per_min"] = round(n / (float(wall_seconds) / 60.0), 2) if wall_seconds else 0.0
    return out
