"""Official OpenAI JSON client used by the Warrant semantic stages."""

from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class LLMUnavailable(RuntimeError):
    """Raised when no configured LLM can return a valid JSON object."""


_ENV_LOADED = False
OFFICIAL_OPENAI_BASE_URL = "https://api.openai.com/v1"
OFFICIAL_OPENAI_MODEL = "gpt-5.5"


@dataclass
class LLMSettings:
    model: str = OFFICIAL_OPENAI_MODEL
    api_key: Optional[str] = field(default=None, repr=False)
    timeout: int = 120


def settings_from_env(model: Optional[str] = None) -> Optional[LLMSettings]:
    _load_env_file_once()
    requested_model = (model or "").strip()
    if requested_model and requested_model != OFFICIAL_OPENAI_MODEL:
        raise LLMUnavailable("Warrant requires the OpenAI model " + OFFICIAL_OPENAI_MODEL)
    return LLMSettings(
        model=OFFICIAL_OPENAI_MODEL,
        api_key=_api_key_from_env(),
        timeout=120,
    )


def ask_json(
    payload: Dict[str, Any],
    system_prompt: str,
    *,
    model: Optional[str] = None,
    settings: Optional[LLMSettings] = None,
    retry_system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """Call the configured model and parse or repair its JSON response locally.

    Raises LLMUnavailable on missing credentials, transport errors, or invalid
    JSON after local repair. Requests are restricted to the official OpenAI API
    and the fixed main-experiment model handle.
    """

    settings = settings or settings_from_env(model=model)
    if settings.model != OFFICIAL_OPENAI_MODEL:
        raise LLMUnavailable("Warrant requires the OpenAI model " + OFFICIAL_OPENAI_MODEL)
    if not settings.api_key:
        raise LLMUnavailable("OpenAI API key is not set")

    prompt = retry_system_prompt or system_prompt
    try:
        data, usage = _openai_json(settings, payload, prompt)
    except Exception as exc:
        raise LLMUnavailable(str(exc)) from exc
    data["_lve_llm_request"] = _request_stats(prompt, _payload_json(payload), usage)
    return data


def _openai_json(settings: LLMSettings, payload: Dict[str, Any], system_prompt: str) -> Tuple[Dict[str, Any], Any]:
    OpenAI = _openai_client_class()
    if OpenAI is None:
        raise LLMUnavailable("the pinned OpenAI SDK is unavailable")
    client = OpenAI(
        api_key=settings.api_key,
        base_url=OFFICIAL_OPENAI_BASE_URL,
        timeout=settings.timeout,
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": _payload_json(payload)},
    ]
    request_kwargs: Dict[str, Any] = {
        "model": settings.model,
        "messages": messages,
        "temperature": 0,
    }
    if _json_response_format_enabled(settings):
        request_kwargs["response_format"] = {"type": "json_object"}
    _apply_generation_controls(request_kwargs)
    response, used_kwargs = _sdk_chat_completion_with_retries(client, request_kwargs)
    content = response.choices[0].message.content or ""
    result = _loads_json_object(content)
    usage = _usage_dict(getattr(response, "usage", None))
    usage["http_attempts"] = int(used_kwargs.get("_http_attempts") or 1)
    return result, usage

def _sdk_chat_completion_with_retries(client: Any, request_kwargs: Dict[str, Any]):
    attempts = [dict(request_kwargs)]
    for key in ("response_format", "temperature"):
        if key in request_kwargs:
            retry = dict(request_kwargs)
            retry.pop(key, None)
            attempts.append(retry)
    last_exc: Optional[Exception] = None
    seen = set()
    for attempt in attempts:
        signature = json.dumps({k: attempt.get(k) for k in ("response_format", "temperature")}, sort_keys=True, default=str)
        if signature in seen:
            continue
        seen.add(signature)
        try:
            response = client.chat.completions.create(**attempt)
            attempt["_http_attempts"] = len(seen)
            return response, attempt
        except Exception as exc:
            last_exc = exc
            message = str(exc).lower()
            if not any(term in message for term in ("response_format", "json_object", "temperature", "unsupported", "unknown", "invalid_request")):
                raise
            continue
    if last_exc:
        raise last_exc
    raise LLMUnavailable("LVE LLM SDK request failed")

def _payload_json(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def _loads_json_object(text: str) -> Dict[str, Any]:
    original = text or ""
    stripped = original.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`").strip()
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    candidates = [stripped]
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end >= start:
        candidates.append(stripped[start : end + 1])
    repaired_candidates = []
    for candidate in candidates:
        repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
        repaired = repaired.replace("\ufeff", "").strip()
        if repaired and repaired != candidate:
            repaired_candidates.append(repaired)
    candidates.extend(repaired_candidates)
    decoder = json.JSONDecoder()
    for candidate in _unique(candidates):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    for idx, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            data, _ = decoder.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    raise LLMUnavailable("LVE LLM JSON parse failed; raw_snippet={0}".format(_snippet(original)))

def _request_stats(system_prompt: str, payload_text: str, usage: Any = None) -> Dict[str, Any]:
    prompt_chars = len(system_prompt or "") + len(payload_text or "")
    stats: Dict[str, Any] = {
        "payload_chars": len(payload_text or ""),
        "system_prompt_chars": len(system_prompt or ""),
        "prompt_chars": prompt_chars,
        "estimated_prompt_tokens": max(1, (prompt_chars + 3) // 4),
    }
    usage_dict = _usage_dict(usage)
    if usage_dict:
        stats["provider_usage"] = usage_dict
        stats["http_attempts"] = int(usage_dict.get("http_attempts") or 1)
    else:
        stats["http_attempts"] = 1
    return stats


def _usage_dict(usage: Any) -> Dict[str, Any]:
    if not usage:
        return {}
    if isinstance(usage, dict):
        raw = dict(usage)
        details = raw.get("prompt_tokens_details")
    else:
        raw = {name: getattr(usage, name, None) for name in ("prompt_tokens", "completion_tokens", "total_tokens", "input_tokens", "output_tokens")}
        details = getattr(usage, "prompt_tokens_details", None)
    out = {key: value for key, value in raw.items() if isinstance(value, (int, float))}
    # cache-read tokens (billed at the cheaper cached-input tier) live in the
    # nested prompt_tokens_details, in dict or SDK-object form depending on the
    # transport.  Surface them flat so cost accounting can discount them.
    cached = details.get("cached_tokens") if isinstance(details, dict) else getattr(details, "cached_tokens", None)
    if isinstance(cached, (int, float)):
        out["cached_tokens"] = cached
    return out


def _openai_client_class():
    try:
        from openai import OpenAI
    except Exception:
        return None
    return OpenAI

def _api_key_from_env() -> Optional[str]:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    return value or None


def _apply_generation_controls(body: Dict[str, Any]) -> None:
    # An output-token cap can truncate required JSON fields.
    return


def _json_response_format_enabled(settings: Optional[LLMSettings] = None) -> bool:
    """The fixed OpenAI model supports JSON-object responses."""

    return True

def _load_env_file_once() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    for path in _candidate_env_paths():
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key == "OPENAI_API_KEY" and key not in os.environ:
                        os.environ[key] = value
        except Exception:
            continue


def _candidate_env_paths():
    cwd = os.getcwd()
    yield os.path.join(cwd, ".env")
    yield os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), ".env")


def _unique(items):
    seen = set()
    out = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _snippet(text: str, limit: int = 480) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]
