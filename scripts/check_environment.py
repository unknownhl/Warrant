#!/usr/bin/env python3
"""Check the local software runtime and non-secret LLM configuration."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PACKAGES = {
    "openai": "2.15.0",
    "tree-sitter": "0.25.2",
    "tree-sitter-c": "0.23.4",
    "tree-sitter-cpp": "0.23.4",
}
OFFICIAL_OPENAI_ENDPOINT = "https://api.openai.com/v1"
OFFICIAL_OPENAI_MODEL = "gpt-5.5"


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key != "OPENAI_API_KEY":
            continue
        if key and key not in os.environ:
            os.environ[key] = value


def _version(distribution: str) -> Optional[str]:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _tree_sitter_check() -> Dict[str, Any]:
    outcome: Dict[str, Any] = {"ok": False, "grammars": {}}
    try:
        from tree_sitter import Language, Parser
    except Exception as exc:
        outcome["error"] = "tree_sitter import failed: {}".format(exc)
        return outcome
    probes = {
        "tree_sitter_c": b"int warrant_probe(void) { return 0; }",
        "tree_sitter_cpp": b"template <typename T> T warrant_probe(T value) { return value; }",
    }
    for module_name, probe in probes.items():
        try:
            module = importlib.import_module(module_name)
            language = module.language()
            try:
                language = Language(language)
            except Exception:
                pass
            parser = Parser()
            if hasattr(parser, "set_language"):
                parser.set_language(language)
            else:
                parser.language = language
            tree = parser.parse(probe)
            ok = (
                tree is not None
                and tree.root_node is not None
                and not bool(tree.root_node.has_error)
            )
            outcome["grammars"][module_name] = bool(ok)
        except Exception as exc:
            outcome["grammars"][module_name] = False
            outcome.setdefault("grammar_errors", {})[module_name] = str(exc)
    outcome["ok"] = all(outcome["grammars"].values())
    return outcome


def _llm_check() -> Dict[str, Any]:
    timeout_value = "120"
    timeout_ok = True
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    placeholder = key.upper() in {
        "YOUR_API_KEY",
        "YOUR_REAL_KEY",
        "CHANGEME",
        "REPLACE_ME",
    } or (key.startswith("<") and key.endswith(">"))
    if placeholder:
        key = ""
    ok = bool(key and timeout_ok)
    return {
        "ok": ok,
        "provider": "openai",
        "provider_supported": True,
        "model": OFFICIAL_OPENAI_MODEL,
        "model_fixed_by_pipeline": True,
        "snapshot_pinned": False,
        "endpoint": OFFICIAL_OPENAI_ENDPOINT,
        "endpoint_configured": True,
        "endpoint_valid": True,
        "endpoint_official": True,
        "timeout_seconds": timeout_value,
        "timeout_valid": timeout_ok,
        "credential_configured": bool(key),
        "credential_placeholder_rejected": placeholder,
        "credential_value": "never displayed",
    }


def inspect_environment() -> Dict[str, Any]:
    git_path = shutil.which("git")
    git_version = None
    if git_path:
        proc = subprocess.run(
            [git_path, "--version"], capture_output=True, text=True, check=False
        )
        git_version = proc.stdout.strip() if proc.returncode == 0 else None
    packages = {name: _version(name) for name in EXPECTED_PACKAGES}
    packages_match = all(packages.get(name) == version for name, version in EXPECTED_PACKAGES.items())
    match = re.search(r"(?:^|\s)(\d+)\.(\d+)\.(\d+)", git_version or "")
    git_supported = bool(match and tuple(int(value) for value in match.groups()) == (2, 25, 1))
    python_exact = sys.version.split()[0] == "3.11.14"
    return {
        "python": {
            "version": sys.version.split()[0],
            "reference_version": "3.11.14",
            "supported": python_exact,
        },
        "git": {
            "version": git_version,
            "required": "2.25.1",
            "ok": bool(git_path and git_version and git_supported),
        },
        "packages": packages,
        "expected_packages": EXPECTED_PACKAGES,
        "package_pins_match": packages_match,
        "tree_sitter": _tree_sitter_check(),
        "llm": _llm_check(),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--require-llm", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    env_file = args.env_file
    if env_file is None:
        configured = os.environ.get("ENV_FILE", "").strip()
        if configured:
            env_file = Path(configured)
        elif (PACKAGE_ROOT / ".env.local").is_file():
            env_file = PACKAGE_ROOT / ".env.local"
        else:
            env_file = PACKAGE_ROOT / ".env"
    if not env_file.is_absolute():
        env_file = PACKAGE_ROOT / env_file
    _load_env_file(env_file)
    report = inspect_environment()
    required = [
        report["python"]["supported"],
        report["git"]["ok"],
        report["package_pins_match"],
        report["tree_sitter"]["ok"],
    ]
    if args.require_llm:
        required.append(report["llm"]["ok"])
    report["ok"] = all(required)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("Python {}: {}".format(report["python"]["version"], "OK" if report["python"]["supported"] else "FAIL"))
        print("Git: {}".format(report["git"]["version"] or "FAIL"))
        print("Dependency pins: {}".format("OK" if report["package_pins_match"] else "FAIL"))
        print("tree-sitter grammars: {}".format("OK" if report["tree_sitter"]["ok"] else "FAIL"))
        llm = report["llm"]
        print(
            "LLM config: {} (provider={}, model={}, endpoint={}, credential={}, timeout={})".format(
                "OK" if llm["ok"] else "INCOMPLETE",
                llm["provider"],
                llm["model"],
                "valid" if llm["endpoint_configured"] and llm["endpoint_valid"] else (
                    "invalid" if llm["endpoint_configured"] else "default/missing"
                ),
                "set" if llm["credential_configured"] else "not set",
                llm["timeout_seconds"] if llm["timeout_valid"] else "invalid",
            )
        )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
