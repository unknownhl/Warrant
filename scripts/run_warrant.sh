#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PACKAGE_ROOT"

load_env_file() {
  local env_file="$1" line key value
  [[ -f "$env_file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ "$line" =~ ^[[:space:]]*$ || "$line" =~ ^[[:space:]]*# ]] && continue
    [[ "$line" =~ ^[[:space:]]*export[[:space:]]+(.+)$ ]] && line="${BASH_REMATCH[1]}"
    if [[ "$line" =~ ^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)[[:space:]]*=(.*)$ ]]; then
      key="${BASH_REMATCH[1]}"
      value="${BASH_REMATCH[2]}"
      case "$key" in
        OPENAI_API_KEY) ;;
        *) continue ;;
      esac
      value="${value#"${value%%[![:space:]]*}"}"
      value="${value%"${value##*[![:space:]]}"}"
      if [[ "$value" == \"*\" && "$value" == *\" && ${#value} -ge 2 ]]; then
        value="${value:1:${#value}-2}"
      elif [[ "$value" == \'*\' && "$value" == *\' && ${#value} -ge 2 ]]; then
        value="${value:1:${#value}-2}"
      fi
      [[ -z "${!key+x}" ]] && export "$key=$value"
    fi
  done < "$env_file"
  return 0
}

if [[ -n "${ENV_FILE:-}" ]]; then
  ACTIVE_ENV="$ENV_FILE"
  [[ "$ACTIVE_ENV" != /* ]] && ACTIVE_ENV="$PACKAGE_ROOT/$ACTIVE_ENV"
  load_env_file "$ACTIVE_ENV"
elif [[ -f "$PACKAGE_ROOT/.env.local" ]]; then
  ACTIVE_ENV="$PACKAGE_ROOT/.env.local"
  load_env_file "$ACTIVE_ENV"
else
  ACTIVE_ENV="$PACKAGE_ROOT/.env"
fi
if [[ "$ACTIVE_ENV" != "$PACKAGE_ROOT/.env" ]]; then
  load_env_file "$PACKAGE_ROOT/.env"
else
  load_env_file "$ACTIVE_ENV"
fi

usage() {
  echo "Usage: $0 <smoke|recall|select|full> <kernel400|crossrepo50>"
  echo "Set REPO_ROOT, PYTHON_BIN, RUN_ID, or ENV_FILE as needed."
  echo "NUM_WORKERS and LIMIT apply only to split recall/select runs."
}

ACTION="${1:-smoke}"
BENCHMARK="${2:-kernel400}"
case "$ACTION" in
  -h|--help|help)
    usage
    exit 0
    ;;
  smoke|recall|select|full) ;;
  *)
    echo "Unknown action: $ACTION" >&2
    usage >&2
    exit 2
    ;;
esac

case "${BENCHMARK,,}" in
  kernel|kernel400|linux400)
    BENCHMARK="kernel400"
    DATASET="$PACKAGE_ROOT/datasets/Security_LINUX400.json"
    TOTAL=400
    EXPECTED_MAIN_EXACT=369
    FULL_WORKERS=10
    REPOSITORIES=("torvalds/linux")
    ;;
  crossrepo|crossrepo50|nonlinux50)
    BENCHMARK="crossrepo50"
    DATASET="$PACKAGE_ROOT/datasets/Security_NONLINUX50.json"
    TOTAL=50
    EXPECTED_MAIN_EXACT=40
    FULL_WORKERS=8
    REPOSITORIES=(
      "curl/curl" "qemu/qemu" "wireshark/wireshark" "openssl"
      "httpd" "openjpeg" "FFmpeg/FFmpeg" "ImageMagick"
    )
    ;;
  *)
    echo "Unknown benchmark: $BENCHMARK" >&2
    usage >&2
    exit 2
    ;;
esac

PYTHON_BIN="${PYTHON_BIN:-python3}"
REPO_ROOT="${REPO_ROOT:-$PACKAGE_ROOT/repositories}"
[[ "$REPO_ROOT" != /* ]] && REPO_ROOT="$PACKAGE_ROOT/$REPO_ROOT"
export PYTHONPATH="$PACKAGE_ROOT/src"
export PYTHONDONTWRITEBYTECODE=1

# Accept only the API key; discard ambient provider and method overrides.
unset PROVIDER MODEL API_KEY OPENAI_BASE_URL OPENAI_API_BASE OPENAI_MODEL
while IFS='=' read -r env_name _; do
  case "$env_name" in
    OPENAI_API_KEY) ;;
    CAUSALWITNESS_*|CRA_*|WARRANT_*) unset "$env_name" ;;
  esac
done < <(env)
export CAUSALWITNESS_ALLOW_DEGRADED_PARSER=0
export CAUSALWITNESS_GIT_WRITE_COMMIT_GRAPH=0
export CAUSALWITNESS_GIT_WRITE_BITMAP_REPACK=0
export CAUSALWITNESS_DIFF_CAP=8000

if [[ "$ACTION" == "smoke" ]]; then
  LIMIT=10
  RECALL_WORKERS=8
  SELECT_WORKERS=5
elif [[ "$ACTION" == "full" ]]; then
  LIMIT=0
  RECALL_WORKERS=8
  SELECT_WORKERS="$FULL_WORKERS"
else
  LIMIT="${LIMIT:-0}"
  RECALL_WORKERS="${NUM_WORKERS:-8}"
  SELECT_WORKERS="${NUM_WORKERS:-8}"
fi
if [[ ! "$LIMIT" =~ ^(0|[1-9][0-9]*)$ ]] \
  || [[ ! "$RECALL_WORKERS" =~ ^[1-9][0-9]*$ ]] \
  || [[ ! "$SELECT_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  echo "LIMIT must be non-negative and NUM_WORKERS must be positive." >&2
  exit 2
fi

if [[ "$ACTION" == "select" && -z "${RUN_ID:-}" ]]; then
  echo "select requires RUN_ID from an existing recall run." >&2
  exit 2
fi
RUN_ID="${RUN_ID:-${BENCHMARK}-${ACTION}-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "RUN_ID may contain only letters, digits, dot, underscore, and hyphen." >&2
  exit 2
fi
RUN_ROOT="$PACKAGE_ROOT/artifacts/$RUN_ID"
RECALL_DIR="$RUN_ROOT/recall"
RESULT_DIR="$RUN_ROOT/results"

check_repositories() {
  local relative target shallow
  for relative in "${REPOSITORIES[@]}"; do
    target="$REPO_ROOT/$relative"
    if [[ ! -d "$target/.git" ]]; then
      echo "Missing repository: $relative" >&2
      echo "Run: ./scripts/fetch_repositories.sh $BENCHMARK" >&2
      exit 2
    fi
    shallow="$(git -C "$target" rev-parse --is-shallow-repository)"
    if [[ "$shallow" != "false" ]]; then
      echo "Full Git history is required: $relative" >&2
      exit 2
    fi
  done
}

preflight() {
  local require_llm="$1" command=("$PYTHON_BIN" "$PACKAGE_ROOT/scripts/check_environment.py" --env-file "$ACTIVE_ENV")
  [[ "$require_llm" == "1" ]] && command+=(--require-llm)
  "${command[@]}"
  check_repositories
}

expected_from_limit() {
  if (( LIMIT > 0 && LIMIT < TOTAL )); then
    echo "$LIMIT"
  else
    echo "$TOTAL"
  fi
}

run_recall() {
  local require_llm="${1:-0}" expected command
  expected="$(expected_from_limit)"
  if [[ -e "$RECALL_DIR/channels_manifest.json" ]]; then
    echo "Recall output already exists; choose a new RUN_ID: $RUN_ID" >&2
    exit 2
  fi
  preflight "$require_llm"
  mkdir -p "$RECALL_DIR"
  command=(
    "$PYTHON_BIN" -B -m causalwitness.recall_runner
    --dataset "$DATASET"
    --repo-root "$REPO_ROOT"
    --out "$RECALL_DIR"
    --workers "$RECALL_WORKERS"
  )
  (( LIMIT > 0 )) && command+=(--limit "$LIMIT")
  "${command[@]}"
  "$PYTHON_BIN" -B "$PACKAGE_ROOT/scripts/validate_recall.py" \
    --root "$RECALL_DIR" --expected "$expected"
}

run_select() {
  local expected recall_count command score_command
  if [[ ! -e "$RECALL_DIR/channels_manifest.json" ]]; then
    echo "Recall artifacts not found for RUN_ID=$RUN_ID" >&2
    exit 2
  fi
  if [[ -d "$RESULT_DIR/tasks" ]] && find "$RESULT_DIR/tasks" -type f -name '*.json' -print -quit | grep -q .; then
    echo "Selection output already exists; choose a new RUN_ID." >&2
    exit 2
  fi
  recall_count="$(find "$RECALL_DIR/stmt_provenance" -mindepth 1 -maxdepth 1 -type d | wc -l)"
  expected="$recall_count"
  if (( expected < 1 || expected > TOTAL )); then
    echo "Unexpected recall task count: $expected" >&2
    exit 2
  fi
  preflight 1
  "$PYTHON_BIN" -B "$PACKAGE_ROOT/scripts/validate_recall.py" \
    --root "$RECALL_DIR" --expected "$expected"
  mkdir -p "$RESULT_DIR"
  command=(
    "$PYTHON_BIN" -B -m causalwitness.cra_pipeline
    --repo-root "$REPO_ROOT"
    --rec-root "$RECALL_DIR/stmt_provenance"
    --pool-root "$RECALL_DIR"
    --out "$RESULT_DIR"
    --workers "$SELECT_WORKERS"
  )
  (( expected < TOTAL )) && command+=(--limit "$expected")
  "${command[@]}"
  "$PYTHON_BIN" -B "$PACKAGE_ROOT/scripts/validate_run.py" \
    --run "$RESULT_DIR" --expected "$expected"
  score_command=(
    "$PYTHON_BIN" -B "$PACKAGE_ROOT/scripts/score_results.py"
    --dataset "$DATASET"
    --results "$RESULT_DIR/tasks"
    --out "$RESULT_DIR/main_result.json"
    --expected-results "$expected"
  )
  (( expected < TOTAL )) && score_command+=(--allow-partial)
  (( expected == TOTAL )) && score_command+=(--reference-exact "$EXPECTED_MAIN_EXACT")
  "${score_command[@]}"
}

case "$ACTION" in
  smoke|full)
    run_recall 1
    run_select
    ;;
  recall)
    run_recall 0
    ;;
  select)
    run_select
    ;;
esac

echo "Completed: $ACTION $BENCHMARK"
echo "Run ID: $RUN_ID"
