#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="${REPO_ROOT:-$PACKAGE_ROOT/repositories}"
SCOPE="${1:-all}"

if [[ "$REPO_ROOT" != /* ]]; then
  REPO_ROOT="$PACKAGE_ROOT/$REPO_ROOT"
fi

usage() {
  echo "Usage: $0 [kernel400|crossrepo50|all]"
  echo "Clone complete public Git histories into the configured repository root."
}

clone_one() {
  local relative="$1" url="$2" target="$REPO_ROOT/$1" shallow
  if [[ -d "$target/.git" ]]; then
    echo "Reuse $relative"
    shallow="$(git -C "$target" rev-parse --is-shallow-repository)"
    if [[ "$shallow" == "true" && "${UPDATE_REPOS:-0}" != "1" ]]; then
      echo "Repository is shallow: $relative" >&2
      echo "Rerun with UPDATE_REPOS=1 to fetch its full history." >&2
      return 2
    fi
    if [[ "${UPDATE_REPOS:-0}" == "1" ]]; then
      if [[ "$shallow" == "true" ]]; then
        git -C "$target" fetch --unshallow --all --tags --prune
      else
        git -C "$target" fetch --all --tags --prune
      fi
    fi
    [[ "$(git -C "$target" rev-parse --is-shallow-repository)" == "false" ]] || {
      echo "Full history is required but repository remains shallow: $relative" >&2
      return 2
    }
    return 0
  fi
  if [[ -e "$target" ]]; then
    echo "Refusing to overwrite non-repository target: $relative" >&2
    return 2
  fi
  mkdir -p "$(dirname "$target")"
  echo "Clone $url -> $relative"
  git clone --no-single-branch "$url" "$target"
  [[ "$(git -C "$target" rev-parse --is-shallow-repository)" == "false" ]] || {
    echo "Clone unexpectedly produced a shallow repository: $relative" >&2
    return 2
  }
}

case "$SCOPE" in
  -h|--help|help)
    usage
    exit 0
    ;;
  kernel|kernel400|kernelvic-400)
    clone_one "torvalds/linux" "https://github.com/torvalds/linux.git"
    ;;
  crossrepo|crossrepo50|crossrepo-50)
    clone_one "curl/curl" "https://github.com/curl/curl.git"
    clone_one "qemu/qemu" "https://github.com/qemu/qemu.git"
    clone_one "wireshark/wireshark" "https://github.com/wireshark/wireshark.git"
    clone_one "openssl" "https://github.com/openssl/openssl.git"
    clone_one "httpd" "https://github.com/apache/httpd.git"
    clone_one "openjpeg" "https://github.com/uclouvain/openjpeg.git"
    clone_one "FFmpeg/FFmpeg" "https://github.com/FFmpeg/FFmpeg.git"
    clone_one "ImageMagick" "https://github.com/ImageMagick/ImageMagick.git"
    ;;
  all)
    "$0" kernel400
    "$0" crossrepo50
    ;;
  *)
    echo "Unknown scope: $SCOPE" >&2
    usage >&2
    exit 2
    ;;
esac
