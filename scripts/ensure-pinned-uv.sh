#!/usr/bin/env bash
set -uo pipefail

case "${1:-}" in
  codex)  [[ "${CODEX_ENSURE_PINNED_UV:-}" == true ]] || exit 0 ;;
  claude) [[ "${CLAUDE_CODE_REMOTE:-}" == true ]] || exit 0 ;;
  *) exit 0 ;;
esac

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
pinned=""
if [[ -f "$root/deploy/uv-version" ]]; then
  pinned="$(tr -d '[:space:]' < "$root/deploy/uv-version")"
fi
if [[ -z "$pinned" ]]; then
  pinned="$(grep -hoE 'uv==[0-9]+\.[0-9]+\.[0-9]+' "$root"/docker/Dockerfile.* 2>/dev/null | head -1 | cut -d= -f3)"
fi
if [[ ! "$pinned" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Missing or invalid uv version. Check deploy/uv-version before locking." >&2
  exit 1
fi

has_pinned_uv() {
  local version
  version="$(uv --version 2>/dev/null)" && [[ "$version " == "uv $pinned "* ]]
}

has_pinned_uv && exit 0
if ! python3 -m pip install --user --quiet --no-input --no-cache-dir "uv==$pinned" >/dev/null 2>&1 || ! has_pinned_uv; then
  echo "uv $pinned is unavailable on PATH. Check the installation before locking." >&2
  exit 1
fi
