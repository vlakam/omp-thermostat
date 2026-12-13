#!/usr/bin/env bash
# Sync this working tree into the live omp extensions dir for local testing.
# No git, no dependency install: omp provisions extension deps itself.
set -euo pipefail
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
command -v rsync >/dev/null || { echo "install-local-testing.sh: rsync not found" >&2; exit 1; }
agent_dir=$(omp config path 2>/dev/null || true)
[ -n "$agent_dir" ] || agent_dir="${PI_CODING_AGENT_DIR:-$HOME/.omp/agent}"
dst="$agent_dir/extensions/omp-thermostat"
mkdir -p "$dst"
rsync -a --delete \
  --exclude .git --exclude node_modules --exclude .superpowers --exclude '*.bak*' \
  "$src/" "$dst/"
echo "synced $src -> $dst"