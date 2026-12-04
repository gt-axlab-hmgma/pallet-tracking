#!/bin/zsh
set -eu
project_dir="$(cd -- "$(dirname -- "$0")/.." && pwd)"
exec uv run --project "$project_dir" --package palletvision-warehouse pv-warehouse "$@"
