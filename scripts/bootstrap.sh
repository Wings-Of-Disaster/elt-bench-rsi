#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor
clone_pinned() {
  local url="$1" path="$2" revision="$3"
  if [[ ! -d "$path/.git" ]]; then git clone --no-checkout "$url" "$path"; fi
  git -C "$path" fetch origin "$revision"
  git -C "$path" checkout --detach "$revision"
}
clone_pinned https://github.com/uiuc-kang-lab/ELT-Bench.git vendor/ELT-Bench 3b068d5f15f64541d05fbc33a817e4b08c6bf173
clone_pinned https://github.com/thinking-machines-lab/tinker-cookbook.git vendor/tinker-cookbook a8e719a50f21290d02e6e53899128ee37d1d2364
python3 -m venv .venv
.venv/bin/pip install -e '.[test,snowflake]' -e vendor/tinker-cookbook
printf '%s\n' 'Ready. Run .venv/bin/python -m pytest -q'
