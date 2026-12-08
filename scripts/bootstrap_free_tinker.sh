#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor
if [[ ! -d vendor/tinker-cookbook/.git ]]; then
  git clone --no-checkout https://github.com/thinking-machines-lab/tinker-cookbook.git vendor/tinker-cookbook
fi
git -C vendor/tinker-cookbook fetch origin a8e719a50f21290d02e6e53899128ee37d1d2364
git -C vendor/tinker-cookbook checkout --detach a8e719a50f21290d02e6e53899128ee37d1d2364
python3 -m venv .venv-tinker-free
.venv-tinker-free/bin/pip install 'torch==2.11.0' --index-url https://download.pytorch.org/whl/cpu
.venv-tinker-free/bin/pip install -e '.[test]' -e vendor/tinker-cookbook \
  'tinker==0.40.1' 'tml-renderers==0.5.0' 'transformers==5.2.0'
printf '%s\n' 'CPU training client prepared; no model service or optimizer started.'
