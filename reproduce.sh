#!/bin/sh
# Fresh environment with the pinned versions, then rerun the experiments. Extra arguments go to
# `jaxlora reproduce`, for example `./reproduce.sh --smoke` or `./reproduce.sh ablation`.
# The first run downloads the packages, DistilBERT and SST-2.
set -e
cd "$(dirname "$0")"
"${PYTHON:-python3.12}" -m venv .venv-repro
.venv-repro/bin/pip install --quiet -c requirements-lock.txt -e . --extra-index-url https://download.pytorch.org/whl/cpu
exec .venv-repro/bin/jaxlora reproduce "$@"
