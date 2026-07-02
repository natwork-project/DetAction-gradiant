#!/usr/bin/env bash
#
# Builds (or rebuilds) the jammer image. Only needed once, and again whenever
# Dockerfile/entrypoint.sh/jam_waveform.py change -- not for every launch.
set -euo pipefail
cd "$(dirname "$0")"

docker compose build
