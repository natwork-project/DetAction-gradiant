#!/usr/bin/env bash
#
# Launches the jammer using the already-built image (no rebuild). Run
# build.sh first, and again only when Dockerfile/entrypoint.sh/jam_waveform.py
# change -- everyday parameter changes only need editing config.env, then
# running this script again.
set -euo pipefail
cd "$(dirname "$0")"

docker compose run --rm jammer
