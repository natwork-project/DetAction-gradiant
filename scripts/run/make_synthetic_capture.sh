#!/bin/bash

docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -v /data/slise-db/mongodb/data/db:/data/db \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python /app/NATWORK/scripts/src/reAction/make_synthetic_capture.py \
            --config NATWORK/scripts/src/utils/config/config.yaml \
            --out /app/NATWORK/data/synth_one_window.cf32 \
            --chirp-prbs 12 --start-prb 50 --snr-db 20 --bg-amp 0.002 --seed 7 --plot"

