#!/bin/bash
set -e
#script para guardar el .pkl como npz
docker run --rm -it --gpus all --name jpose_natwork_npz \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -v /data/slise-db/mongodb/data/db:/data/db \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "set -e
           cd /app && \
           export PROJECT_ROOT=/app && \
           export PYTHONPATH=/app && \
           echo '🔧 PYTHONPATH='$PYTHONPATH'  PROJECT_ROOT='$PROJECT_ROOT && \
           poetry run python /app/NATWORK/scripts/src/utils/pkl_2_npz.py"
