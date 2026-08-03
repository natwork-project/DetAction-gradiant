#!/bin/bash
#script para probar el dataloader que usa los .pkl generados por prepare_dataset_from_mongo
docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -v /data/slise-db/mongodb/data/db:/data/db \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python /app/NATWORK/scripts/src/utils/signal_dataset_fft.py && \
           exec bash"
