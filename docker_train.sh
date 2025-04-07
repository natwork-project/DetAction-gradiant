#!/bin/bash

docker run --rm -it --gpus all --name jpose_natwork_train \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/COM-NATWORK-PR-01531-DetAction \
  -v /data/slise-db/mongodb/data/db:/data/db \
  -e MLFLOW_TRACKING_URI=http://mlflow_COM:5000 \
  -e MLFLOW_S3_ENDPOINT_URL=http://minio:9100 \
  -e AWS_ACCESS_KEY_ID=mlflow_user \
  -e AWS_SECRET_ACCESS_KEY=mlflow_password \
  -e MLFLOW_S3_IGNORE_TLS=true \
  -e PROJECT_ROOT=/app/COM-NATWORK-PR-01531-DetAction \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app/COM-NATWORK-PR-01531-DetAction && \
           poetry run python COM-NATWORK-PR-01531-DetAction/scripts/src/train.py && \
           exec bash"
