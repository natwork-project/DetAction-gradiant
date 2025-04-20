#!/bin/bash

docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -e MLFLOW_TRACKING_URI=http://mlflow_COM:5000 \
  -e MLFLOW_S3_ENDPOINT_URL=http://minio:9000 \
  -e AWS_ACCESS_KEY_ID=NATWORK_user \
  -e AWS_SECRET_ACCESS_KEY=NATWORK_user \
  -e MLFLOW_S3_IGNORE_TLS=true \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python /app/NATWORK/tests/test_mongo_connection.py && \
           poetry run python /app/NATWORK/tests/test_mlflow_connection.py && \
           poetry run python /app/NATWORK/tests/test_prepare_dataset_from_mongo.py && \
           poetry run python /app/NATWORK/tests/test_signal_dataset_fft.py &&
           exec bash"
