#!/bin/bash

docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/COM-NATWORK-PR-01531-DetAction \
  -e MLFLOW_TRACKING_URI=http://mlflow_COM:5000 \
  -e MLFLOW_S3_ENDPOINT_URL=http://minio:9000 \
  -e AWS_ACCESS_KEY_ID=mlflow_user \
  -e AWS_SECRET_ACCESS_KEY=mlflow_password \
  -e MLFLOW_S3_IGNORE_TLS=true \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           poetry run python /app/COM-NATWORK-PR-01531-DetAction/tests/test_mongo_connection.py && \
           poetry run python /app/COM-NATWORK-PR-01531-DetAction/tests/test_mlflow_connection.py && \
           exec bash"
