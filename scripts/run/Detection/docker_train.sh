#!/bin/bash
#script para entrenar la CNN, necesitas tener los sets de train y validation en los .pkl en /data, generados con prepare_dataset_from_mongo

docker run --rm -it --gpus all --name jpose_natwork_train \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/NATWORK \
  -v /data/slise-db/mongodb/data/db:/data/db \
  -e MLFLOW_TRACKING_URI=http://mlflow_COM:5000 \
  -e MLFLOW_S3_ENDPOINT_URL=http://minio:9000 \
  -e AWS_ACCESS_KEY_ID=NATWORK_user \
  -e AWS_SECRET_ACCESS_KEY=NATWORK_user \
  -e MLFLOW_S3_IGNORE_TLS=true \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           export PYTHONPATH=/app && \
           poetry run python NATWORK/scripts/src/train.py"
