#!/bin/bash

docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /home/jpose/NATWORK/COM-NATWORK-PR-01531-DetAction:/app/COM-NATWORK-PR-01531-DetAction \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:mlflow_deps \
  bash -c "cd /app && \
           poetry run python /app/COM-NATWORK-PR-01531-DetAction/tests/test_mongo_connection.py && \
           poetry run python /app/COM-NATWORK-PR-01531-DetAction/tests/test_mlflow_connection.py && \
           exec bash"
