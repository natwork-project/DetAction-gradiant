#!/bin/bash

docker run --rm -it --gpus all --name jpose_natwork \
  --network mongodb_network \
  -v /data/jpose/COM-NATWORK-PR-01531-DetAction:/app/COM-NATWORK-PR-01531-DetAction \
  harbor.gradiant.org/com-natwork-pr-01531/natwork_poetrydeps:latest \
  bash -c "cd /app && poetry run python /app/COM-NATWORK-PR-01531-DetAction/scripts/src/main.py; exec bash"
