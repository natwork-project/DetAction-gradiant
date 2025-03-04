#!/bin/bash

# Detectar sistema operativo
# if [[ "$OSTYPE" == "linux-gnu"* ]]; then
#     export MLFLOW_S3_ENDPOINT_URL=http://0.0.0.0:9000
# elif [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" ]]; then
#     export MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9000
# else
#     echo "Sistema operativo no reconocido. Usando 127.0.0.1 por defecto."
#     export MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9000
# fi

MLFLOW_TRACKING_URI="http://localhost:5001"
export MLFLOW_S3_ENDPOINT_URL="http://lab5g.gradiant.org:9100"

export AWS_ACCESS_KEY_ID=minio_gradiant
export AWS_SECRET_ACCESS_KEY=minio_gradiant
export MLFLOW_S3_IGNORE_TLS=true

poetry run python scripts/src/train.py
#poetry run python -m pdb scripts/src/train.py


