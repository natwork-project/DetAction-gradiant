#!/bin/bash

set -e

START_TIME=$(date +%s)

GNB_DIR="."
# Symbolic link (if not created -> ln -s gnb_config_3_9GHz.yaml active_gnb.yaml)
ACTIVE_LINK="${GNB_DIR}/active_gnb.yaml"

CURRENT=$(readlink "$ACTIVE_LINK") # Current gNB config

# Switch the gNB config
if [[ "$CURRENT" == "gnb_config_3_9GHz.yaml" ]]; then
    echo "Handover to 4.2 GHz..."
    ln -sf gnb_config_4_2GHz.yaml "$ACTIVE_LINK"

elif [[ "$CURRENT" == "gnb_config_4_2GHz.yaml" ]]; then
    echo "Handover to 3.9 GHz..."
    ln -sf gnb_config_3_9GHz.yaml "$ACTIVE_LINK"

else
    echo "Error reading config"
    exit 1
fi

# Restart the container
docker compose restart ocudu-gnb
# Timestamp
START_TS=$(date --iso-8601=seconds)

# Until the connection between the AMF and the gNB is performed (from the timestamp)
until docker logs --since "$START_TS" ocudu-gnb 2>&1 | grep -q "N2: Connection to AMF"; do
    sleep 0.2
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "Active gNB: $(readlink "$ACTIVE_LINK")"
echo "Done."
echo "Elapsed time until gNB started: ${ELAPSED} s"