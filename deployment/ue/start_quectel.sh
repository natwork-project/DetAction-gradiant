#!/bin/bash

echo "Connecting..."

./quectel-CM/quectel-CM -s internet &
QCM_PID=$!

echo "Waiting to wwan0..."

until ip link show wwan0 >/dev/null 2>&1; do
    sleep 1
done

sleep 5

echo "Configuring interface..."

ip addr flush dev wwan0 2>/dev/null

ip addr add 10.45.0.25/16 dev wwan0
ip link set wwan0 up

ip route replace 10.45.0.0/16 dev wwan0

echo ""
echo "State of wwan0:"
ip addr show wwan0

echo ""
echo "Route:"
ip route | grep wwan0

wait $QCM_PID