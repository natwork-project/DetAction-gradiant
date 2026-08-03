#!/bin/bash
# Configuration script for 50PA-948 (4x2 in/out) RF Matrix
 
# # Network parameters
MATRIX_IP=10.100.0.252
TELNET_PORT=3001
 
# # Attenuators configuration (min 0 dB; max 95 dB)
att1=40    # UE --> Sniffer (OUT1)
att2=40    # UE --> gNB (OUT2)
att3=10   # Jammer --> sniffer (OUT1)
att4=10   # Jammer --> gNB (OUT2)
att5=95
att6=95
att7=95
att8=95
 
# echo "open 10.100.0.252 3001"
timeout 5 curl telnet://$MATRIX_IP:$TELNET_PORT <<EOF
SA 1 ${att1}
RA 1
SA 2 ${att2}
RA 2
SA 3 ${att3}
RA 3
SA 4 ${att4}
RA 4
SA 5 ${att5}
RA 5
SA 6 ${att6}
RA 6
SA 7 ${att7}
RA 7
SA 8 ${att8}
RA 8
EOF
