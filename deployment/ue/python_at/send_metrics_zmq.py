from modem import get_serial, at
from datetime import datetime
import time
import sys
import zmq

# ==============================
# ZMQ CONFIG
# ==============================

UPF_IP = "10.45.0.1"     # IP of the UPF within the created network
ZMQ_PORT = 5555
PERIOD = 5.0 # time interval to extract metrics

ctx = zmq.Context()
sock = ctx.socket(zmq.PUB)
sock.connect(f"tcp://{UPF_IP}:{ZMQ_PORT}")

# ==============================
# METRIC PARSER
# ==============================

def parse_qeng(line):
    parts = line.split(',')

    def parse_int_safe(x):
        try:
            return int(x)
        except ValueError:
            return None

    metrics = {
        "timestamp": datetime.now().isoformat(),
        "RSRP": parse_int_safe(parts[12]) if len(parts) > 12 else None,
        "RSRQ": parse_int_safe(parts[13]) if len(parts) > 13 else None,
        "SINR": parse_int_safe(parts[14]) if len(parts) > 14 else None
    }

    if metrics["RSRP"] is None or metrics["RSRQ"] is None or metrics["SINR"] is None:
        return None

    return metrics

# ==============================
# MAIN
# ==============================

def main():
    ser = get_serial()
    print("UE metrics publisher started.")

    while True:
        response = at(ser,'AT+QENG="servingcell"')

        if response and "NR5G-SA" in response[0]:
            metrics = parse_qeng(response[0])

            if metrics is not None:

                # Send metrics through ZMQ socket
                sock.send_json(metrics)

                print(f"{metrics['timestamp']} | "
                      f"RSRP {metrics['RSRP']} | "
                      f"RSRQ {metrics['RSRQ']} | "
                      f"SINR {metrics['SINR']}")

        time.sleep(PERIOD)

if __name__ == "__main__":
    main()
