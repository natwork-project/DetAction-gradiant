
from modem import get_serial, at
from datetime import datetime
import time
import sys
#import json
#import os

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

def main():
    # Uncomment to save the metrics to a file
    #point_id = sys.argv[1] if len(sys.argv) > 1 else "default"
    #os.makedirs("./results", exist_ok=True)
    #filename = f"./results/{point_id}.json"

    ser = get_serial()

    print("Starting monitoring... (Ctrl+C to stop)")

    while True:
        response = at(ser, 'AT+QENG="servingcell"')

        if response and "NR5G-SA" in response[0]:
            metrics = parse_qeng(response[0])

            if metrics:
                # Save file
                #with open(filename, 'a') as f:
                    #f.write(json.dumps(metrics) + "\n")

                # Print quality metrics
                print(
                    f"{metrics['timestamp']} | "
                    f"RSRP: {metrics['RSRP']} dBm | "
                    f"RSRQ: {metrics['RSRQ']} dB | "
                    f"SINR: {metrics['SINR']} dB"
                )
            else:
                print(f"{datetime.now().isoformat()} | Data not available")
        else:
            print(f"{datetime.now().isoformat()} | No NR5G-SA data")

        time.sleep(2)  # time interval

if __name__ == "__main__":
    main()
