from modem import get_serial, at
from datetime import datetime
import time

def parse_qeng(line):
    parts = line.split(',')

    def parse_int_safe(x):
        try:
            return int(x)
        except (ValueError, TypeError):
            return None

    rsrp = parse_int_safe(parts[12]) if len(parts) > 12 else None
    rsrq = parse_int_safe(parts[13]) if len(parts) > 13 else None
    sinr = parse_int_safe(parts[14]) if len(parts) > 14 else None

    tx_power = parse_int_safe(parts[15]) if len(parts) > 15 else None

    metrics = {
        "timestamp": datetime.now().isoformat(),
        "RSRP": rsrp,
        "RSRQ": rsrq,
        "SINR": sinr,
        "TX_POWER": tx_power
    }

    if rsrp is None or rsrq is None or sinr is None:
        return None

    return metrics

def main():
    ser = get_serial()

    print("Starting monitoring... (Ctrl+C to stop)")

    while True:
        response = at(ser, 'AT+QENG="servingcell"')

        if response and any("NR5G-SA" in line for line in response):

            line = next((l for l in response if "NR5G-SA" in l), None)

            if line:
                metrics = parse_qeng(line)

                if metrics:
                    tx = metrics["TX_POWER"]

                    print(
                        f"{metrics['timestamp']} | "
                        f"RSRP: {metrics['RSRP']} dBm | "
                        f"RSRQ: {metrics['RSRQ']} dB | "
                        f"SINR: {metrics['SINR']} dB | "
                        f"TX: {tx if tx is not None else 'N/A'} dBm"
                    )
                else:
                    print(f"{datetime.now().isoformat()} | Data not available")
        else:
            print(f"{datetime.now().isoformat()} | No NR5G-SA data")

        time.sleep(2)

if __name__ == "__main__":
    main()