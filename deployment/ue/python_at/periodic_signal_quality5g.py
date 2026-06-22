from modem import get_serial, at
from datetime import datetime
import time
import os
import sys
import json
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def parse_qeng(line):
    """
    Extrae los datos +QENG: "servingcell" del módulo 5G.
    Devuelve None si algún valor no es numérico.
    """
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
    point_id = sys.argv[1] if len(sys.argv) > 1 else "default"
    os.makedirs("./results", exist_ok=True)
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'./results/{timestamp_str}_{point_id}.json'

    ser = get_serial()

    timestamps = []
    rsrp_list = []
    rsrq_list = []
    sinr_list = []

    plt.style.use('ggplot')
    fig, (ax_rsrp, ax_rsrq, ax_sinr) = plt.subplots(3, 1, sharex=True, figsize=(10, 8))
    fig.suptitle("5G SA signal quality", fontsize=14)

    # RSRP
    ax_rsrp.set_ylabel("RSRP (dBm)")
    line_rsrp, = ax_rsrp.plot([], [], color="blue", label="RSRP")
    ax_rsrp.legend(loc="upper right")

    # RSRQ
    ax_rsrq.set_ylabel("RSRQ (dB)")
    line_rsrq, = ax_rsrq.plot([], [], color="green", label="RSRQ")
    ax_rsrq.legend(loc="upper right")

    # SINR
    ax_sinr.set_ylabel("SINR (dB)")
    ax_sinr.set_xlabel("Time (s)")
    line_sinr, = ax_sinr.plot([], [], color="red", label="SINR")
    ax_sinr.legend(loc="upper right")

    start_time = time.time()

    def update(frame):
        nonlocal timestamps, rsrp_list, rsrq_list, sinr_list

        response = at(ser,'AT+QENG="servingcell"')
        if response and "NR5G-SA" in response[0]:
            metrics = parse_qeng(response[0])
            if metrics is not None:
                # Guardar en JSON
                with open(filename, 'a') as f:
                    f.write(json.dumps(metrics) + "\n")

                # Añadir a listas
                t = time.time() - start_time
                timestamps.append(t)
                rsrp_list.append(metrics["RSRP"])
                rsrq_list.append(metrics["RSRQ"])
                sinr_list.append(metrics["SINR"])

                # Mantener solo últimas 60 medidas
                timestamps = timestamps[-60:]
                rsrp_list = rsrp_list[-60:]
                rsrq_list = rsrq_list[-60:]
                sinr_list = sinr_list[-60:]

                # Actualizar líneas
                line_rsrp.set_data(timestamps, rsrp_list)
                line_rsrq.set_data(timestamps, rsrq_list)
                line_sinr.set_data(timestamps, sinr_list)

                # Ajustar límites dinámicamente
                if timestamps:
                    ax_rsrp.set_xlim(min(timestamps), max(timestamps))
                    ax_rsrp.set_ylim(min(rsrp_list)-5, max(rsrp_list)+5)
                    ax_rsrq.set_ylim(min(rsrq_list)-2, max(rsrq_list)+2)
                    ax_sinr.set_ylim(min(sinr_list)-2, max(sinr_list)+2)

                print(f"{metrics['timestamp']} | RSRP: {metrics['RSRP']} dBm | "
                      f"RSRQ: {metrics['RSRQ']} dB | SINR: {metrics['SINR']} dB")
            else:
                print(f"{datetime.now().isoformat()} | Valores no disponibles aún")

    ani = FuncAnimation(fig, update, interval=1000)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
