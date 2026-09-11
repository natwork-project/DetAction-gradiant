#!/usr/bin/env python3
"""Captura veredictos del PUB de la xApp y resume la localizacion en frecuencia.

Se usa para comprobar si el bloque de PRB marcado SIGUE al jammer cuando este se
desplaza, o si se queda pegado al centro del canal. Imprime, por veredicto, el
rango de PRB, su centro y el offset respecto al centro del canal, que es la
magnitud que deberia moverse con la frecuencia del jammer.

    python collect_verdicts.py --n 6
"""
import argparse
import json

import zmq


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="tcp://127.0.0.1:5556")
    ap.add_argument("--n", type=int, default=6, help="veredictos a capturar")
    ap.add_argument("--timeout", type=float, default=90.0, help="segundos maximos")
    args = ap.parse_args()

    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.connect(args.sub)

    print(f"{'estado':<10} {'PRB':>9} {'centro':>7} {'offset':>9} "
          f"{'ancho':>8} {'sever':>6}  votos")
    got = 0
    deadline = args.timeout * 1000
    while got < args.n and deadline > 0:
        if sub.poll(timeout=2000) == 0:
            deadline -= 2000
            continue
        d = json.loads(sub.recv_string())
        got += 1
        if not d.get("jammed"):
            print(f"{d['status']:<10} {'-':>9} {'-':>7} {'-':>9} {'-':>8} "
                  f"{d['severity']:>6.2f}")
            continue
        lo, hi = d["prb_first"], d["prb_last"]
        n = len(d["prb_mask"])
        centro = (lo + hi) / 2.0
        offset = (centro - (n - 1) / 2.0) * 0.36          # PRB de 360 kHz
        # Perfil de votos comprimido: un caracter por PRB, para ver la forma.
        perfil = "".join(" .:-=+*#"[min(7, int(v * 8))] for v in d["vote_fraction"])
        print(f"{'JAMMING':<10} {f'{lo}-{hi}':>9} {centro:>7.1f} "
              f"{offset:>+8.2f}M {d['bandwidth_hz']/1e6:>7.2f}M "
              f"{d['severity']:>6.2f}  |{perfil}|")

    if got == 0:
        print("No ha llegado ningun veredicto.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
