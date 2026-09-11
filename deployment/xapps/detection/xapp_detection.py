#!/usr/bin/env python3
"""xApp de detección de jamming.

Recibe muestras IQ por ZMQ, las pasa por el detector y publica el resultado por
ZMQ para que otra xApp decida el traspaso.

    python xapp_detection.py --sub tcp://127.0.0.1:5555 --pub tcp://0.0.0.0:5556

Sobre el patrón de mensajería: se usa SUB para entrar y PUB para salir, y en
ambos casos a propósito. Con PULL, un detector lento bloquearía al emisor, y
bloquear a GNU Radio con un USRP conectado provoca perdida de muestras y
capturas corruptas. Con SUB se descartan mensajes cuando no se llega, que aqui
es el comportamiento correcto: el detector necesita unas 100 ventanas para
decidir y la interferencia persiste, asi que analizar una fraccion del flujo da
la misma respuesta y protege la captura.
"""
import argparse
from dataclasses import replace
import signal
import sys
import time

import numpy as np

from detaction import DetectorConfig, FragmentStats, JammingDetector
from detaction import message as msg
from detaction.preprocess import NoSignalError

_stop = False


def _handle_signal(signum, frame):
    global _stop
    _stop = True
    print("\nParando...", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", default="tcp://127.0.0.1:5555",
                    help="de donde llegan las muestras IQ")
    ap.add_argument("--pub", default="tcp://0.0.0.0:5556",
                    help="donde se publican los resultados")
    ap.add_argument("--model", default="models/best_model.pth")
    ap.add_argument("--stats", default="models/mean_var_step_1.0.json")
    ap.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sr", type=float, default=23.04e6,
                    help="tasa de muestreo de la fuente. Entregarla ya a 23.04 Msps "
                         "evita el remuestreo, que consume un nucleo entero")
    ap.add_argument("--freq", type=float, default=3.9e9,
                    help="frecuencia central del receptor, para situar el jammer")
    ap.add_argument("--seconds", type=float, default=1.5,
                    help="senal acumulada por decision. Con ventanas de 22.8 ms, "
                         "1.5 s son ~65 ventanas")
    ap.add_argument("--model-run", default="9dcfc310",
                    help="identificador del entrenamiento, se incluye en el mensaje")
    ap.add_argument("--overlap", action="store_true",
                    help="analizar con ventanas solapadas al 75 %%. Es la configuracion "
                         "del analisis offline, pensada para exprimir capturas cortas; "
                         "en flujo continuo cuadruplica el coste sin cambiar el "
                         "veredicto, asi que por defecto va sin solape")
    ap.add_argument("--quiet", action="store_true")
    # Puerta de senal presente. Se expone por linea de ordenes porque es lo unico
    # ajustable en laboratorio sin invalidar el modelo: no cambia lo que ve la red,
    # solo que ventanas se descartan por canal vacio. Los valores por defecto dan
    # por hecho que la fuente entrega ya a 23.04 Msps, la rejilla del detector: asi
    # la guarda cae sobre ruido real. Con una fuente a otra tasa hay remuestreo, y
    # la guarda puede acabar midiendo la banda de rechazo del filtro en vez de
    # ruido, lo que infla el margen. Ver tools/probe_channel.py.
    ap.add_argument("--guard", type=float, nargs=2, metavar=("LO_HZ", "HI_HZ"),
                    help="banda de guarda de la puerta, en Hz")
    ap.add_argument("--margin-db", type=float,
                    help="margen minimo canal/guarda para dar la ventana por valida")
    ap.add_argument("--min-frac", type=float,
                    help="fraccion minima de ventanas validas para emitir veredicto")
    ap.add_argument("--no-gate", action="store_true",
                    help="desactiva la puerta. Solo para depurar: con la celda en "
                         "reposo el espurio de continua del receptor se clasifica "
                         "como jamming")
    args = ap.parse_args()

    import zmq

    base = DetectorConfig()
    cfg = base if args.overlap else replace(base, hop=base.nfft)
    if args.guard:
        cfg = replace(cfg, guard_lo_hz=args.guard[0], guard_hi_hz=args.guard[1])
    if args.margin_db is not None:
        cfg = replace(cfg, signal_margin_db=args.margin_db)
    if args.min_frac is not None:
        cfg = replace(cfg, min_valid_fraction=args.min_frac)
    if args.no_gate:
        cfg = replace(cfg, require_signal=False)
    cfg.validate()
    det = JammingDetector(args.model, cfg=cfg,
                          stats=FragmentStats.from_json(args.stats),
                          backend=args.backend, device=args.device)

    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    # Cola corta: ante un atasco preferimos muestras recientes a muestras viejas.
    sub.setsockopt(zmq.RCVHWM, 32)
    sub.connect(args.sub)

    pub = ctx.socket(zmq.PUB)
    pub.bind(args.pub)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    needed = int(args.seconds * args.sr)
    print(f"Escuchando en {args.sub}, publicando en {args.pub}", file=sys.stderr)
    print(f"{args.seconds} s por decision ({needed} muestras a "
          f"{args.sr/1e6:.2f} Msps)", file=sys.stderr)
    if cfg.require_signal:
        print(f"Puerta: {cfg.signal_margin_db:.0f} dB de margen sobre la guarda "
              f"{cfg.guard_lo_hz/1e6:.2f}-{cfg.guard_hi_hz/1e6:.2f} MHz, en al menos "
              f"el {100*cfg.min_valid_fraction:.0f} % de las ventanas",
              file=sys.stderr)
    else:
        print("Puerta de senal presente DESACTIVADA (--no-gate): un canal vacio "
              "puede dar jamming", file=sys.stderr)

    buf: list = []
    have = 0
    n_cycles = 0

    while not _stop:
        try:
            if sub.poll(timeout=500) == 0:
                continue
            raw = sub.recv(copy=False)
        except zmq.ZMQError:
            break

        chunk = np.frombuffer(raw, dtype=np.complex64)
        if chunk.size == 0:
            continue
        buf.append(chunk)
        have += chunk.size
        if have < needed:
            continue

        iq = np.concatenate(buf)[:needed]
        buf, have = [], 0
        t0 = time.perf_counter()

        try:
            res = det.run(iq, args.sr)
            out = msg.build(res, cfg, model_run=args.model_run,
                            tuner_freq_hz=args.freq)
        except NoSignalError as e:
            out = msg.build_no_signal(cfg, model_run=args.model_run,
                                      detail=str(e), tuner_freq_hz=args.freq)
        except Exception as e:                      # noqa: BLE001
            # Un fallo del detector se publica como tal: el consumidor debe poder
            # distinguirlo de "no hay jamming", que es una afirmacion muy distinta.
            out = msg.build_error(cfg, model_run=args.model_run,
                                  detail=f"{type(e).__name__}: {e}")

        pub.send_string(out.to_json())
        n_cycles += 1
        if not args.quiet:
            dt = time.perf_counter() - t0
            margen = args.seconds / dt if dt > 0 else float("inf")
            print(f"[{n_cycles:5d}] {out.summary()}  "
                  f"({dt:.2f} s de calculo, x{margen:.1f} sobre tiempo real)",
                  file=sys.stderr)

    sub.close()
    pub.close()
    ctx.term()
    print(f"Terminado tras {n_cycles} decisiones.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
