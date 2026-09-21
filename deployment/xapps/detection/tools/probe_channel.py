#!/usr/bin/env python3
"""Sonda del canal: por que la xApp dice `no_signal`.

Escucha el mismo flujo IQ que la xApp —o lee una captura— y mide, ventana a
ventana, las dos unicas magnitudes de las que depende la puerta de senal
presente: la potencia dentro del canal y la de la banda de guarda. El detector
descarta la ventana cuando la diferencia no llega a `signal_margin_db`, asi que
imprimir esa diferencia separa tres causas que desde el log se confunden:

  - no llega RF (margen ~0 dB): problema de cadena de radio, no del detector.
  - llega senal pero el margen se queda corto: puerta o banda de guarda mal
    ajustadas para la tasa de muestreo que sale hoy del flowgraph.
  - llega senal de sobra: el `no_signal` viene de otra parte.

Ademas mide la tasa de muestreo REAL del emisor (muestras recibidas / tiempo de
pared). GNU Radio publica en tiempo real, asi que ese numero delata al instante
un desajuste entre el `samp_rate` del flowgraph y el `--sr` de la xApp, que es
el que decide si se remuestrea y donde cae la banda de guarda.

El barrido de guardas del final prueba varias bandas a la vez sobre la MISMA
captura. Sirve para decidir con numeros, no a ojo: si ninguna guarda dentro de
la banda real de la fuente levanta el margen, el problema no es la puerta.

    docker exec -it detaction_xapp python tools/probe_channel.py
    docker exec -it detaction_xapp python tools/probe_channel.py --sr 23.04e6
    docker exec -it detaction_xapp python tools/probe_channel.py --guard 10.0e6 11.0e6
    python tools/probe_channel.py --file captura.cf32 --sr 20e6
"""
import argparse
import os
import sys
import time
from dataclasses import replace

import numpy as np
import scipy.fft as sfft

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detaction.config import DetectorConfig                # noqa: E402
from detaction.preprocess import load_iq, resample_to      # noqa: E402

_BATCH = 8      # ventanas por lote de FFT; cada una son 4 MB en complex64


def collect_zmq(endpoint: str, seconds: float):
    """Acumula muestras del PUB del flowgraph. Devuelve (iq, tasa medida)."""
    import zmq

    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.RCVHWM, 32)          # igual que la xApp
    sub.connect(endpoint)

    print(f"Escuchando {endpoint} durante {seconds:.1f} s...", file=sys.stderr)
    chunks, n_msg = [], 0
    t_first = t_last = None
    deadline = time.perf_counter() + seconds

    while time.perf_counter() < deadline:
        if sub.poll(timeout=500) == 0:
            continue
        raw = sub.recv(copy=False)
        chunk = np.frombuffer(raw, dtype=np.complex64)
        if chunk.size == 0:
            continue
        now = time.perf_counter()
        if t_first is None:
            t_first = now                    # el primer mensaje fija el origen
        t_last = now
        chunks.append(chunk)
        n_msg += 1

    sub.close()
    ctx.term()

    if not chunks:
        print(f"No ha llegado ni una muestra por {endpoint}. Comprueba que el "
              "flowgraph esta corriendo y que el ZMQ PUB Sink escucha en "
              "tcp://0.0.0.0:5555 (no en 127.0.0.1).", file=sys.stderr)
        raise SystemExit(2)

    iq = np.concatenate(chunks)
    # El primer mensaje no cuenta: su tiempo marca el origen, no su duracion.
    span = (t_last - t_first) if t_last > t_first else float("nan")
    measured = (iq.size - chunks[0].size) / span if span > 0 else float("nan")
    print(f"{n_msg} mensajes, {iq.size} muestras "
          f"({chunks[0].size} por mensaje)", file=sys.stderr)
    return iq, measured


def candidate_guards(cfg: DetectorConfig):
    """Bandas de guarda a comparar: la activa primero, luego el barrido.

    Todas caen por encima del canal ocupado y por debajo de la Nyquist de la
    rejilla. Cual de ellas es medible depende de la tasa de la fuente, y eso se
    marca al imprimir.
    """
    lo0 = (cfg.occupied_bw_hz or cfg.sample_rate) / 2.0
    hi0 = cfg.sample_rate / 2.0
    fixed = [(cfg.guard_lo_hz, cfg.guard_hi_hz)]
    span = hi0 - lo0
    barrido = [(lo0 + f_lo * span, lo0 + f_hi * span)
               for f_lo, f_hi in ((0.05, 0.25), (0.25, 0.50),
                                  (0.50, 0.75), (0.70, 0.95))]
    out = []
    for g in fixed + barrido:
        if not any(abs(g[0] - o[0]) < 1e3 and abs(g[1] - o[1]) < 1e3 for o in out):
            out.append(g)
    return out


def analyse(x: np.ndarray, cfg: DetectorConfig, guards):
    """Recorre las ventanas por lotes. Devuelve (p_in, p_out por guarda, espectro).

    Se procesa por lotes y solo se guardan agregados: la captura entera en
    espectros no cabe en la memoria del contenedor.
    """
    n_full = (len(x) - cfg.nfft) // cfg.nfft + 1 if len(x) >= cfg.nfft else 0
    if n_full < 1:
        return 0, None, None, None

    df = cfg.sample_rate / cfg.nfft
    idx = np.abs((np.arange(cfg.nfft) - cfg.nfft // 2) * df)
    inside = idx < (cfg.occupied_bw_hz or cfg.sample_rate) / 2.0
    masks = [(idx > lo) & (idx < hi) for lo, hi in guards]

    w = np.hanning(cfg.nfft).astype(np.float32)
    p_in = np.empty(n_full)
    p_out = np.empty((len(guards), n_full))
    acc = np.zeros(cfg.nfft)                 # espectro medio, para el perfil

    for start in range(0, n_full, _BATCH):
        stop = min(start + _BATCH, n_full)
        segs = np.stack([x[i * cfg.nfft:(i + 1) * cfg.nfft] for i in range(start, stop)])
        specs = sfft.fftshift(sfft.fft(segs * w, axis=1, workers=-1), axes=1)
        p = (specs.real.astype(np.float64) ** 2 + specs.imag.astype(np.float64) ** 2)
        acc += p.sum(axis=0)
        p_in[start:stop] = p[:, inside].mean(axis=1)
        for k, m in enumerate(masks):
            p_out[k, start:stop] = p[:, m].mean(axis=1) if m.any() else np.nan

    return n_full, p_in, p_out, acc / n_full


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sub", default="tcp://usrp_gnuradio_web:5555",
                    help="de donde llegan las muestras IQ")
    ap.add_argument("--file", help="analiza una captura .cf32 en vez del flujo ZMQ")
    ap.add_argument("--sr", type=float, default=20e6,
                    help="tasa que se le declara al detector, la misma que el "
                         "--sr de la xApp")
    ap.add_argument("--seconds", type=float, default=2.0,
                    help="segundos de senal a capturar")
    ap.add_argument("--guard", type=float, nargs=2, metavar=("LO_HZ", "HI_HZ"),
                    help="banda de guarda a evaluar como activa, en Hz")
    ap.add_argument("--margin-db", type=float,
                    help="umbral de la puerta, en dB (por defecto el de config.py)")
    ap.add_argument("--windows", type=int, default=8,
                    help="ventanas a detallar en la tabla")
    args = ap.parse_args()

    cfg = DetectorConfig()
    if args.guard:
        cfg = replace(cfg, guard_lo_hz=args.guard[0], guard_hi_hz=args.guard[1])
    if args.margin_db is not None:
        cfg = replace(cfg, signal_margin_db=args.margin_db)
    cfg.validate()

    if args.file:
        iq = load_iq(args.file)
        measured = float("nan")
    else:
        iq, measured = collect_zmq(args.sub, args.seconds)

    print()
    print("== Recepcion ==")
    print(f"muestras            : {iq.size}")
    if np.isfinite(measured):
        print(f"tasa medida         : {measured/1e6:.3f} Msps "
              f"(declarada {args.sr/1e6:.3f})")
        if abs(measured - args.sr) / args.sr > 0.03:
            print("  !! El emisor no va a la tasa declarada. El detector "
                  "remuestrea con la razon equivocada y la banda de guarda cae "
                  "donde no debe: ajusta --sr al samp_rate del flowgraph.")

    mag = np.abs(iq)
    rms = float(np.sqrt(np.mean(mag ** 2)))
    peak = float(mag.max())
    print(f"rms | pico          : {rms:.4f} | {peak:.4f} "
          f"({20*np.log10(rms + 1e-30):.1f} dBFS | "
          f"{20*np.log10(peak + 1e-30):.1f} dBFS)")
    if peak >= 0.98:
        print("  !! Saturacion del ADC: baja la ganancia del USRP o sube la "
              "atenuacion del RF matrix.")
    if rms < 1e-4:
        print("  !! Nivel practicamente nulo: el USRP no esta recibiendo nada.")

    x = resample_to(iq, args.sr, cfg.sample_rate)
    guards = candidate_guards(cfg)
    n_full, p_in, p_out, psd = analyse(x, cfg, guards)
    if n_full < 1:
        print(f"\nSolo hay {len(x)} muestras y una ventana son {cfg.nfft}. "
              "Captura mas segundos.")
        return 1

    db = lambda v: 10 * np.log10(np.maximum(v, 1e-30))   # noqa: E731
    margins = db(p_in) - db(p_out[0])
    passed = margins >= cfg.signal_margin_db

    print()
    print(f"== Puerta de senal presente (umbral {cfg.signal_margin_db:.0f} dB, "
          f"guarda {cfg.guard_lo_hz/1e6:.2f}-{cfg.guard_hi_hz/1e6:.2f} MHz, "
          f"canal {(cfg.occupied_bw_hz or 0)/1e6:.2f} MHz) ==")
    print(f"{'vent':>4} {'P_canal':>9} {'P_guarda':>9} {'margen':>8}  puerta")
    for i in range(min(args.windows, n_full)):
        print(f"{i:>4} {db(p_in[i]):>9.1f} {db(p_out[0, i]):>9.1f} "
              f"{margins[i]:>8.1f}  {'pasa' if passed[i] else 'DESCARTADA'}")
    if n_full > args.windows:
        print(f"  ... {n_full - args.windows} ventanas mas")

    frac = passed.mean()
    print()
    print(f"suelo para --noise-floor : {db(p_in).min():.1f} dB  (minimo de P_canal; "
          "solo valido con la celda PARADA)")
    print(f"ventanas            : {n_full} ({cfg.window_seconds()*1e3:.1f} ms cada una)")
    print(f"margen min/med/max  : {margins.min():.1f} / "
          f"{np.median(margins):.1f} / {margins.max():.1f} dB")
    print(f"pasan la puerta     : {passed.sum()}/{n_full} ({100*frac:.0f} %) "
          f"— hacen falta {100*cfg.min_valid_fraction:.0f} % y "
          f"{cfg.min_windows} ventanas")

    if frac >= cfg.min_valid_fraction and passed.sum() >= cfg.min_windows:
        print("=> Con esta senal el detector emitiria veredicto.")
    elif frac >= cfg.min_valid_fraction:
        print(f"=> La puerta se pasa ({100*frac:.0f} %), pero esta sonda solo ha "
              f"reunido {n_full} ventanas y el detector exige {cfg.min_windows}. "
              "Repite con mas --seconds; no es el motivo del no_signal en la xApp, "
              "que acumula 1.5 s por ciclo.")
    elif margins.max() < 5.0:
        print("=> El canal esta vacio: el margen se queda donde lo dejaba la "
              "celda en reposo en validacion (4.2 dB), asi que al USRP no le "
              "esta llegando ni 5G ni jammer. Revisa frecuencia central, "
              "atenuaciones del RF matrix, antena y cableado antes de tocar el "
              "umbral. Mira tambien el perfil espectral de abajo: si la energia "
              "esta fuera del canal, el sniffer mira otra banda.")
    else:
        print("=> Llega senal pero no supera la puerta. Compara el margen con "
              "los 30-34 dB de las capturas de validacion con trafico y mira el "
              "barrido de guardas: si otra guarda da mucho mas margen, la puerta "
              "esta midiendo filtro en vez de ruido.")

    # --- Barrido de guardas -------------------------------------------------
    # Por encima de la Nyquist de la FUENTE no hay ruido que medir, solo la banda
    # de rechazo del remuestreo: el margen sale inflado y no significa nada.
    nyq_src = args.sr / 2.0
    print()
    print("== Barrido de bandas de guarda (misma captura) ==")
    print(f"{'guarda (MHz)':>16} {'P_guarda':>9} {'margen med':>11} {'pasan':>7}  nota")
    for k, (lo, hi) in enumerate(guards):
        m = db(p_in) - db(p_out[k])
        if not np.isfinite(m).all():
            nota = "sin bins en esa banda"
        elif lo >= nyq_src:
            nota = "FUERA de la fuente: mide filtro, no ruido"
        elif hi > nyq_src:
            nota = "roza el borde de la fuente: margen algo inflado"
        else:
            nota = "medible"
        marca = "*" if k == 0 else " "
        print(f"{marca}{lo/1e6:>7.2f}-{hi/1e6:<7.2f} {db(p_out[k]).mean():>9.1f} "
              f"{np.median(m):>11.1f} {100*(m >= cfg.signal_margin_db).mean():>6.0f} %  {nota}")
    print("* = la guarda activa. La fuente va a "
          f"{args.sr/1e6:.2f} Msps, asi que solo hay ruido real por debajo de "
          f"{nyq_src/1e6:.2f} MHz.")

    # --- Perfil espectral ---------------------------------------------------
    n_slices = 24
    edges = np.linspace(0, psd.size, n_slices + 1).astype(int)
    prof = db(np.array([psd[a:b].mean() for a, b in zip(edges[:-1], edges[1:])]))
    prof -= prof.max()
    lo_mhz = -cfg.sample_rate / 2e6
    step = cfg.sample_rate / 1e6 / n_slices
    print()
    print("== Perfil espectral medio (dB relativos al maximo; | = dentro del canal) ==")
    for k, v in enumerate(prof):
        f0 = lo_mhz + k * step
        bar = "#" * max(0, int(round((v + 40) / 40 * 30)))
        marca = "|" if abs(f0 + step / 2) < (cfg.occupied_bw_hz or 0) / 2e6 else " "
        print(f"{f0:>+7.2f} MHz {marca} {v:>6.1f} {bar}")
    df = cfg.sample_rate / cfg.nfft
    pk = int(np.argmax(psd))
    print(f"pico en {((pk - cfg.nfft//2) * df)/1e6:+.3f} MHz del centro")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
