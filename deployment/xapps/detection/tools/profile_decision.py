#!/usr/bin/env python3
"""Reparte el tiempo de una decision entre sus etapas.

La xApp tarda ~5 s en decidir sobre 1,5 s de senal. Ese numero por si solo no
dice donde recortar: puede irse en el remuestreo, en las FFT del preprocesado o
en la red. Este script captura una vez y cronometra las tres por separado,
ademas de barrer el numero de ventanas para ver como escala.

    python tools/profile_decision.py --seconds 1.5
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detaction.config import DetectorConfig, FragmentStats      # noqa: E402
from detaction.detector import JammingDetector                  # noqa: E402
from detaction.preprocess import (apply_fragment_stats,         # noqa: E402
                                  iq_to_prb_windows, resample_to)


def collect(endpoint: str, needed: int) -> np.ndarray:
    import zmq
    ctx = zmq.Context()
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.SUBSCRIBE, b"")
    sub.setsockopt(zmq.RCVHWM, 32)
    sub.connect(endpoint)
    chunks, have = [], 0
    while have < needed:
        if sub.poll(timeout=2000) == 0:
            break
        c = np.frombuffer(sub.recv(copy=False), dtype=np.complex64)
        chunks.append(c)
        have += c.size
    sub.close()
    ctx.term()
    return np.concatenate(chunks)[:needed] if chunks else np.array([], np.complex64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default="tcp://usrp_gnuradio_web:5555")
    ap.add_argument("--sr", type=float, default=23.04e6)
    ap.add_argument("--seconds", type=float, default=1.5)
    ap.add_argument("--model", default="best_model.pth")
    ap.add_argument("--stats", default="mean_var_step_1.0.json")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    import torch
    print(f"torch {torch.__version__} · hilos={torch.get_num_threads()} "
          f"· nucleos={os.cpu_count()}")

    cfg = DetectorConfig()
    cfg = type(cfg)(**{**cfg.__dict__, "hop": cfg.nfft})   # sin solape, como la xApp
    needed = int(args.seconds * args.sr)
    print(f"capturando {needed} muestras ({args.seconds} s a {args.sr/1e6:.2f} Msps)...")
    iq = collect(args.sub, needed)
    if iq.size < needed:
        print(f"solo llegaron {iq.size} muestras", file=sys.stderr)
        return 2

    det = JammingDetector(args.model, cfg=cfg,
                          stats=FragmentStats.from_json(args.stats),
                          backend="torch")

    def timeit(fn, n):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            r = fn()
            ts.append(time.perf_counter() - t0)
        return r, min(ts), float(np.median(ts))

    print("\n== Reparto de una decision ==")
    total = 0.0
    x, t_min, t_med = timeit(lambda: resample_to(iq, args.sr, cfg.sample_rate), args.repeat)
    print(f"  remuestreo        {t_med:6.3f} s  (min {t_min:.3f})")
    total += t_med

    prbs, t_min, t_med = timeit(lambda: iq_to_prb_windows(x, cfg), args.repeat)
    print(f"  FFT + troceo PRB  {t_med:6.3f} s  (min {t_min:.3f})")
    total += t_med
    T, n_prb = prbs.shape[0], prbs.shape[1]

    prbs_n, t_min, t_med = timeit(lambda: apply_fragment_stats(prbs, det.stats), args.repeat)
    print(f"  normalizacion     {t_med:6.3f} s  (min {t_min:.3f})")
    total += t_med

    _, t_min, t_med = timeit(lambda: det._forward(prbs_n), args.repeat)
    print(f"  red (CNN)         {t_med:6.3f} s  (min {t_min:.3f})")
    total += t_med
    t_net = t_med

    print(f"  {'':18}-------")
    print(f"  total             {total:6.3f} s  para {args.seconds} s de senal "
          f"(x{args.seconds/total:.2f} sobre tiempo real)")
    print(f"\n  {T} ventanas x {n_prb} PRB = {T*n_prb} fragmentos")
    print(f"  red: {1e3*t_net/(T*n_prb):.2f} ms por fragmento, "
          f"{1e3*t_net/T:.1f} ms por ventana")

    print("\n== Escalado con el numero de ventanas ==")
    print(f"  {'ventanas':>8} {'señal':>7} {'red':>8} {'total est.':>11} {'x t.real':>9}")
    fijo = total - t_net
    for frac in (1.0, 0.5, 0.35, 0.25):
        k = max(1, int(round(T * frac)))
        sub = prbs_n[:k]
        _, _, t_k = timeit(lambda: det._forward(sub), args.repeat)
        # el coste fijo escala con la señal capturada, la red con las ventanas usadas
        seg = args.seconds * frac
        est = fijo * frac + t_k
        print(f"  {k:>8} {seg:>6.2f}s {t_k:>7.3f}s {est:>10.3f}s "
              f"{seg/est:>8.2f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
