#!/usr/bin/env python3
"""Compara torch y onnxruntime en la misma carga, y verifica que deciden igual.

La red se lleva el 74 % del tiempo de decision. Cambiar de motor es la unica via
que la acelera sin tocar cuantas ventanas se analizan, que es lo que fija la
estabilidad del bloque de PRB. Este script exporta el .pth a ONNX, cronometra
los dos motores sobre los MISMOS fragmentos y compara las probabilidades: si no
coinciden, la aceleracion no vale para nada.

    python tools/bench_backends.py --seconds 1.5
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
                                  iq_to_prb_windows)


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
    ap.add_argument("--model", default="models/best_model.pth")
    ap.add_argument("--stats", default="models/mean_var_step_1.0.json")
    ap.add_argument("--onnx", default="/tmp/best_model.onnx")
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    import torch
    from detaction.model import JammingCNN, load_weights

    cfg = DetectorConfig()
    cfg = type(cfg)(**{**cfg.__dict__, "hop": cfg.nfft})
    stats = FragmentStats.from_json(args.stats)

    needed = int(args.seconds * args.sr)
    print(f"capturando {needed} muestras...")
    iq = collect(args.sub, needed)
    if iq.size < needed:
        print(f"solo llegaron {iq.size} muestras", file=sys.stderr)
        return 2
    prbs = apply_fragment_stats(iq_to_prb_windows(iq, cfg), stats)
    T, n_prb = prbs.shape[0], prbs.shape[1]
    print(f"{T} ventanas x {n_prb} PRB = {T*n_prb} fragmentos\n")

    def timeit(fn, n):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            r = fn()
            ts.append(time.perf_counter() - t0)
        return r, float(np.median(ts))

    # ---- torch ----
    det_t = JammingDetector(args.model, cfg=cfg, stats=stats, backend="torch")
    p_torch, t_torch = timeit(lambda: det_t._forward(prbs), args.repeat)
    print(f"torch {torch.__version__}   {t_torch:6.3f} s   "
          f"({1e3*t_torch/(T*n_prb):.2f} ms/fragmento)")

    # ---- exportar a ONNX ----
    model = load_weights(JammingCNN(cfg), args.model, "cpu").eval()
    dummy = torch.zeros(1, 1, 2, cfg.fragment_size, dtype=torch.float32)
    torch.onnx.export(
        model, dummy, args.onnx,
        input_names=["x"], output_names=["logits"],
        dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"exportado a {args.onnx} "
          f"({os.path.getsize(args.onnx)/1e6:.1f} MB)")

    try:
        import onnxruntime as ort
    except ModuleNotFoundError:
        print("\nonnxruntime no instalado: "
              "pip install onnxruntime para completar la comparacion")
        return 1

    det_o = JammingDetector(args.onnx, cfg=cfg, stats=stats, backend="onnx")
    so = ort.SessionOptions()
    print(f"onnxruntime {ort.__version__}  hilos intra={so.intra_op_num_threads} "
          "(0 = todos)")
    p_onnx, t_onnx = timeit(lambda: det_o._forward(prbs), args.repeat)
    print(f"onnx                {t_onnx:6.3f} s   "
          f"({1e3*t_onnx/(T*n_prb):.2f} ms/fragmento)   "
          f"x{t_torch/t_onnx:.2f} mas rapido")

    # ---- concordancia ----
    dif = np.abs(p_torch - p_onnx)
    v_t = (p_torch >= cfg.fragment_threshold).sum(axis=0) / p_torch.shape[0]
    v_o = (p_onnx >= cfg.fragment_threshold).sum(axis=0) / p_onnx.shape[0]
    m_t, m_o = v_t >= cfg.vote_threshold, v_o >= cfg.vote_threshold
    print(f"\nmax|dif| de probabilidad : {dif.max():.2e}")
    print(f"PRB marcados torch       : {int(m_t.sum())}")
    print(f"PRB marcados onnx        : {int(m_o.sum())}")
    print(f"mascaras identicas       : {bool((m_t == m_o).all())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
