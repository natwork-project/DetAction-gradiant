#!/usr/bin/env python3
"""Comprueba que este paquete reproduce los resultados del repositorio de entrenamiento.

Es la prueba que decide si la extracción es correcta. Compara la salida del detector
sobre las capturas del laboratorio con los ficheros `probs_*.npy` que produjo
`infer_prb_jamming.py` en su día.

    python tools/check_parity.py \\
        --model models/detector.onnx --backend onnx \\
        --stats models/mean_var_step_1.0.json \\
        --captures /ruta/UPLOAD_D2 \\
        --reference /ruta/report_infer_d2

Un fallo aquí antes de tocar nada de streaming ahorra depurar dos capas a la vez.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detaction.config import DetectorConfig, FragmentStats   # noqa: E402
from detaction.detector import JammingDetector               # noqa: E402
from detaction.preprocess import load_iq                     # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    ap.add_argument("--stats", required=True, help="mean_var_step_1.0.json")
    ap.add_argument("--captures", required=True, help="carpeta con los *_3s.cfile")
    ap.add_argument("--reference", required=True, help="carpeta con los probs_*.npy")
    ap.add_argument("--sr", type=float, default=20e6, help="tasa real de las capturas")
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = DetectorConfig()
    det = JammingDetector(args.model, cfg=cfg,
                          stats=FragmentStats.from_json(args.stats),
                          backend=args.backend, device=args.device)

    caps = sorted(f for f in os.listdir(args.captures) if f.endswith("_3s.cfile"))
    if not caps:
        print(f"No hay capturas *_3s.cfile en {args.captures}")
        return 2

    print(f"{'captura':22s} {'ref_max':>8s} {'obt_max':>8s} {'dif_max':>9s} "
          f"{'PRB ref':>8s} {'PRB obt':>8s}  estado")
    worst, failed, checked = 0.0, [], 0

    for cap in caps:
        tag = cap[:-len("_3s.cfile")]
        ref_path = os.path.join(args.reference, f"probs_{tag}.npy")
        if not os.path.exists(ref_path):
            print(f"{tag:22s} {'—':>8s} {'—':>8s} {'—':>9s} {'—':>8s} {'—':>8s}  sin referencia")
            continue

        ref = np.load(ref_path).astype(np.float64)
        res = det.run(load_iq(os.path.join(args.captures, cap)), args.sr)
        got = res.vote_fraction.astype(np.float64)

        if got.shape != ref.shape:
            print(f"{tag:22s} forma {got.shape} frente a {ref.shape}  FALLO")
            failed.append(tag)
            continue

        diff = float(np.abs(got - ref).max())
        worst = max(worst, diff)
        checked += 1
        ok = diff <= args.tolerance
        if not ok:
            failed.append(tag)
        print(f"{tag:22s} {ref.max():8.4f} {got.max():8.4f} {diff:9.2e} "
              f"{int((ref >= cfg.vote_threshold).sum()):8d} "
              f"{res.n_prb_jammed:8d}  {'ok' if ok else 'FALLO'}")

    print()
    print(f"Capturas comparadas: {checked}   diferencia máxima: {worst:.3e}   "
          f"tolerancia: {args.tolerance:.1e}")
    if failed:
        print(f"NO SUPERADA — discrepan: {', '.join(failed)}")
        print("Antes de seguir, revisa en este orden: normalización por ventana, "
              "estadísticas de fragmento, recorte de banda ocupada y umbral por fragmento.")
        return 1
    print("PARIDAD CORRECTA: el paquete reproduce los resultados de referencia.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
