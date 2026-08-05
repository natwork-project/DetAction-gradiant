#!/usr/bin/env python3
"""Compara el preprocesado portado con el original del repositorio de entrenamiento.

No necesita los pesos del modelo ni GPU: aísla la parte que más fácil es romper al
extraer código. Se ejecuta contra el repositorio original, del que toma las funciones
de referencia sin importarlo (evitando así sus dependencias de MongoDB y demás).

    python tools/check_preprocess_parity.py --repo /ruta/COM-NATWORK-PR-01531-DetAction
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detaction.config import DetectorConfig      # noqa: E402
from detaction import preprocess as pp           # noqa: E402

SRC = "scripts/src/utils/prepare_dataset_from_mongo.py"
FIRST_LINE, LAST_LINE = 104, 186        # resample_full_signal .. prb_fragmenter_exact


def load_reference(repo: str) -> dict:
    """Ejecuta solo las funciones de referencia, sin importar el módulo entero."""
    path = os.path.join(repo, SRC)
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encuentra {path}")
    lines = open(path).read().splitlines()[FIRST_LINE - 1:LAST_LINE]
    ns = {"np": np, "Fraction": __import__("fractions").Fraction,
          "resample_poly": __import__("scipy.signal", fromlist=["resample_poly"]).resample_poly,
          "List": list}
    exec("\n".join(lines), ns)
    for fn in ("resample_full_signal", "stft_windows", "spectrum_from_window",
               "prb_fragmenter_exact"):
        if fn not in ns:
            raise RuntimeError(f"No se pudo extraer {fn} de {SRC}. "
                               "¿Han cambiado los números de línea del original?")
    return ns


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True, help="raíz del repositorio de entrenamiento")
    ap.add_argument("--seconds", type=float, default=0.15)
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="por defecto exige igualdad exacta")
    args = ap.parse_args()

    ref = load_reference(args.repo)
    cfg = DetectorConfig()
    cfg.validate()

    rng = np.random.default_rng(1234)
    n = int(20e6 * args.seconds)
    sig = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)

    checks, failures = [], []

    # 1. remuestreo 20 -> 23.04 Msps
    a = ref["resample_full_signal"](sig, 20e6, cfg.sample_rate).astype(np.complex64)
    b = pp.resample_to(sig, 20e6, cfg.sample_rate)
    checks.append(("remuestreo", a, b))

    # 2. ventana STFT + espectro
    seg_a, w_a = next(ref["stft_windows"](a, nfft=cfg.nfft, hop=cfg.hop))
    seg_b, w_b = next(pp.stft_windows(b, cfg.nfft, cfg.hop))
    checks.append(("ventana Hann", w_a, w_b))
    checks.append(("segmento", seg_a, seg_b))

    spec_a = ref["spectrum_from_window"](seg_a, w_a, cfg.nfft)
    spec_b = pp.spectrum_from_window(seg_b, w_b, cfg.nfft)
    checks.append(("espectro", spec_a, spec_b))

    # 3. fragmentación por PRB, con y sin recorte de banda
    for label, bw in (("fragmentación (banda recortada)", cfg.occupied_bw_hz),
                      ("fragmentación (ventana completa)", None)):
        frags_a, n_a = ref["prb_fragmenter_exact"](
            spec_complex=spec_a, fs=cfg.sample_rate, scs_hz=cfg.scs_hz,
            nfft=cfg.nfft, fragment_size=cfg.fragment_size, bw_hz=bw)
        stacked_a = np.stack(frags_a, axis=0).astype(np.float32)
        cfg2 = DetectorConfig(occupied_bw_hz=bw)
        stacked_b, n_b = pp.fragment_into_prbs(spec_b, cfg2)
        if n_a != n_b:
            failures.append(f"{label}: {n_a} PRB frente a {n_b}")
        checks.append((label, stacked_a, stacked_b))

    print(f"{'comprobación':34s} {'forma':>22s} {'dif_máx':>11s}  estado")
    for name, x, y in checks:
        if x.shape != y.shape:
            print(f"{name:34s} {str(x.shape)+' vs '+str(y.shape):>22s} "
                  f"{'—':>11s}  FALLO (forma)")
            failures.append(name)
            continue
        d = float(np.abs(np.asarray(x) - np.asarray(y)).max()) if x.size else 0.0
        ok = d <= args.tolerance
        if not ok:
            failures.append(name)
        print(f"{name:34s} {str(x.shape):>22s} {d:11.3e}  {'ok' if ok else 'FALLO'}")

    print()
    if failures:
        print("NO SUPERADA — difieren: " + ", ".join(sorted(set(failures))))
        return 1
    print("El preprocesado portado es idéntico al original.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
