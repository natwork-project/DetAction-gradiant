#!/usr/bin/env python3
"""
Analiza una captura IQ (.cfile, formato GNU Radio: complex64 intercalado I/Q)
y comprueba si hay clipping (saturación del ADC) mirando la amplitud.

Uso:
    python3 check_clipping.py captura.cfile
    python3 check_clipping.py captura.cfile --rail 1.0 --margen 0.001
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def downsample_max(x, n_puntos):
    """Reduce x a ~n_puntos usando el máximo de cada bloque, para no perder los picos al graficar."""
    bloque = max(1, len(x) // n_puntos)
    recorte = len(x) - (len(x) % bloque)
    return x[:recorte].reshape(-1, bloque).max(axis=1)


def main():
    parser = argparse.ArgumentParser(description="Comprueba clipping en una captura IQ")
    parser.add_argument("archivo", help="ruta al fichero de captura (.cfile)")
    parser.add_argument("--rail", type=float, default=1.0, help="valor máximo del rango del ADC (por defecto 1.0)")
    parser.add_argument("--margen", type=float, default=0.001,
                         help="margen relativo bajo el techo para contar una muestra como saturada (por defecto 0.1%%)")
    parser.add_argument("--salida", default=None, help="ruta de la imagen de salida")
    args = parser.parse_args()

    data = np.fromfile(args.archivo, dtype=np.complex64)
    if data.size == 0:
        raise SystemExit("El fichero está vacío o no se pudo leer como complex64")

    amplitud = np.abs(data)          # sqrt(I^2 + Q^2), la magnitud de cada muestra IQ
    I, Q = data.real, data.imag

    umbral = args.rail * (1 - args.margen)
    clip_I = np.abs(I) >= umbral
    clip_Q = np.abs(Q) >= umbral
    clip_muestra = clip_I | clip_Q

    pct_I = 100 * clip_I.mean()
    pct_Q = 100 * clip_Q.mean()
    pct_total = 100 * clip_muestra.mean()

    print(f"Fichero: {args.archivo}")
    print(f"Muestras totales: {data.size:,}")
    print(f"Canal I saturado: {pct_I:.9f}%")
    print(f"Canal Q saturado: {pct_Q:.9f}%")
    print(f"Muestras saturadas (I o Q): {pct_total:.9f}%")

    # ventana con más densidad de clipping, para el zoom
    ventana = 2000
    if data.size > ventana:
        densidad = np.convolve(clip_muestra.astype(np.float32), np.ones(ventana) / ventana, mode="valid")
        inicio = int(np.argmax(densidad))
    else:
        inicio = 0
    zoom_amp = amplitud[inicio:inicio + ventana]
    zoom_clip = clip_muestra[inicio:inicio + ventana]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8))

    overview = downsample_max(amplitud, 20000)
    axes[0].plot(overview, lw=0.5, color="#1f77b4")
    axes[0].axhline(args.rail, color="red", ls="--", lw=1, label=f"techo ADC ({args.rail})")
    axes[0].set_title(f"Amplitud de toda la captura (envolvente de picos) — saturado: {pct_total:.2f}%")
    axes[0].set_xlabel(f"bloque de muestras (cada punto = máximo de ~{max(1, data.size // 20000)} muestras)")
    axes[0].set_ylabel("amplitud")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(np.arange(len(zoom_amp)), zoom_amp, lw=1, color="#1f77b4")
    axes[1].scatter(np.where(zoom_clip)[0], zoom_amp[zoom_clip], color="red", s=15, zorder=5, label="muestras saturadas")
    axes[1].axhline(args.rail, color="red", ls="--", lw=1)
    axes[1].set_title(f"Zoom en la zona con más clipping (muestra inicial {inicio:,})")
    axes[1].set_xlabel("muestra")
    axes[1].set_ylabel("amplitud")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    salida = args.salida or (args.archivo.rsplit(".", 1)[0] + "_clipping.png")
    plt.savefig(salida, dpi=140)
    print(f"Gráfica guardada en: {salida}")


if __name__ == "__main__":
    main()
