# -*- coding: utf-8 -*-
"""
channel_validation_plots.py
-----------------------------------------
Conjunto de gráficos para validar el canal:
  1) Mapa de sombra: scatter (x,y) coloreado por shadowing (dB).
  2) Semivariograma empírico de shadowing + curva teórica (kernel gaussiano).
  3) Heatmap de SNR (UE × PRB).
  4) CDFs de SNR (global y por-UE).

Pensado para trabajar con:
  - topology.py (para posiciones)
  - channel_models.py (para calcular SNR y shadowing correlado)

Guardará las imágenes en la ruta indicada. Si existe config.yaml y la utilidad
load_config, usará la clave "images_path" del proyecto.

Requisitos: numpy, matplotlib. (sin SciPy)
"""

import os
from typing import Optional, Tuple, Literal

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# (Opcional) rutas desde config.yaml del proyecto
try:
    from NATWORK.scripts.src.utils.config import load_config
except Exception:
    load_config = None

# Dependencias del canal/topología
from NATWORK.scripts.src.Action.topology import generate_ue_positions, get_gnb_xy
from NATWORK.scripts.src.Action.channel_models import (
    ChannelConfig,
    make_channel_config_from_dict,
    compute_snr_matrix,
    shadowing_lognormal_correlated,
)


# ==========================
# ===== Utilidades I/O =====
# ==========================

def project_path(relative: str) -> str:
    """Devuelve ruta absoluta basada en PROJECT_ROOT o '.'."""
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ================================
# ======= Plot: Shadowing ========
# ================================

def plot_shadowing_scatter(
    ues_xy: np.ndarray,
    sh_db: np.ndarray,
    area_size_m: float,
    out_path: str,
    gnb_xy: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Scatter (x,y) coloreado por shadowing (dB), centrado en 0 con colormap divergente.

    Args:
        ues_xy: (N,2) posiciones UE.
        sh_db: (N,) shadowing en dB (media ~0).
        area_size_m: lado del cuadrado (para ejes 0..L).
        out_path: ruta de salida PNG.
        gnb_xy: opcional, dibuja gNB como estrella roja.
    """
    fig, ax = plt.subplots(figsize=(6.2, 6.0))
    ax.set_xlim(0, area_size_m)
    ax.set_ylim(0, area_size_m)
    ax.set_aspect("equal", adjustable="box")
    # Centro en 0 con TwoSlopeNorm => resaltamos positivos/negativos
    vmax = max(3.0, float(np.max(np.abs(sh_db))) if sh_db.size > 0 else 3.0)
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    sc = ax.scatter(ues_xy[:, 0], ues_xy[:, 1], c=sh_db, s=40, cmap="RdBu_r", norm=norm, edgecolors="k", linewidths=0.3)
    if gnb_xy is not None:
        ax.scatter([gnb_xy[0]], [gnb_xy[1]], marker="*", s=260, color="gold", edgecolors="k", linewidths=0.6, label="gNB")
        ax.legend(loc="upper right")

    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Shadowing (dB)")
    ax.set_title("Mapa de sombra (log-normal correlado)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, ls="--", alpha=0.35)
    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# =========================================
# ======= Plot: Semivariograma (γ) ========
# =========================================

def plot_shadowing_semivariogram(
    ues_xy: np.ndarray,
    sh_db: np.ndarray,
    sigma_db: float,
    corr_len_m: float,
    out_path: str,
    n_bins: int = 20,
    max_dist: Optional[float] = None,
) -> None:
    """
    Semivariograma empírico γ(h) = 0.5 * E[(Z(x) - Z(x+h))^2], con curva teórica:
      γ_teo(h) = σ^2 * (1 - exp(-(h/L)^2))    (kernel gaussiano)

    Args:
        ues_xy: (N,2)
        sh_db: (N,)
        sigma_db: desviación típica (σ, dB) usada al generar shadowing
        corr_len_m: longitud de correlación (L, m)
        out_path: PNG de salida
        n_bins: nº de bins de distancia
        max_dist: tope de distancia (por defecto, máximo observado)
    """
    N = ues_xy.shape[0]
    if N < 2:
        raise ValueError("Se necesitan ≥2 UEs para semivariograma")

    # Distancias y diferencias (upper triangle)
    dx = ues_xy[:, None, 0] - ues_xy[None, :, 0]
    dy = ues_xy[:, None, 1] - ues_xy[None, :, 1]
    D = np.sqrt(dx * dx + dy * dy)
    iu = np.triu_indices(N, k=1)
    d_pairs = D[iu]                 # (M,)
    z_diff2 = (sh_db[iu[0]] - sh_db[iu[1]]) ** 2  # (M,)

    if max_dist is None:
        max_dist = float(np.max(d_pairs))
    bins = np.linspace(0.0, max_dist, n_bins + 1)
    mids = 0.5 * (bins[:-1] + bins[1:])
    gamma_emp = np.zeros(n_bins, dtype=float)
    count = np.zeros(n_bins, dtype=int)

    # Promedia 0.5*(ΔZ)^2 por bin
    inds = np.digitize(d_pairs, bins) - 1  # 0..n_bins-1
    for b in range(n_bins):
        sel = (inds == b)
        if np.any(sel):
            gamma_emp[b] = 0.5 * float(np.mean(z_diff2[sel]))
            count[b] = int(np.sum(sel))
        else:
            gamma_emp[b] = np.nan

    # Curva teórica
    h = np.linspace(0.0, max_dist, 200)
    gamma_teo = (sigma_db ** 2) * (1.0 - np.exp(-(h / max(corr_len_m, 1e-6)) ** 2))

    # Plot
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(h, gamma_teo, label="Teórico (kernel gaussiano)", lw=2)
    ax.scatter(mids, gamma_emp, s=30, label="Empírico", zorder=3)
    ax.set_xlabel("Separación h (m)")
    ax.set_ylabel("Semivariograma γ(h) [dB²]")
    ax.set_title("Semivariograma de shadowing")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend()
    # Añade eje superior con nº de pares por bin
    ax2 = ax.twinx()
    ax2.bar(mids, count, width=(bins[1]-bins[0])*0.9, alpha=0.15, color="grey")
    ax2.set_ylabel("Nº de pares")
    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ==================================
# ======= Plot: Heatmap SNR  =======
# ==================================

def plot_snr_heatmap_uxp(
    snr_prbs_2d: np.ndarray,
    out_path: str,
    order_by: Literal["distance", "mean", "none"] = "distance",
    ues_xy: Optional[np.ndarray] = None,
    gnb_xy: Optional[Tuple[float, float]] = None,
) -> None:
    """
    Heatmap de SNR (UE × PRB) con orden configurable de las filas.

    Args:
        snr_prbs_2d: (N, P) SNR en dB.
        out_path: ruta del PNG de salida.
        order_by:
          - "distance" (por defecto): ordena UEs por distancia 2D al gNB (cerca→lejos).
              Requiere ues_xy y gnb_xy. Si faltan, cae en "mean".
          - "mean": ordena por SNR media del UE (descendente).
          - "none": no reordena (usa el orden original de snr_prbs_2d).
        ues_xy: (N,2) posiciones de UEs (solo para order_by="distance").
        gnb_xy: (2,) posición del gNB (solo para order_by="distance").
    """
    snr = np.array(snr_prbs_2d, dtype=float)
    N = snr.shape[0]

    order = None
    if order_by == "distance":
        if (ues_xy is not None) and (gnb_xy is not None) and (len(ues_xy) == N):
            dx = ues_xy[:, 0] - float(gnb_xy[0])
            dy = ues_xy[:, 1] - float(gnb_xy[1])
            d = np.sqrt(dx*dx + dy*dy)
            order = np.argsort(d)  # cerca -> lejos
        else:
            print("[plot_snr_heatmap_uxp] Aviso: 'distance' requiere ues_xy y gnb_xy; usando 'mean'.")
            order_by = "mean"  # fallback

    if order_by == "mean":
        if N > 0:
            order = np.argsort(-snr.mean(axis=1))  # descendente (mejor UE arriba)

    if order_by == "none":
        order = None

    if order is not None:
        snr = snr[order, :]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    im = ax.imshow(snr, aspect="auto", cmap="viridis")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("SNR (dB)")
    ax.set_xlabel("Índice de PRB")
    ylabel = {
        "distance": "Índice de UE (cerca → lejos)",
        "mean": "Índice de UE (SNR media ↓)",
        "none": "Índice de UE",
    }[order_by]
    ax.set_ylabel(ylabel)
    ax.set_title("Heatmap SNR — UE × PRB")
    ax.grid(False)
    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ===============================
# ======= Plot: CDF SNR   =======
# ===============================

def plot_snr_cdfs(
    snr_prbs_2d: np.ndarray,
    out_path: str,
    max_ues_lines: int = 8,
    seed_sample: Optional[int] = 1234,
) -> None:
    """
    CDFs de SNR:
      - Una CDF global (todas las muestras N×P).
      - Hasta 'max_ues_lines' CDFs por-UE (muestreadas para no saturar).

    Args:
        snr_prbs_2d: (N,P) en dB.
        out_path: PNG de salida.
        max_ues_lines: nº máx. de UEs a dibujar (si hay muchos, se submuestrean).
        seed_sample: semilla para elegir UEs representativos.
    """
    N, P = snr_prbs_2d.shape
    data_global = snr_prbs_2d.ravel()

    def ecdf(arr: np.ndarray):
        x = np.sort(arr)
        y = np.linspace(0, 1, x.size, endpoint=True)
        return x, y

    xg, yg = ecdf(data_global)

    rng = np.random.default_rng(seed_sample)
    idx = np.arange(N)
    if N > max_ues_lines:
        idx = rng.choice(idx, size=max_ues_lines, replace=False)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    # CDF global
    ax.plot(xg, yg, lw=2.2, label=f"Global (N·P={N*P})", zorder=3)

    # CDF por-UE
    for u in idx:
        xu, yu = ecdf(snr_prbs_2d[u, :])
        ax.plot(xu, yu, lw=1.0, alpha=0.65, label=f"UE {int(u)}")

    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("F(x)")
    ax.set_title("CDFs de SNR — global y por-UE")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=9, framealpha=0.9)
    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# =========================================
# ======= Demo rápida (standalone)  ========
# =========================================

if __name__ == "__main__":
    """
    Demo de validación end-to-end:
      - Genera topología en un cuadrado L×L con gNB en el centro.
      - Construye la config del canal (desde config.yaml si existe).
      - Calcula:
          * shadowing correlado (dB)    -> plots 1 y 2
          * SNR por UE×PRB (dB)         -> plots 3 y 4
      - Guarda los PNG en la carpeta de imágenes del proyecto o 'Images_local'.

    Parámetros por defecto (ajusta abajo):
      - L = 100 m, N = 50 UEs, P = 50 PRBs
    """
    # --------------------------
    # Parámetros de la demo
    # --------------------------
    AREA_SIZE_M = 100.0
    NUM_UES = 50
    NUM_PRBS = 50
    GNB_XY = None            # None => centro del cuadrado
    RNG_SEED = 42

    # Cargar config del proyecto (si existe) para elegir carpeta de imágenes
    if load_config is not None:
        try:
            cfg = load_config(project_path("NATWORK/scripts/src/utils/config/config.yaml"))
            images_base = project_path(cfg.get("images_path", "NATWORK/Images"))
            channel_dict = cfg.get("channel", {})
        except Exception:
            images_base = project_path("Images_local")
            channel_dict = {}
    else:
        images_base = project_path("Images_local")
        channel_dict = {}

    ensure_dir(images_base)

    # Construir config del canal (desde YAML si hay; si no, defaults)
    chan_cfg = make_channel_config_from_dict(channel_dict)
    # Asegurar que el ancho de PRB case con el simulador si lo conoces (180 kHz por defecto):
    # chan_cfg = ChannelConfig(**{**chan_cfg.__dict__, "prb_bandwidth_hz": 180e3})

    # RNG
    rng = np.random.default_rng(RNG_SEED)

    # --- Topología
    ues_xy = generate_ue_positions(NUM_UES, AREA_SIZE_M, seed=RNG_SEED)
    gnb_xy = get_gnb_xy(AREA_SIZE_M, gnb_xy=GNB_XY)

    # --- Shadowing correlado (para plots 1 y 2)
    sh_db = shadowing_lognormal_correlated(
        ues_xy=ues_xy,
        std_db=chan_cfg.shadowing_std_db,
        corr_len_m=chan_cfg.shadowing_corr_len_m,
        rng=rng,
    )

    # ---- Plot 1: Mapa de sombra
    out1 = os.path.join(images_base, "chan_valid_shadow_map.png")
    plot_shadowing_scatter(ues_xy, sh_db, area_size_m=AREA_SIZE_M, out_path=out1, gnb_xy=gnb_xy)
    print("Mapa de sombra guardado en:", out1)

    # ---- Plot 2: Semivariograma
    out2 = os.path.join(images_base, "chan_valid_semivariogram.png")
    plot_shadowing_semivariogram(
        ues_xy, sh_db,
        sigma_db=chan_cfg.shadowing_std_db,
        corr_len_m=chan_cfg.shadowing_corr_len_m,
        out_path=out2,
        n_bins=20,
        max_dist=None,
    )
    print("Semivariograma guardado en:", out2)

    # --- SNR por UE×PRB (para plots 3 y 4)
    snr_prbs_2d = compute_snr_matrix(
        ues_xy=ues_xy,
        gnb_xy=gnb_xy,
        num_prbs=NUM_PRBS,
        cfg=chan_cfg,
        rng=rng,
    )

    # ---- Plot 3: Heatmap SNR (UE × PRB)
    out3 = os.path.join(images_base, "chan_valid_snr_heatmap_uxp.png")
    plot_snr_heatmap_uxp(
        snr_prbs_2d,
        out_path=out3,
        order_by="distance",   
        ues_xy=ues_xy,
        gnb_xy=gnb_xy,
    )
    print("Heatmap SNR UE×PRB guardado en:", out3)

    # ---- Plot 4: CDFs de SNR (global + por-UE)
    out4 = os.path.join(images_base, "chan_valid_snr_cdfs.png")
    plot_snr_cdfs(snr_prbs_2d, out_path=out4, max_ues_lines=8, seed_sample=1234)
    print("CDFs SNR guardadas en:", out4)
