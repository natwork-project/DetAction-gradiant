# -*- coding: utf-8 -*-
"""
make_synthetic_capture.py — Generador de captura sintética (1 ventana = nfft muestras)

Genera UNA chirp compleja que ocupa X PRBs contiguos, con ruido añadido.
Guarda un .cf32 y opcionalmente el espectro (PNG).
"""

import os
import argparse
import numpy as np
from typing import Optional
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrum

def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def _ensure_int(x):
    return int(np.round(x))

def make_capture_from_config(
    config_path: str,
    out_path: str,
    chirp_prbs: int = 20,
    start_prb: Optional[int] = None,
    snr_db: float = 25.0,
    bg_amp: float = 1e-3,
    seed: int = 42,
    do_plot: bool = False,
):
    """
    Genera una captura con:
      - UNA chirp que ocupa `chirp_prbs` PRBs (contiguos)
      - chirp colocada en `start_prb` (global). Si None -> centrada.
      - SNR aproximado (dB) dentro de la banda de la chirp respecto al fondo.
      - bg_amp controla el ruido de fondo (amplitud).
    """
    cfg = load_config(config_path)
    fs = float(cfg["sample_rate"])
    nfft = int(cfg["nfft"])
    fragN = int(cfg["fragment_size"])
    scs_hz = float(cfg["scs_hz"])

    # derived
    bw_prb = 12.0 * scs_hz            # Hz per PRB
    bins_per_prb = fragN
    n_prb_total = nfft // fragN

    if chirp_prbs < 1:
        raise ValueError("chirp_prbs must be >= 1")
    if chirp_prbs > n_prb_total:
        raise ValueError("chirp_prbs cannot exceed total PRBs")

    rng = np.random.default_rng(seed)

    # decide start_prb (global index)
    if start_prb is None:
        start_prb = (n_prb_total - chirp_prbs) // 2
    else:
        start_prb = int(start_prb)

    if start_prb < 0 or start_prb + chirp_prbs > n_prb_total:
        raise ValueError(f"start_prb out of range (must satisfy 0 <= start_prb <= {n_prb_total - chirp_prbs})")

    end_prb = start_prb + chirp_prbs
    start_bin = start_prb * bins_per_prb
    end_bin = end_prb * bins_per_prb

    # Prepare fftshifted spectrum with low-level background noise
    S_shifted = (bg_amp/np.sqrt(2.0)) * (rng.normal(size=nfft) + 1j * rng.normal(size=nfft))
    S_shifted = S_shifted.astype(np.complex64)

    # Time axis and freq axis (fftshifted)
    T = nfft / fs
    t = np.arange(nfft) / fs
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0/fs))

    # Bandwidth of chirp in Hz
    BW = chirp_prbs * bw_prb

    # center frequency for the chirp band: center of the selected bins
    center_bin = start_bin + (end_bin - start_bin)//2
    f_center = float(freqs[center_bin])

    # Chirp endpoints (Hz)
    f0 = f_center - BW/2.0
    f1 = f_center + BW/2.0

    # Generate complex linear chirp in time (duration T)
    k = (f1 - f0) / T
    phase = 2.0 * np.pi * (f0 * t + 0.5 * k * t**2)
    chirp_t = np.exp(1j * phase).astype(np.complex64)

    # Window to reduce leakage
    win = np.hanning(nfft).astype(np.float32)
    chirp_t *= win

    # FFT and shift
    C = np.fft.fftshift(np.fft.fft(chirp_t, n=nfft)).astype(np.complex64)

    # Estimate background power in target bins (use current S_shifted)
    bg_segment = S_shifted[start_bin:end_bin]
    P_bg = np.mean(np.abs(bg_segment) ** 2) + 1e-12

    # Estimate chirp power in those bins (before scaling)
    C_seg = C[start_bin:end_bin]
    P_chirp = np.mean(np.abs(C_seg) ** 2) + 1e-12

    # Compute scaling factor to reach desired SNR (dB): SNR = P_chirp_scaled / P_bg
    desired_linear = 10.0 ** (float(snr_db) / 10.0)
    scale = np.sqrt((desired_linear * P_bg) / P_chirp)
    chirp_scaled = C * scale

    # Add small jitter/noise to chirp bins to avoid being "too perfect"
    jitter_amp = 0.05  # fraction of chirp amplitude
    jitter = (jitter_amp * np.abs(chirp_scaled[start_bin:end_bin])) * (
        rng.normal(size=(end_bin-start_bin,)) + 1j * rng.normal(size=(end_bin-start_bin,))
    ) / np.sqrt(2.0)
    jitter = jitter.astype(np.complex64)

    # Inject scaled chirp in the target bins (overwrite background there with chirp + jitter)
    S_shifted[start_bin:end_bin] = chirp_scaled[start_bin:end_bin] + jitter

    # Convert back to time domain
    S_unshifted = np.fft.ifftshift(S_shifted)
    t_signal = np.fft.ifft(S_unshifted, n=nfft).astype(np.complex64)

    # Save spectrum image if requested
    image_path = None
    if do_plot:
        images_root = project_path(cfg.get("images_path", "NATWORK/Images"))
        out_dir_imgs = os.path.join(images_root, "Synthetic")
        os.makedirs(out_dir_imgs, exist_ok=True)
        plot_spectrum(
            signal=t_signal,
            sample_rate=fs,
            title="Synthetic_OneWindow",
            signal_id=os.path.basename(out_path),
            output_dir=out_dir_imgs,
            fragment_idx=None,
            shift=True,
        )
        # Plot function constructs filename: spectrum_{title}_{signal_id}.png
        filename = f"spectrum_{'Synthetic_OneWindow'.replace(' ', '_')}_{os.path.basename(out_path)}.png"
        image_path = os.path.join(out_dir_imgs, filename)
        print(f"📈 Espectro guardado en: {image_path}")

    # Write to disk in cf32 format
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    t_signal.tofile(out_path)
    print(f"💾 Señal guardada en: {out_path}")

    meta = {
        "out_path": out_path,
        "nfft": nfft,
        "fragment_size": fragN,
        "n_prb_total": n_prb_total,
        "chirp_prbs": chirp_prbs,
        "start_prb": start_prb,
        "start_bin": start_bin,
        "end_bin": end_bin,
        "f0_hz": float(f0),
        "f1_hz": float(f1),
        "f_center_hz": float(f_center),
        "snr_db_requested": snr_db,
        "bg_amp": bg_amp,
        "image_path": image_path,
        "sample_rate": fs,
    }
    return meta

def main():
    parser = argparse.ArgumentParser(description="Genera captura sintética (1 ventana = nfft muestras)")
    parser.add_argument("--config", required=True, help="Ruta a config.yaml")
    parser.add_argument("--out", required=True, help="Fichero de salida (.cf32)")
    parser.add_argument("--chirp-prbs", type=int, default=20, help="Número de PRBs contiguos que ocupará la chirp")
    parser.add_argument("--start-prb", type=int, default=None, help="PRB inicial (global). Si no, centrada")
    parser.add_argument("--snr-db", type=float, default=25.0, help="SNR aproximado de la chirp respecto al fondo (dB)")
    parser.add_argument("--bg-amp", type=float, default=1e-3, help="Amplitud del ruido de fondo (fuera de chirp)")
    parser.add_argument("--seed", type=int, default=42, help="Semilla para reproducibilidad")
    parser.add_argument("--plot", action="store_true", help="Guarda el espectro de la captura generada (PNG)")
    args = parser.parse_args()

    meta = make_capture_from_config(
        args.config,
        args.out,
        chirp_prbs=args.chirp_prbs,
        start_prb=args.start_prb,
        snr_db=args.snr_db,
        bg_amp=args.bg_amp,
        seed=args.seed,
        do_plot=args.plot,
    )

    print("Generada captura con meta:")
    for k, v in meta.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
