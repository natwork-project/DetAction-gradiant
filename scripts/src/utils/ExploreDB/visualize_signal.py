# -*- coding: utf-8 -*-
import os
import numpy as np
import matplotlib.pyplot as plt
from pymongo import MongoClient
from bson import ObjectId

# --- Utils del proyecto (tal y como ya usabas) ---
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrogram, plot_spectrum
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import (
    load_signal_file,
    stft_windows,              # NEW: usamos la misma STFT que en el pipeline
    spectrum_from_window,      # NEW: FFT centrada por ventana
)

# ==============================
# Helpers de visualización
# ==============================

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _db(mag: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Convierte magnitud a dB para plotting."""
    return 20.0 * np.log10(np.abs(mag) + eps)

# NEW: recorte centrado por fracción (0<cf<=1). Operación visual, no fuerza múltiplos de PRB.
def _crop_center(arr: np.ndarray, fraction: float) -> np.ndarray:
    fraction = float(np.clip(fraction, 0.0, 1.0))
    if fraction >= 1.0:
        return arr
    n = arr.shape[0]
    k = int(round(n * fraction))
    k = max(1, min(k, n))
    start = (n - k) // 2
    end = start + k
    return arr[start:end]

# NEW: dibuja espectro por ventana STFT
def _plot_window_spectrum(
    spec_complex: np.ndarray,
    out_path: str,
    title: str,
    prb_grid: bool = True,
    nfft: int | None = None,
    fragment_size: int | None = None,
    annotate_crop: bool = False,
    full_len: int | None = None,
):
    """
    Guarda un plot del espectro (|FFT| en dB) de una ventana STFT.
    - prb_grid: si True, dibuja líneas verticales cada fragment_size bins (cuando nfft y fragment_size están dados).
    - annotate_crop: si True y full_len está dado, pintar el rango central recortado visualmente.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    y = _db(spec_complex)
    x = np.arange(len(y)) - (len(y) // 2)  # eje de bins centrado (0 ~ DC)
    ax.plot(x, y, linewidth=1.0)
    ax.set_title(title)
    ax.set_xlabel("Bins (centrados)")
    ax.set_ylabel("|FFT| (dB)")
    ax.grid(True, linestyle=":", alpha=0.5)

    # NEW: rejilla de PRBs si conocemos nfft y fragment_size
    if prb_grid and nfft is not None and fragment_size is not None and fragment_size > 0:
        # las líneas de PRB cada fragment_size bins dentro del rango visible
        n_prb = nfft // fragment_size
        half = nfft // 2
        # posición 0 del eje x corresponde al centro → vamos de -half a +half
        # trazamos líneas cada fragment_size bins
        for k in range(-half, half + 1, fragment_size):
            ax.axvline(k, linestyle="--", linewidth=0.5, alpha=0.4)

        ax.text(
            0.01, 0.95,
            f"PRBs aprox: {n_prb}",
            transform=ax.transAxes, ha="left", va="top", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
        )

    # NEW: sombreado del recorte (si queremos visualizarlo)
    if annotate_crop and full_len is not None:
        # El array ya está recortado. Calculamos el ancho del recorte relativo a la longitud original.
        cropped_len = len(y)
        if full_len > 0 and cropped_len <= full_len:
            frac = cropped_len / full_len
            k = int(round(full_len * frac))
            start = -(full_len // 2) + (full_len - k) // 2
            end = start + k
            ax.axvspan(start, end, color="gray", alpha=0.08, label="Recorte central")
            ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

# ==============================
# Script principal
# ==============================

def main_visualize_signal(
    sig_id: str,
    config_path: str = "NATWORK/scripts/src/utils/config/config.yaml",
    output_root: str = None,
    max_windows: int = 12,                 # NEW: máximo de ventanas STFT a exportar
    central_fraction: float | None = None, # NEW: si se pasa (0<cf<1), se dibuja también el espectro recortado centrado
    save_both_full_and_cropped: bool = True, # NEW: guarda tanto el espectro completo como el recortado
    draw_prb_grid: bool = True,            # NEW: dibuja líneas cada fragment_size bins
):
    """
    Carga la señal por ID de Mongo, genera espectro global y espectrograma global
    y, además, exporta los espectros (FFT centrada) de las primeras N ventanas STFT.

    central_fraction:
        - None  -> no aplicar recorte en la visualización por ventana.
        - (0,1) -> recortar centrado a esa fracción (solo visualización).
    """
    # --- Config ---
    config = load_config(config_path)
    images_base = config["images_path"]
    nfft = int(config["nfft"])            # NEW: STFT params
    hop = int(config["hop"])              # NEW: STFT params
    fragment_size = int(config["fragment_size"])  # NEW: para rejilla PRB

    # --- Paths de salida ---
    if output_root is None:
        output_root = os.path.join(images_base, "Testing")  # usabas esto en tu ejemplo
    out_dir = os.path.join(output_root, str(sig_id))
    _ensure_dir(out_dir)

    # --- Mongo ---
    MONGO_URI = "mongodb://mongo:27017"
    DB_NAME = "signaldb"
    COLLECTION_NAME = "sigmf"

    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    # --- Busca documento ---
    doc = collection.find_one({"_id": ObjectId(sig_id)})
    if not doc:
        print(f"❌ Señal no encontrada: {sig_id}")
        return

    try:
        datatype = doc["metadata"]["global"]["core:datatype"]
        sample_rate = float(doc["metadata"]["global"]["core:sample_rate"])
        anns = doc["metadata"].get("annotations", []) or []
        label = anns[0].get("core:label", "N/A") if anns else "N/A"
    except Exception as e:
        print(f"❌ Error extrayendo metadatos: {e}")
        return

    sigmf_path = f"/data/db/{sig_id}.sigmf-data"
    if not os.path.isfile(sigmf_path):
        print(f"❌ Archivo .sigmf-data no encontrado: {sigmf_path}")
        return

    # --- Carga señal completa ---
    signal = load_signal_file(sigmf_path, datatype)
    if signal is None:
        print("❌ No se pudo cargar la señal")
        return

    print(f"✅ Señal {sig_id} cargada | len={len(signal)} | dtype={signal.dtype} | Label: {label}")

    # --- Visualizaciones globales (como ya hacías) ---
    plot_spectrum(signal, sample_rate, f"{label} (global)", str(sig_id), out_dir)
    plot_spectrogram(signal, sample_rate, f"{label} (global)", str(sig_id), out_dir)
    print(f"✅ Espectro y espectrograma global guardados en {out_dir}/")

    # ==============================
    # NEW: Espectros por ventana de la STFT
    # ==============================
    # Guardaremos las primeras 'max_windows' ventanas para no saturar disco
    count = 0
    for win_idx, (seg, w) in enumerate(stft_windows(signal, nfft=nfft, hop=hop)):
        if count >= max_windows:
            break

        # FFT centrada de la ventana (mismo método que training)
        spec = spectrum_from_window(seg, w, nfft)  # complejo, fftshift
        full_len = len(spec)

        # 1) Espectro completo
        if save_both_full_and_cropped or central_fraction is None:
            out_full = os.path.join(out_dir, f"stft_win_{win_idx:04d}_full.png")
            _plot_window_spectrum(
                spec_complex=spec,
                out_path=out_full,
                title=f"STFT ventana {win_idx} · FULL · nfft={nfft}, hop={hop}",
                prb_grid=draw_prb_grid,
                nfft=nfft,
                fragment_size=fragment_size,
                annotate_crop=False,
                full_len=full_len,
            )

        # 2) (Opcional) Espectro recortado centrado a 'central_fraction' (visual)
        if central_fraction is not None and 0.0 < central_fraction < 1.0:
            spec_cropped = _crop_center(spec, central_fraction)
            out_crop = os.path.join(out_dir, f"stft_win_{win_idx:04d}_crop_cf_{central_fraction:.2f}.png")
            _plot_window_spectrum(
                spec_complex=spec_cropped,
                out_path=out_crop,
                title=f"STFT ventana {win_idx} · CROP cf={central_fraction:.2f}",
                prb_grid=draw_prb_grid,
                nfft=nfft,
                fragment_size=fragment_size,
                annotate_crop=True,   # sombrear la zona recortada referida al full_len
                full_len=full_len,
            )

        count += 1

    print(f"✅ Guardados {count} espectros de ventanas STFT en {out_dir}/")
    print("ℹ️ Sugerencia: si quieres emular tu heurística de 'jamming sin BW ⇒ mitad centrada', usa central_fraction=0.5")

# --- CLI / ejemplo de uso ---
if __name__ == "__main__":
    # Puedes fijar aquí el ID para pruebas rápidas
    sig_id = "661907e38f868bf75ba80a50"

    # Carga config (ruta igual que ya usabas)
    config_path = "NATWORK/scripts/src/utils/config/config.yaml"
    cfg = load_config(config_path)

    # Directorio de salida (igual que tu ejemplo)
    output_path = os.path.join(cfg["images_path"], "Testing")

    # Llamada con opciones nuevas
    # - max_windows: cuántas ventanas STFT exportar
    # - central_fraction: si quieres ver también el recorte (p.ej., 0.5 para "mitad centrada")
    # - save_both_full_and_cropped: guarda tanto el espectro completo como el recortado
    main_visualize_signal(
        sig_id=sig_id,
        config_path=config_path,
        output_root=output_path,
        max_windows=12,                  # NEW
        central_fraction=0.5,            # NEW: pon None si no quieres recorte visual
        save_both_full_and_cropped=True, # NEW
        draw_prb_grid=True,              # NEW
    )
