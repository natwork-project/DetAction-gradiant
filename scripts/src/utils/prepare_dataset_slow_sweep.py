# -*- coding: utf-8 -*-
"""
prepare_dataset_slow_sweep.py — Genera ejemplos sinteticos de jamming "sweep lento"
(periodo ~0.3-2s, mucho mayor que una ventana STFT del modelo) y los fusiona con el
dataset real ya construido (train/val_dataset_step_{step}.pkl), normalizando con las
mismas estadisticas (mean_var_step_{step}.json) usadas para el resto del corpus.

Motivacion: el corpus real solo contiene un jamming "sweep" de periodo 10us (ver
comentarios en Mongo: "Jamming Sweep Period 10us"), que dentro de una ventana STFT de
~45ms se ve como energia de banda ancha (miles de ciclos por ventana). Un sweep de
periodo ~1s, en cambio, apenas se mueve dentro de una ventana (se ve como un tono
estrecho derivando lentamente) -- un regimen espectral distinto que el modelo nunca
vio, y que explica por que best_model.pth no detecta capturas reales de este tipo.
"""
import os
import json
import pickle
import shutil
import random
import argparse

import numpy as np

from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import (
    stft_windows,
    spectrum_from_window,
    prb_fragmenter_exact,
    normalize_frag,
)


def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)


def generate_slow_sweep(fs: float, n_samples: int, f_center: float, bw: float,
                         period: float, snr_db: float, phase0: float = 0.0) -> np.ndarray:
    """Sweep periodico lineal tipo diente de sierra (reset de fase en cada ciclo)."""
    t = np.arange(n_samples) / fs
    f_start = f_center - bw / 2.0
    f_end = f_center + bw / 2.0
    frac = np.mod(t, period) / period
    inst_freq = f_start + frac * (f_end - f_start)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs + phase0
    sig = np.exp(1j * phase).astype(np.complex64)

    signal_power = float(np.mean(np.abs(sig) ** 2))
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power / 2.0) * (
        np.random.randn(n_samples) + 1j * np.random.randn(n_samples)
    )
    return (sig + noise).astype(np.complex64)


def fragment_signal(x: np.ndarray, fs: float, nfft: int, hop: int, scs_hz: float,
                     fragment_size: int, bw_hz: float):
    """Aplica el mismo pipeline STFT+PRB que prepare_dataset_from_mongo.py."""
    frags_out = []
    for seg, w in stft_windows(x, nfft=nfft, hop=hop):
        spec = spectrum_from_window(seg, w, nfft)
        frags, _ = prb_fragmenter_exact(
            spec_complex=spec, fs=fs, scs_hz=scs_hz, nfft=nfft,
            fragment_size=fragment_size, bw_hz=bw_hz,
        )
        frags_out.extend(frags)
    return frags_out


def build_synthetic_jamming_fragments(
    config: dict,
    n_signals: int,
    seed: int,
    n_windows: int = 16,
    period_range=(0.3, 2.0),
    bw_range=(1.0e6, 4.0e6),
    snr_range=(5.0, 25.0),
    margin: float = 1.3,
):
    fs = float(config["sample_rate"])
    nfft = int(config["nfft"])
    hop = int(config["hop"])
    scs_hz = float(config["scs_hz"])
    fragment_size = int(config["fragment_size"])
    bw_prb = 12.0 * scs_hz
    n_samples = n_windows * hop + (nfft - hop)  # cubre exactamente n_windows ventanas STFT

    rng = random.Random(seed)
    np.random.seed(seed)

    all_frags = []
    for i in range(n_signals):
        period = rng.uniform(*period_range)
        bw = rng.uniform(*bw_range)
        snr_db = rng.uniform(*snr_range)
        phase0 = rng.uniform(0, 2 * np.pi)

        # Recorte centrado a un numero entero de PRBs, con margen sobre el ancho del sweep,
        # asi el modelo no aprende "silencio == jamming" en PRBs lejos del sweep.
        n_prb_crop = max(1, int(np.ceil((bw * margin) / bw_prb)))
        bw_hz_crop = n_prb_crop * bw_prb

        sig = generate_slow_sweep(fs, n_samples, f_center=0.0, bw=bw, period=period,
                                   snr_db=snr_db, phase0=phase0)
        frags = fragment_signal(sig, fs, nfft, hop, scs_hz, fragment_size, bw_hz_crop)

        for prb_idx, frag in enumerate(frags):
            all_frags.append({
                "id": f"synt_slow_sweep_{seed}_{i}",
                "prb": prb_idx,
                "signal": frag,
                "label": 1,  # jamming
            })
        print(f"[{i + 1}/{n_signals}] period={period:.2f}s bw={bw / 1e6:.2f}MHz "
              f"snr={snr_db:.1f}dB n_prb_crop={n_prb_crop} -> {len(frags)} fragmentos")

    return all_frags


def merge_into_dataset(path: str, new_frags: list, name: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"No se encontro {path}. Genera antes el dataset real con "
            f"docker_prepare_dataset_from_mongo.sh"
        )
    backup_path = path + ".bak"
    if not os.path.isfile(backup_path):
        shutil.copy2(path, backup_path)
        print(f"💾 Backup guardado en {backup_path}")

    with open(path, "rb") as f:
        existing = pickle.load(f)

    before_jam = sum(1 for it in existing if it["label"] == 1)
    before_5g = sum(1 for it in existing if it["label"] == 0)

    merged = existing + new_frags

    with open(path, "wb") as f:
        pickle.dump(merged, f)

    after_jam = sum(1 for it in merged if it["label"] == 1)
    after_5g = sum(1 for it in merged if it["label"] == 0)
    print(f"\n✅ {name}: {len(existing)} -> {len(merged)} fragmentos "
          f"(jamming {before_jam}->{after_jam}, 5G {before_5g}->{after_5g})")


def main():
    parser = argparse.ArgumentParser(description="Genera y fusiona jamming sweep lento sintetico")
    parser.add_argument("--config", default="NATWORK/scripts/src/utils/config/config.yaml")
    parser.add_argument("--n-train", type=int, default=30)
    parser.add_argument("--n-val", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    config = load_config(project_path(args.config))
    step = config["step"]
    data_path = project_path(config["data_path"])
    results_path = project_path(config["results_path"])

    stats_path = os.path.join(results_path, f"mean_var_step_{step}.json")
    with open(stats_path, "r") as f:
        stats = json.load(f)
    mean_r, std_r = stats["mean_r"], stats["std_r"]
    mean_i, std_i = stats["mean_i"], stats["std_i"]
    print(f"📊 Usando estadisticas de normalizacion existentes: {stats_path}")

    print("\n🌀 Generando fragmentos sinteticos de entrenamiento...")
    train_frags = build_synthetic_jamming_fragments(config, args.n_train, seed=args.seed)
    print("\n🌀 Generando fragmentos sinteticos de validacion...")
    val_frags = build_synthetic_jamming_fragments(config, args.n_val, seed=args.seed + 1)

    for frag_list in (train_frags, val_frags):
        for item in frag_list:
            item["signal"] = normalize_frag(item["signal"], mean_r, std_r, mean_i, std_i)

    train_path = os.path.join(data_path, f"train_dataset_step_{step}.pkl")
    val_path = os.path.join(data_path, f"val_dataset_step_{step}.pkl")

    merge_into_dataset(train_path, train_frags, "train")
    merge_into_dataset(val_path, val_frags, "val")


if __name__ == "__main__":
    main()
