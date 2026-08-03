#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import pickle
import numpy as np

from NATWORK.scripts.src.utils.config import load_config


def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)


def load_pkl_dataset(pkl_path: str):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, list) or (len(data) > 0 and not isinstance(data[0], dict)):
        raise ValueError(f"Formato inesperado en {pkl_path}. Esperaba lista de dicts.")
    return data


def collate_to_numpy(items):
    if len(items) == 0:
        return (np.zeros((0, 2, 0), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.array([], dtype=object),
                np.zeros((0,), dtype=np.int32))

    s0 = items[0]["signal"]
    if not isinstance(s0, np.ndarray) or s0.ndim != 2 or s0.shape[0] != 2:
        raise ValueError(f"Esperaba 'signal' con forma (2, fragN). Recibido {getattr(s0, 'shape', None)}.")

    fragN = s0.shape[1]
    N = len(items)

    signals = np.empty((N, 2, fragN), dtype=np.float32)
    labels  = np.empty((N,), dtype=np.int64)
    ids     = np.empty((N,), dtype=object)
    prbs    = np.empty((N,), dtype=np.int32)

    for i, it in enumerate(items):
        sig = it["signal"]
        if sig.shape != (2, fragN):
            raise ValueError(f"Fragmento {i} con forma incoherente: {sig.shape} != (2,{fragN})")
        signals[i] = sig.astype(np.float32, copy=False)
        labels[i]  = int(it["label"])
        ids[i]     = str(it["id"])
        prbs[i]    = int(it.get("prb", -1))

    return signals, labels, ids, prbs


def save_npz(out_path: str, signals, labels, ids, prbs, extra_meta=None):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(
        out_path,
        signals=signals,
        labels=labels,
        ids=ids,
        prbs=prbs,
        **(extra_meta or {})
    )
    print(f"✅ Guardado: {out_path}")
    print(f"   signals: {signals.shape}, dtype={signals.dtype}")
    print(f"   labels : {labels.shape}, dtype={labels.dtype}")
    print(f"   ids    : {ids.shape} (strings)")
    print(f"   prbs   : {prbs.shape}, dtype={prbs.dtype}")


def convert_single(in_pkl: str, out_npz: str):
    print(f"🔄 Convirtiendo {in_pkl} -> {out_npz}")
    data = load_pkl_dataset(in_pkl)
    signals, labels, ids, prbs = collate_to_numpy(data)
    meta = {
        "num_samples": np.array([signals.shape[0]], dtype=np.int64),
        "frag_len":    np.array([signals.shape[2] if signals.ndim == 3 else 0], dtype=np.int64),
        "channels":    np.array([2], dtype=np.int64),
        "format":      np.array(["(N,2,fragN) real/imag; labels int; ids str; prbs int"], dtype=object),
    }
    save_npz(out_npz, signals, labels, ids, prbs, extra_meta=meta)


def auto_from_config(cfg_path: str, split: str | None, override_step: int | None):
    cfg = load_config(cfg_path)
    step = float(cfg["step"] if override_step is None else override_step)

    data_dir = cfg["data_path"]
    data_dir = data_dir if os.path.isabs(data_dir) else project_path(data_dir)

    tasks = []
    if split in (None, "train"):
        tasks.append(("train",
                      os.path.join(data_dir, f"train_dataset_step_{step}.pkl"),
                      os.path.join(data_dir, f"train_dataset_step_{step}.npz")))
    if split in (None, "val"):
        tasks.append(("val",
                      os.path.join(data_dir, f"val_dataset_step_{step}.pkl"),
                      os.path.join(data_dir, f"val_dataset_step_{step}.npz")))

    for name, pkl_path, npz_path in tasks:
        if not os.path.exists(pkl_path):
            print(f"⚠️ No existe {pkl_path}, salto {name}.")
            continue
        convert_single(pkl_path, npz_path)


def main():
    ap = argparse.ArgumentParser(description="Convierte datasets .pkl a .npz usando config.yaml por defecto.")
    ap.add_argument("--config", "-c",
                    default="NATWORK/scripts/src/utils/config/config.yaml",
                    help="Ruta al config.yaml (por defecto: NATWORK/scripts/src/utils/config/config.yaml)")
    ap.add_argument("--split", choices=["train", "val"],
                    help="Convertir únicamente un split. Por defecto convierte ambos.")
    ap.add_argument("--step", type=int, help="Override del 'step' del YAML.")
    ap.add_argument("--input", "-i", help="Ruta .pkl (modo directo, anula --config).")
    ap.add_argument("--output", "-o", help="Ruta .npz (modo directo, anula --config).")
    args = ap.parse_args()

    if args.input and args.output:
        convert_single(args.input, args.output)
        return

    auto_from_config(args.config, args.split, args.step)


if __name__ == "__main__":
    main()
