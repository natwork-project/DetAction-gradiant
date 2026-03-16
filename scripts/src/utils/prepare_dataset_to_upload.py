import os
import pickle
import random
from datetime import datetime, timezone

import torch
import numpy as np

from NATWORK.scripts.src.utils.config import load_config

def load_pkl(pkl_path: str):
    with open(pkl_path, "rb") as f:
        return pickle.load(f)

def make_audit_pt(
    train_pkl: str,
    val_pkl: str,
    out_pt: str,
    config: dict,
    per_class: int = 50,
    seed: int = 1234,
    include_ids: bool = False,
):
    random.seed(seed)

    train = load_pkl(train_pkl)
    val = load_pkl(val_pkl)

    # Mezcla ambos para muestrear “un poco de todo”
    data = train + val

    # Agrupa por label
    by_label = {}
    for item in data:
        lab = int(item["label"])
        by_label.setdefault(lab, []).append(item)

    # Sample equilibrado por clase (hasta per_class por label)
    selected = []
    for lab, items in by_label.items():
        n = min(per_class, len(items))
        selected.extend(random.sample(items, n))

    random.shuffle(selected)

    # Construye tensores apilados: [K, 1, 2, N]
    signals = []
    labels = []
    ids = []
    prbs = []

    for item in selected:
        sig = item["signal"]  # np (2, N)
        if not isinstance(sig, np.ndarray):
            sig = np.asarray(sig)
        # fuerza float32 por si acaso
        sig = sig.astype(np.float32, copy=False)

        sig_t = torch.from_numpy(sig).unsqueeze(0)  # (1, 2, N)
        signals.append(sig_t)

        labels.append(int(item["label"]))
        if include_ids:
            ids.append(str(item.get("id", "")))
            prbs.append(int(item.get("prb", -1)))

    X = torch.stack(signals, dim=0)               # (K, 1, 2, N)
    y = torch.tensor(labels, dtype=torch.long)    # (K,)

    payload = {
        "format_version": "1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "classes": {0: "5G", 1: "jamming"},
        "signals": X,
        "labels": y,
        "source": {
            "origin": "prepared_from_mongo_fft_prb_fragments",
            "step": float(config.get("step", 1.0)),
            "fragment_size": int(config["fragment_size"]),
            "nfft": int(config["nfft"]),
            "hop": int(config["hop"]),
            "sample_rate": float(config["sample_rate"]),
            "scs_hz": float(config["scs_hz"]),
            "norm_signal": bool(config.get("norm_signal", False)),
            "norm_fragments": bool(config.get("norm_fragments", False)),
        },
        "intended_use": "Dataset Sample; insufficient for reproducing results.",
    }

    if include_ids:
        payload["example_index"] = {"ids": ids, "prb": prbs}

    os.makedirs(os.path.dirname(out_pt) or ".", exist_ok=True)
    torch.save(payload, out_pt)

    # Sanity check
    print(f"✅ Saved: {out_pt}")
    print(f"   signals: {tuple(X.shape)} dtype={X.dtype}")
    print(f"   labels : {tuple(y.shape)} dtype={y.dtype} unique={sorted(set(labels))}")
    for lab, items in by_label.items():
        print(f"   available label {lab}: {len(items)} | sampled: {sum(1 for v in labels if v==lab)}")


if __name__ == "__main__":
    config = load_config("NATWORK/scripts/src/utils/config/config.yaml")
    step = config["step"]
    data_path = os.path.join(os.environ.get("PROJECT_ROOT", "."), config["data_path"])

    train_pkl = os.path.join(data_path, f"train_dataset_step_{step}.pkl")
    val_pkl   = os.path.join(data_path, f"val_dataset_step_{step}.pkl")
    out_pt    = os.path.join(data_path, f"audit_sample_dataset_step_{step}.pt")

    make_audit_pt(
        train_pkl=train_pkl,
        val_pkl=val_pkl,
        out_pt=out_pt,
        config=config,
        per_class=5000,       # 50 de 5G + 50 de jamming => 100 total
        seed=1234,
        include_ids=False,  # más privado
    )