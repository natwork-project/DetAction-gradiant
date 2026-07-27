# -*- coding: utf-8 -*-
"""
infer_prb_jamming.py — Orquestador de inferencia por PRB (jamming vs no jamming)

Flujo:
- Cargar config/modelo/umbral/μσ
- Preprocesar IQ (resample → STFT → PRBs)
- Normalizar PRBs (si procede)
- Inferir probabilidades de jamming
- Agregar en tiempo → vector 1D booleano por PRB
"""

import os
import json
import argparse
from typing import Tuple, Optional, Literal
from datetime import datetime

import numpy as np
import torch

from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.models.cnn_2d_fft import CNN_4l_stride_2d_fft_finetuning
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import resample_full_signal, stft_windows, spectrum_from_window, prb_fragmenter_exact



def project_path(relative: str) -> str:
    """Devuelve ruta absoluta basada en PROJECT_ROOT o '.'."""
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

class PRBInferencer:
    """
    Orquestador de inferencia por PRB.

    Uso típico:
        infer = PRBInferencer(config_path, model_ckpt=..., stats_json_path=..., threshold=...)
        mask, probs = infer.infer_array(iq_complex, sample_rate_hz)
        # mask: (N_prb,) bool — True=jamming
        # probs: (N_prb,) float — probabilidad media temporal de jamming
    """

    def __init__(
        self,
        config_path: str,
        model_ckpt: str,
        stats_json_path: Optional[str] = None,
        threshold: Optional[float] = None,
        device: Optional[str] = None,
        aggregate: Literal["mean", "max", "kofn"] = "max",
        kofn_k: int = 1,
        use_amp: bool = True,
        occupied_bw_hz: Optional[float] = None,
    ):
        # --- Config general ---
        self.config = load_config(config_path)
        self.device = torch.device(device or self.config.get("device", "cpu"))
        self.aggregate = aggregate
        self.kofn_k = int(kofn_k)
        self.use_amp = bool(use_amp)

        # --- Parámetros preprocesado ---
        self.fs = float(self.config["sample_rate"])
        self.nfft = int(self.config["nfft"])
        self.hop = int(self.config["hop"])
        self.scs_hz = float(self.config["scs_hz"])
        self.fragN = int(self.config["fragment_size"])
        self.step = float(self.config.get("step", 1.0))
        self.norm_fragments = bool(self.config.get("norm_fragments", False))
        # Normalización por ventana: cada fragmento se divide por la raíz de la potencia
        # mediana por PRB de su ventana STFT. DEBE coincidir con cómo se generó el dataset
        # de entrenamiento (misma clave en la config): el modelo de config_lab_synth se
        # entrena con potencias relativas a la ventana, y sin esta normalización en
        # inferencia vería escalas que nunca vio al entrenar.
        self.norm_window = bool(self.config.get("norm_window_relative", False))
        if self.norm_window:
            print("[NORM] Normalización por ventana activa (norm_window_relative=true)")

        # Comprobación bins/PRB = fragment_size
        df = self.fs / self.nfft
        bw_prb = 12.0 * self.scs_hz
        bins_per_prb = bw_prb / df
        if abs(bins_per_prb - self.fragN) > 1e-3:
            raise ValueError(
                f"[CONFIG] bins/PRB={bins_per_prb:.6f} != fragment_size={self.fragN}. "
                f"Ajusta fs/nfft/scs_hz."
            )

        # --- Banda ocupada por la señal ---
        # Sin esto se clasifica la ventana STFT completa (fs entero), incluida la banda
        # de guarda que no contiene señal: a fs=34.56 MHz con una captura de 20 MHz eso
        # son 81 de 192 PRB (42%) de puro ruido, que luego contaminan la agregación.
        # Si se declara, se recorta centrado a un nº entero de PRB.
        if occupied_bw_hz is None:
            occupied_bw_hz = self.config.get("occupied_bw_hz")
        self.occupied_bw_hz = float(occupied_bw_hz) if occupied_bw_hz else None

        n_prb_window = self.nfft // self.fragN
        if self.occupied_bw_hz:
            n_prb_use = max(1, min(int(round(self.occupied_bw_hz / bw_prb)), n_prb_window))
            # Se fuerza a múltiplo exacto de PRB, igual que prb_fragmenter_exact
            self.occupied_bw_hz = n_prb_use * bw_prb
            print(
                f"[BW] Banda ocupada declarada: {self.occupied_bw_hz/1e6:.3f} MHz "
                f"-> {n_prb_use}/{n_prb_window} PRB analizados "
                f"({100.0*n_prb_use/n_prb_window:.0f}% de la ventana)"
            )
        else:
            print(
                f"[BW] Sin banda ocupada declarada: se analiza la ventana completa "
                f"({n_prb_window} PRB, {self.fs/1e6:.3f} MHz). Si la captura ocupa menos, "
                f"pasa --occupied-bw-hz para no clasificar banda vacía."
            )

        # --- Modelo ---
        self.model = CNN_4l_stride_2d_fft_finetuning(
            input_samples=self.fragN,
            n_classes=self.config["n_classes"],
            params=self.config["model_params"],
            is_complex=self.config.get("is_complex", True),
            use_conv_head=self.config["use_conv_head"],
        ).to(self.device)
        state = torch.load(model_ckpt, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()

        # --- Umbral ---
        if threshold is not None:
            self.threshold = float(threshold)
        else:
            # Fallback: usa el de config si no cargamos desde MLflow en este script de alto nivel
            self.threshold = float(self.config.get("threshold", 0.5))

        # --- Estadísticas para normalizar fragmentos (μ/σ) ---
        if self.norm_fragments:
            # Ruta por defecto si no se pasa explícito
            if stats_json_path is None:
                step = self.config.get("step")
                results_path = project_path(self.config["results_path"])
                stats_json_path = os.path.join(results_path, f"mean_var_step_{step}.json")

            with open(stats_json_path, "r") as f:
                stats = json.load(f)
            self.mu_r = float(stats["mean_r"])
            self.std_r = float(stats["std_r"])
            self.mu_i = float(stats["mean_i"])
            self.std_i = float(stats["std_i"])
        else:
            self.mu_r = self.std_r = self.mu_i = self.std_i = 0.0  # no se usan

    # ------------------------- API pública -------------------------

    def infer_array(
        self, iq_time: np.ndarray, sample_rate_hz: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inferencia principal.

        Args:
            iq_time: señal compleja en tiempo (np.complex64 o compatible), shape (L,)
            sample_rate_hz: fs real de la captura

        Returns:
            mask_prb: (N_prb,) bool — True = jamming detectado por PRB (tras agregación temporal)
            probs_prb: (N_prb,) float — probabilidad agregada de clase jamming por PRB
        """
        # 1) Resampleo si es necesario
        x = self._resample_if_needed(iq_time, sample_rate_hz)

        # 2) STFT + fragmentación PRB por ventana (T, N_prb, 2, fragN)
        prb_tensor = self._preprocess_to_prbs(x)

        # 3) Normalización de fragmentos (μ/σ) si procede
        if self.norm_fragments:
            prb_tensor = self._normalize_prbs(prb_tensor)

        # 4) Forward por batches → probs (T, N_prb)
        probs_tn = self._forward_probs(prb_tensor)  # float32 en [0,1]

        # 5) Agregación temporal → (N_prb,)
        probs_prb = self._aggregate_over_time(probs_tn)

        # 6) Umbral → máscara booleana
        mask_prb = (probs_prb >= self.threshold)

        return mask_prb.astype(bool), probs_prb.astype(np.float32)

    # --------------------- Helpers de orquestación ---------------------

    def _resample_if_needed(self, iq_time: np.ndarray, sr_in: float) -> np.ndarray:
        """Resamplea a self.fs si sr_in != self.fs, conservando tipo complex64."""
        sr_in = float(sr_in)
        if abs(sr_in - self.fs) < 1e-6:
            x = iq_time.astype(np.complex64, copy=False)
        else:
            x = resample_full_signal(iq_time.astype(np.complex64, copy=False), sr_in, self.fs)
            x = x.astype(np.complex64, copy=False)
        if not np.isfinite(x).all():
            raise ValueError("Señal con valores no finitos tras resampleo.")
        return x

    def _preprocess_to_prbs(self, x: np.ndarray) -> np.ndarray:
        """
        Convierte la señal en tiempo a bloques PRB por ventana STFT.

        Returns:
            prbs: np.ndarray con shape (T, N_prb, 2, fragN) y dtype float32
                (canales: [real, imag] en frecuencia)
        """
        fs   = self.fs
        nfft = self.nfft
        hop  = self.hop
        scs  = self.scs_hz
        fragN = self.fragN

        # Recorremos ventanas STFT
        prbs_per_window = []
        T = 0

        # Recorte a la banda realmente ocupada (None = ventana completa, ver __init__)
        bw_hz = self.occupied_bw_hz

        # Solo ventanas COMPLETAS, igual que el generador del dataset: con solape
        # (hop < nfft) las últimas posiciones de la STFT van rellenas de ceros. Su
        # potencia mediana es ínfima y la normalización por ventana la amplifica hasta
        # producir prob ~1 de jamming en todos sus PRBs; con agregación "max" eso
        # contamina la captura entera (etapa E: 333/333 capturas a score 1.000,
        # limpias incluidas).
        n_full = max(1, (len(x) - nfft) // hop + 1) if len(x) >= nfft else 1

        for w_idx, (seg, w) in enumerate(stft_windows(x, nfft=nfft, hop=hop)):
            if w_idx >= n_full:
                break
            spec = spectrum_from_window(seg, w, nfft)
            frags, n_prb = prb_fragmenter_exact(
                spec_complex=spec,
                fs=fs,
                scs_hz=scs,
                nfft=nfft,
                fragment_size=fragN,
                bw_hz=bw_hz
            )
            # frags: lista de longitud N_prb con arrays (2, fragN)
            if not frags:
                continue

            # apilar -> (N_prb, 2, fragN)
            window_prbs = np.stack(frags, axis=0).astype(np.float32)

            # Igual que el generador del dataset sintético: potencia relativa a la
            # mediana de la ventana (robusta al jammer, que ocupa una minoría de PRBs).
            # Una ventana sin señal (mediana ~0: silencio, hueco de captura) se DESCARTA:
            # normalizarla amplificaría ruido puro hasta un falso positivo seguro, y no
            # hay nada que clasificar en ella.
            if self.norm_window:
                p_prb = np.mean(np.sum(window_prbs ** 2, axis=1), axis=1)  # (N_prb,)
                med = float(np.median(p_prb))
                if med <= 0 or not np.isfinite(med):
                    continue
                window_prbs = window_prbs / np.float32(np.sqrt(med))

            prbs_per_window.append(window_prbs)
            T += 1

        if T == 0:
            raise ValueError("La STFT no generó ninguna ventana válida (¿señal demasiado corta?).")

        # Apilamos en eje temporal -> (T, N_prb, 2, fragN)
        prbs = np.stack(prbs_per_window, axis=0).astype(np.float32)
        return prbs

    def _normalize_prbs(self, prbs: np.ndarray) -> np.ndarray:
        """
        Aplica z-score por canal (real/imag) a cada PRB con μ/σ de entrenamiento.

        Args:
            prbs: (T, N_prb, 2, fragN), float32

        Returns:
            prbs_norm: mismo shape y dtype
        """
        # prbs[..., 0, :] = canal real, prbs[..., 1, :] = canal imag
        prbs_norm = prbs.copy()

        # Real
        prbs_norm[:, :, 0, :] = (prbs_norm[:, :, 0, :] - self.mu_r) / (self.std_r + 1e-6)
        # Imag
        prbs_norm[:, :, 1, :] = (prbs_norm[:, :, 1, :] - self.mu_i) / (self.std_i + 1e-6)

        return prbs_norm.astype(np.float32, copy=False)

    @torch.no_grad()
    def _forward_probs(self, prbs: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """
        Infiere prob de clase 'jamming' por PRB y ventana.

        Args:
            prbs: np.ndarray (T, N_prb, 2, fragN), float32

        Returns:
            probs: np.ndarray (T, N_prb), float32 en [0,1]
        """
        # prbs: (T, Np, 2, N)
        T, Np, C, N = prbs.shape  # C=2
        flat = prbs.reshape(T * Np, C, N)                       # (B, 2, N)

        # === LAYOUT A (el de entrenamiento): (B, 1, 2, N) ===
        batch_np_all = np.expand_dims(flat, axis=1)             # (B, 1, 2, N)
        B = batch_np_all.shape[0]

        probs_out = np.empty((B,), dtype=np.float32)

        i = 0
        while i < B:
            j = min(i + batch_size, B)
            chunk = np.ascontiguousarray(batch_np_all[i:j], dtype=np.float32)  # (b,1,2,N)
            batch = torch.from_numpy(chunk).to(self.device)

            if self.use_amp and self.device.type == "cuda":
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    logits = self.model(batch)
                    probs = torch.softmax(logits, dim=1)[:, 1]
            else:
                logits = self.model(batch)
                probs = torch.softmax(logits, dim=1)[:, 1]

            probs_out[i:j] = probs.detach().float().cpu().numpy()
            i = j


        # (T, N_prb)
        return probs_out.reshape(T, Np)

    def _aggregate_over_time(self, probs_tn: np.ndarray) -> np.ndarray:
        """
        Agrega las probabilidades por PRB a lo largo del tiempo → vector 1D.

        Estrategias:
            - mean: media temporal
            - max: máximo temporal
            - kofn: jamming si aparece en ≥k ventanas (devuelve 0/1; luego lo umbralizamos igualmente)

        Returns:
            probs_1d: (N_prb,) float32
        """
        if self.aggregate == "mean":
            return probs_tn.mean(axis=0).astype(np.float32)
        elif self.aggregate == "max":
            return probs_tn.max(axis=0).astype(np.float32)
        elif self.aggregate == "kofn":
            k = max(1, int(self.kofn_k))
            votes = (probs_tn >= self.threshold).sum(axis=0)
            # Devuelve fracción de ventanas “positivas” como probabilidad agregada
            return (votes / probs_tn.shape[0]).astype(np.float32)
        else:
            raise ValueError(f"Estrategia de agregación no soportada: {self.aggregate}")


# --------------------------- CLI (opcional) ---------------------------

def _load_iq_file(path: str, datatype: str) -> np.ndarray:
    """
    Carga un archivo de IQ sin cabecera:
        - cf32/le: complejo64 intercalado (numpy complex64)
        - cf64/le: complejo128 → cast a complex64
        - int16:   IQ intercalado I,Q,I,Q,... → complex64
    """
    dt = datatype.lower()
    if dt in ["cf32", "cf32_le", "cf32le"]:
        return np.fromfile(path, dtype=np.complex64).astype(np.complex64)
    elif dt in ["cf64", "cf64_le", "cf64le"]:
        return np.fromfile(path, dtype=np.complex128).astype(np.complex64)
    elif dt in ["int16", "i16"]:
        raw = np.fromfile(path, dtype=np.int16)
        return (raw[::2] + 1j * raw[1::2]).astype(np.complex64)
    else:
        raise ValueError(f"datatype no soportado: {datatype}")


def main():
    parser = argparse.ArgumentParser(description="Inferencia PRB jamming vs no jamming")
    parser.add_argument("--config", required=True, help="Ruta a config.yaml")
    parser.add_argument("--ckpt", required=True, help="Ruta al checkpoint del modelo (.pth)")
    parser.add_argument("--stats-json", default=None, help="Ruta a mean_var_step_*.json (si norm_fragments=true)")
    parser.add_argument("--threshold", type=float, default=None, help="Umbral de decisión (si no, usa config.threshold)")
    parser.add_argument("--aggregate", choices=["mean", "max", "kofn"], default="max", help="Estrategia de agregación temporal")
    parser.add_argument("--kofn-k", type=int, default=1, help="K para estrategia kofn")
    parser.add_argument("--device", default=None, help="cpu/cuda (por defecto usa config.device)")
    parser.add_argument("--out-dir", default=None, help="Carpeta de salida para mask/probs/metadata")
    parser.add_argument("--tag", default=None, help="Sufijo opcional para nombrar ficheros de salida")
    # Entrada IQ
    parser.add_argument("--iq-path", required=True, help="Archivo de IQ (binario crudo)")
    parser.add_argument("--datatype", required=True, help="cf32|cf64|int16")
    parser.add_argument("--sr", type=float, required=True, help="Sample rate REAL de la captura (Hz)")
    parser.add_argument("--occupied-bw-hz", type=float, default=None,
                        help="Ancho de banda realmente ocupado por la señal (Hz). Recorta centrado "
                             "a un nº entero de PRB para no clasificar banda de guarda vacía. "
                             "Ej: 20e6 para una celda de 20 MHz. Si no, usa config.occupied_bw_hz")
    args = parser.parse_args()

    infer = PRBInferencer(
        config_path=project_path(args.config),
        model_ckpt=project_path(args.ckpt),
        stats_json_path=(project_path(args.stats_json) if args.stats_json else None),
        threshold=args.threshold,
        device=args.device,
        aggregate=args.aggregate,
        kofn_k=args.kofn_k,
        use_amp=False,
        occupied_bw_hz=args.occupied_bw_hz,
    )

    iq = _load_iq_file(project_path(args.iq_path), args.datatype)
    mask, probs = infer.infer_array(iq, args.sr)

    # Imprime salida resumida
    print("\n=== RESULTADO ===")
    print(f"Nº de PRBs: {mask.shape[0]}")
    print(f"% PRBs jamming: {100.0 * mask.mean():.2f}%")
    rows_all = [(int(i), int(mask[i]), float(probs[i])) for i in range(mask.shape[0])]
    print("PRB\tJAM\tPROB")
    for prb, flg, p in rows_all:
        print(f"{prb}\t{flg}\t{p:.4f}")
    
    # Validaciones mínimas
    assert mask.shape == probs.shape, "mask y probs deben tener la misma forma"
    assert mask.ndim == 1, "mask/probs deben ser 1D (por PRB)"

    # Tipos para guardado
    mask_uint8 = mask.astype(np.uint8, copy=False)     # 0/1 robusto cross-lang
    probs_f32  = probs.astype(np.float32, copy=False)  # para schedulers "blandos" 
    P = mask_uint8.shape[0]

    # Resolver carpeta de salida
    if args.out_dir is not None:
        out_dir = project_path(args.out_dir)
    else:
        # Por defecto: usar results_path de la config si existe; si no, ./INFER_YYYYmmdd_HHMMSS
        default_base = infer.config.get("results_path", ".")
        default_base = project_path(default_base)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(default_base, f"INFER_{ts}")
    ensure_dir(out_dir)

    # Construir nombres de archivo (con tag opcional)
    tag = f"_{args.tag}" if args.tag else ""
    mask_path = os.path.join(out_dir, f"mask{tag}.npy")
    probs_path = os.path.join(out_dir, f"probs{tag}.npy")
    meta_path = os.path.join(out_dir,  f"metadata{tag}.json")
    csv_path  = os.path.join(out_dir,  f"results_prb{tag}.csv")  # opcional, humano

    # Guardar arrays binarios (recomendado para el scheduler)
    np.save(mask_path, mask_uint8)
    np.save(probs_path, probs_f32)

    # Guardar metadatos mínimos para el scheduler/validación
    metadata = {
        "version": "1.0",
        "num_prbs": int(P),
        "aggregate": infer.aggregate,
        "kofn_k": int(infer.kofn_k),
        "threshold": float(infer.threshold),
        "arrays": {
            "mask_path": mask_path,
            "probs_path": probs_path,
        },
        # Información técnica útil (no obligatoria para el scheduler simple)
        "grid": {
            "fs": float(infer.fs),
            "nfft": int(infer.nfft),
            "scs_hz": float(infer.scs_hz),
            "fragment_size": int(infer.fragN),
            "prb_indexing": "low_to_high"  # convención (PRB 0 = extremo frecuencia baja)
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    # CSV con cabecera fija
    try:
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("prb,jam,prob\n")
            for i in range(P):
                f.write(f"{i},{int(mask_uint8[i])},{probs_f32[i]:.6f}\n")
        print(f"\nArchivos guardados en: {out_dir}")
        print(f"- mask: {mask_path}")
        print(f"- probs: {probs_path}")
        print(f"- metadata: {meta_path}")
        print(f"- csv: {csv_path}")
    except Exception as e:
        print(f"[WARN] No se pudo escribir CSV: {e}")



if __name__ == "__main__":
    main()
