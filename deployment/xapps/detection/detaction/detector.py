"""Detector de jamming por PRB.

Admite dos motores de inferencia:

  - ``torch``  — carga los pesos `.pth` directamente. Sirve para comprobar que el
    preprocesado portado reproduce los resultados del repositorio de entrenamiento.
  - ``onnx``   — carga el modelo exportado. Es el motor de despliegue: no requiere
    PyTorch.

Separarlos permite localizar un fallo de paridad: si `torch` reproduce los valores
de referencia y `onnx` no, el problema está en la exportación, no en el portado.
"""
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from .config import DetectorConfig, FragmentStats
from .preprocess import (apply_fragment_stats, iq_to_prb_windows, resample_to)

Backend = Literal["torch", "onnx"]


@dataclass
class DetectionResult:
    """Salida del detector para un bloque de señal."""
    vote_fraction: np.ndarray   # (n_prb,) fracción de ventanas que votan jamming
    mask: np.ndarray            # (n_prb,) bool — PRB declarados con jamming
    n_windows: int              # ventanas válidas analizadas
    per_window: Optional[np.ndarray] = None   # (T, n_prb) probabilidades crudas

    @property
    def jammed(self) -> bool:
        """Una captura se declara jammeada si al menos un PRB supera el umbral.

        El criterio de un solo PRB no es arbitrario: los jammers de tono ocupan
        exactamente uno, y exigir tres —razonable para jammers de banda ancha— los
        descartaba pese a detectarse con certeza total. Sobre las cinco capturas
        limpias de la validación, ningún PRB supera el umbral.
        """
        return bool(self.mask.any())

    @property
    def n_prb_jammed(self) -> int:
        return int(self.mask.sum())

    def band_edges(self):
        """Primer y último PRB marcado, o None si no hay ninguno."""
        idx = np.flatnonzero(self.mask)
        return (int(idx[0]), int(idx[-1])) if idx.size else None


class JammingDetector:
    def __init__(self,
                 model_path: str,
                 cfg: Optional[DetectorConfig] = None,
                 stats: Optional[FragmentStats] = None,
                 backend: Backend = "onnx",
                 device: str = "cpu",
                 batch_size: int = 1024):
        self.cfg = cfg or DetectorConfig()
        self.cfg.validate()
        self.backend = backend
        self.batch_size = int(batch_size)

        if self.cfg.norm_fragments and stats is None:
            raise ValueError(
                "La configuración tiene norm_fragments activo, así que hacen falta las "
                "estadísticas de entrenamiento (mean_var_step_1.0.json). Sin ellas el "
                "modelo recibe fragmentos en otra escala y los resultados no son válidos."
            )
        self.stats = stats

        if backend == "torch":
            import torch
            from .model import JammingCNN, load_weights
            self._torch = torch
            self._device = torch.device(device)
            self._model = load_weights(JammingCNN(self.cfg), model_path, device).to(self._device)
        elif backend == "onnx":
            import onnxruntime as ort
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if device.startswith("cuda") else ["CPUExecutionProvider"])
            self._sess = ort.InferenceSession(model_path, providers=providers)
            self._in_name = self._sess.get_inputs()[0].name
        else:
            raise ValueError(f"Motor desconocido: {backend}. Use 'torch' u 'onnx'.")

    # ------------------------------------------------------------------ público

    def run(self, iq: np.ndarray, sample_rate_hz: float,
            keep_per_window: bool = False) -> DetectionResult:
        """IQ en tiempo -> decisión por PRB."""
        x = resample_to(iq, sample_rate_hz, self.cfg.sample_rate)
        prbs = iq_to_prb_windows(x, self.cfg)          # (T, n_prb, 2, N)
        if self.cfg.norm_fragments:
            prbs = apply_fragment_stats(prbs, self.stats)

        probs = self._forward(prbs)                    # (T, n_prb)
        votes = (probs >= self.cfg.fragment_threshold).sum(axis=0) / probs.shape[0]
        votes = votes.astype(np.float32)
        return DetectionResult(
            vote_fraction=votes,
            mask=votes >= self.cfg.vote_threshold,
            n_windows=int(probs.shape[0]),
            per_window=probs if keep_per_window else None,
        )

    # ----------------------------------------------------------------- interno

    def _forward(self, prbs: np.ndarray) -> np.ndarray:
        T, n_prb, C, N = prbs.shape
        flat = prbs.reshape(T * n_prb, 1, C, N)        # (B, 1, 2, N)
        out = np.empty(flat.shape[0], dtype=np.float32)

        for i in range(0, flat.shape[0], self.batch_size):
            chunk = np.ascontiguousarray(flat[i:i + self.batch_size], dtype=np.float32)
            logits = self._logits(chunk)
            out[i:i + chunk.shape[0]] = _softmax_positive(logits)
        return out.reshape(T, n_prb)

    def _logits(self, chunk: np.ndarray) -> np.ndarray:
        if self.backend == "torch":
            with self._torch.no_grad():
                t = self._torch.from_numpy(chunk).to(self._device)
                return self._model(t).cpu().numpy()
        return self._sess.run(None, {self._in_name: chunk})[0]


def _softmax_positive(logits: np.ndarray) -> np.ndarray:
    """Probabilidad de la clase 'jamming' (índice 1), en float64 para estabilidad."""
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e[:, 1] / e.sum(axis=1)).astype(np.float32)
