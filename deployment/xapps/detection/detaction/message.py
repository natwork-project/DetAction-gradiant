"""Mensaje que publica la xApp de detección.

Lleva tres capas, y la separación es deliberada:

  - **la acción**: qué debería hacer el consumidor. Hoy, traspaso sí o no.
  - **el resumen**: dónde está la interferencia y con qué severidad.
  - **la evidencia**: las fracciones de voto por PRB, en crudo.

Publicar la evidencia además del veredicto permite que el consumidor aplique su
propia política —más o menos agresiva que la nuestra— sin volver a pasar el modelo.
Y publicar la acción por separado evita que cada consumidor tenga que reimplementar
el criterio de decisión.
"""
from dataclasses import dataclass, asdict
from typing import List, Optional
import json
import time

from .config import DetectorConfig
from .detector import DetectionResult

# Estados posibles. Se publica SIEMPRE uno de ellos, incluso cuando no pasa nada:
# si solo se emitiera al detectar, el consumidor no podria distinguir "no hay
# jamming" de "el detector se ha caido".
STATUS_OK = "ok"                # analizado, con o sin jamming
STATUS_NO_SIGNAL = "no_signal"  # canal vacio, no hay nada que interpretar
STATUS_ERROR = "error"          # fallo real del detector


@dataclass
class Detection:
    """Lo que se publica en cada ciclo de decisión."""
    # --- acción ---
    status: str
    handover: bool

    # --- resumen ---
    jammed: bool
    n_prb_jammed: int
    prb_first: Optional[int]
    prb_last: Optional[int]
    center_freq_hz: Optional[float]      # centro del bloque afectado, absoluto
    bandwidth_hz: Optional[float]
    severity: float                      # 0..1, el pico de la fracción de votos

    # --- evidencia ---
    vote_fraction: List[float]
    prb_mask: List[bool]

    # --- contexto ---
    timestamp: float
    n_windows: int
    seconds_analysed: float
    sample_rate_hz: float
    tuner_freq_hz: Optional[float]
    vote_threshold: float
    model_run: str
    detail: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    def summary(self) -> str:
        """Una línea legible, para registro."""
        if self.status != STATUS_OK:
            return f"[{self.status}] {self.detail}"
        if not self.jammed:
            return f"sin jamming ({self.n_windows} ventanas)"
        mhz = (self.bandwidth_hz or 0) / 1e6
        return (f"JAMMING en PRB {self.prb_first}-{self.prb_last} "
                f"({mhz:.1f} MHz), severidad {self.severity:.2f}"
                f"{' -> traspaso' if self.handover else ''}")


def build(result: DetectionResult, cfg: DetectorConfig, *,
          model_run: str, tuner_freq_hz: Optional[float] = None,
          handover: Optional[bool] = None) -> Detection:
    """Construye el mensaje a partir de un resultado del detector."""
    edges = result.band_edges()
    lo, hi = edges if edges else (None, None)

    center = bw = None
    if edges is not None:
        prb_w = 12.0 * cfg.scs_hz
        n = cfg.n_prb()
        # Desplazamiento del centro del bloque respecto al centro del canal
        offset = ((lo + hi) / 2.0 - (n - 1) / 2.0) * prb_w
        center = (tuner_freq_hz + offset) if tuner_freq_hz is not None else offset
        bw = (hi - lo + 1) * prb_w

    return Detection(
        status=STATUS_OK,
        # Politica por defecto: traspasar si hay jamming. Se deja explicito y
        # separado del veredicto para poder endurecerlo (exigir un ancho minimo,
        # o varios ciclos seguidos) sin tocar el detector.
        handover=bool(result.jammed) if handover is None else bool(handover),
        jammed=bool(result.jammed),
        n_prb_jammed=result.n_prb_jammed,
        prb_first=lo, prb_last=hi,
        center_freq_hz=center, bandwidth_hz=bw,
        severity=float(result.vote_fraction.max()),
        vote_fraction=[round(float(v), 4) for v in result.vote_fraction],
        prb_mask=[bool(m) for m in result.mask],
        timestamp=time.time(),
        n_windows=result.n_windows,
        seconds_analysed=round(result.n_windows * cfg.hop / cfg.sample_rate, 3),
        sample_rate_hz=cfg.sample_rate,
        tuner_freq_hz=tuner_freq_hz,
        vote_threshold=cfg.vote_threshold,
        model_run=model_run,
    )


def build_no_signal(cfg: DetectorConfig, *, model_run: str, detail: str,
                    tuner_freq_hz: Optional[float] = None) -> Detection:
    """Mensaje para cuando el canal está vacío. No es un error."""
    return Detection(
        status=STATUS_NO_SIGNAL, handover=False, jammed=False, n_prb_jammed=0,
        prb_first=None, prb_last=None, center_freq_hz=None, bandwidth_hz=None,
        severity=0.0, vote_fraction=[], prb_mask=[],
        timestamp=time.time(), n_windows=0, seconds_analysed=0.0,
        sample_rate_hz=cfg.sample_rate, tuner_freq_hz=tuner_freq_hz,
        vote_threshold=cfg.vote_threshold, model_run=model_run, detail=detail,
    )


def build_error(cfg: DetectorConfig, *, model_run: str, detail: str) -> Detection:
    """Mensaje para un fallo real, que el consumidor debe poder distinguir."""
    return Detection(
        status=STATUS_ERROR, handover=False, jammed=False, n_prb_jammed=0,
        prb_first=None, prb_last=None, center_freq_hz=None, bandwidth_hz=None,
        severity=0.0, vote_fraction=[], prb_mask=[],
        timestamp=time.time(), n_windows=0, seconds_analysed=0.0,
        sample_rate_hz=cfg.sample_rate, tuner_freq_hz=None,
        vote_threshold=cfg.vote_threshold, model_run=model_run, detail=detail,
    )
