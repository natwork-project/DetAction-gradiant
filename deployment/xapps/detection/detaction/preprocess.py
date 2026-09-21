"""Preprocesado: de IQ en tiempo a fragmentos de un PRB en frecuencia.

Portado literalmente de `prepare_dataset_from_mongo.py` e `infer_prb_jamming.py` del
repositorio de entrenamiento, sin las dependencias de MongoDB, scikit-learn ni
matplotlib que aquellos módulos arrastran. Solo numpy y scipy.

Cualquier desviación respecto al original cambia lo que ve el modelo, así que este
fichero no debe "mejorarse" sin volver a pasar la comprobación de paridad.
"""
from fractions import Fraction
from typing import Iterator, List, Optional, Tuple

import numpy as np
import scipy.fft as sfft
from scipy.signal import resample_poly

from .config import DetectorConfig, FragmentStats


_FFT_BATCH = 32          # ventanas por lote de FFT (~134 MB en complex64)


class NoSignalError(RuntimeError):
    """No hay nada en el canal que merezca analizarse.

    No es un fallo: es el resultado correcto cuando la celda esta en reposo. Se
    distingue de un error para que quien llame pueda publicar «sin senal» en vez
    de «detector caido», que son cosas distintas para el consumidor.
    """


def resample_to(x: np.ndarray, sr_in: float, sr_out: float) -> np.ndarray:
    """Remuestrea a sr_out. Devuelve la señal intacta si ya está a esa tasa."""
    if abs(float(sr_in) - float(sr_out)) < 1e-6:
        return x.astype(np.complex64, copy=False)
    frac = Fraction(sr_out / sr_in).limit_denominator()
    y = resample_poly(x.astype(np.complex64, copy=False),
                      up=frac.numerator, down=frac.denominator)
    y = y.astype(np.complex64, copy=False)
    if not np.isfinite(y).all():
        raise ValueError("La señal contiene valores no finitos tras el remuestreo.")
    return y


def stft_windows(x: np.ndarray, nfft: int, hop: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Ventanas temporales de Hann de longitud nfft, con salto hop."""
    w = np.hanning(nfft).astype(np.float32)
    i, L = 0, len(x)
    while i < L:
        seg = x[i:i + nfft]
        if len(seg) < nfft:
            seg = np.pad(seg, (0, nfft - len(seg)))
        yield seg.astype(np.complex64), w
        i += hop


def spectrum_from_window(seg: np.ndarray, w: np.ndarray, nfft: int) -> np.ndarray:
    """FFT compleja con continua centrada."""
    return np.fft.fftshift(np.fft.fft(seg * w, n=nfft))


def fragment_into_prbs(spec: np.ndarray, cfg: DetectorConfig) -> Tuple[np.ndarray, int]:
    """Corta el espectro en bloques de un PRB.

    Returns:
        (n_prb, 2, fragment_size) float32 — canales [real, imaginario]
        y el número de PRB.
    """
    bw_prb = 12.0 * cfg.scs_hz
    n_window = cfg.nfft // cfg.fragment_size

    if cfg.occupied_bw_hz and cfg.occupied_bw_hz > 0:
        n_prb = max(1, min(int(round(cfg.occupied_bw_hz / bw_prb)), n_window))
    else:
        n_prb = n_window

    total = n_prb * cfg.fragment_size
    if total > cfg.nfft:
        raise ValueError("La banda ocupada declarada excede el tamaño de la FFT.")
    start = (cfg.nfft - total) // 2
    spec_use = spec[start:start + total]

    ri = np.stack([spec_use.real, spec_use.imag], axis=0).astype(np.float32)
    frags = ri.reshape(2, n_prb, cfg.fragment_size).transpose(1, 0, 2)
    return np.ascontiguousarray(frags), n_prb


def channel_levels_db(spec: np.ndarray, cfg: DetectorConfig) -> Tuple[float, float]:
    """Devuelve (potencia en canal, margen sobre la banda de guarda), en dB.

    El margen es un cociente entre dos zonas del mismo espectro, asi que no depende
    de la ganancia del receptor — pero un jammer de banda ancha sube las dos zonas
    y lo desploma. La potencia absoluta no tiene ese problema, a cambio de necesitar
    una referencia calibrada. Se devuelven las dos y la puerta decide con ambas.
    """
    n = cfg.nfft
    df = cfg.sample_rate / n
    idx = np.abs((np.arange(n) - n // 2) * df)   # eje de frecuencias, centrado
    half_bw = (cfg.occupied_bw_hz or cfg.sample_rate) / 2.0

    inside = idx < half_bw
    outside = (idx > cfg.guard_lo_hz) & (idx < cfg.guard_hi_hz)

    p = (spec.real ** 2 + spec.imag ** 2)
    p_in = float(p[inside].mean())
    p_in_db = 10.0 * np.log10(max(p_in, 1e-30))

    if not outside.any() or p_in <= 0:
        return p_in_db, float("inf")             # sin guarda medible, no se descarta
    p_out = float(p[outside].mean())
    if p_out <= 0:
        return p_in_db, float("inf")
    return p_in_db, float(10.0 * np.log10(p_in / p_out))


def channel_margin_db(spec: np.ndarray, cfg: DetectorConfig) -> float:
    """Solo el margen, para quien no necesite el nivel absoluto."""
    return channel_levels_db(spec, cfg)[1]


def window_is_occupied(spec: np.ndarray, cfg: DetectorConfig) -> bool:
    """Puerta de senal presente: cociente canal/guarda O potencia absoluta."""
    p_in_db, margin = channel_levels_db(spec, cfg)
    if margin >= cfg.signal_margin_db:
        return True
    if cfg.noise_floor_db is not None:
        return p_in_db >= cfg.noise_floor_db + cfg.abs_margin_db
    return False


def iq_to_prb_windows(x: np.ndarray, cfg: DetectorConfig) -> np.ndarray:
    """Señal en tiempo -> (T, n_prb, 2, fragment_size).

    Se procesan **solo ventanas completas**. Con solape, las últimas posiciones de la
    STFT llevan relleno de ceros; su mediana de potencia es ínfima y la normalización
    por ventana las amplifica hasta dar probabilidad ~1 de jamming en todos sus PRB.
    Ese fallo llegó a producción una vez: 333 de 333 capturas puntuaron 1.000, las
    limpias incluidas.

    Por el mismo motivo se descartan las ventanas sin señal (mediana nula).
    """
    n_full = max(1, (len(x) - cfg.nfft) // cfg.hop + 1) if len(x) >= cfg.nfft else 1
    w = np.hanning(cfg.nfft).astype(np.float32)

    windows: List[np.ndarray] = []
    n_gated = 0

    # Las FFT se hacen por lotes: scipy paraleliza entre transformadas, y numpy
    # una a una solo usa un nucleo. Es la parte mas cara del preprocesado, asi que
    # el lote se limita para acotar la memoria (cada ventana son 4 MB en complex64).
    for start in range(0, n_full, _FFT_BATCH):
        stop = min(start + _FFT_BATCH, n_full)
        segs = np.empty((stop - start, cfg.nfft), dtype=np.complex64)
        for k, i in enumerate(range(start, stop)):
            seg = x[i * cfg.hop: i * cfg.hop + cfg.nfft]
            if len(seg) < cfg.nfft:
                seg = np.pad(seg, (0, cfg.nfft - len(seg)))
            segs[k] = seg
        specs = sfft.fftshift(sfft.fft(segs * w, axis=1, workers=-1), axes=1)

        for spec in specs:
            if cfg.require_signal and not window_is_occupied(spec, cfg):
                n_gated += 1
                continue

            prbs, _ = fragment_into_prbs(spec, cfg)

            if cfg.norm_window_relative:
                power = np.mean(np.sum(prbs ** 2, axis=1), axis=1)   # (n_prb,)
                med = float(np.median(power))
                if med <= 0 or not np.isfinite(med):
                    continue
                prbs = prbs / np.float32(np.sqrt(med))

            windows.append(prbs)

    total = len(windows) + n_gated
    frac = len(windows) / total if total else 0.0

    if cfg.require_signal and total and frac < cfg.min_valid_fraction:
        raise NoSignalError(
            f"Solo el {100*frac:.0f} % de las {total} ventanas tiene el canal ocupado "
            f"(minimo {100*cfg.min_valid_fraction:.0f} %). El canal esta vacio salvo "
            "rafagas sueltas: es una celda sin trafico, no una situacion que este "
            "modelo pueda interpretar."
        )

    if len(windows) < cfg.min_windows:
        if n_gated:
            raise NoSignalError(
                f"Solo {len(windows)} de {total} ventanas superan el margen de "
                f"{cfg.signal_margin_db:.0f} dB entre el canal y la banda de guarda, "
                f"y hacen falta {cfg.min_windows}. No hay senal 5G ni interferencia "
                "apreciable que analizar."
            )
        raise ValueError(
            f"Solo se obtuvieron {len(windows)} ventanas y hacen falta "
            f"{cfg.min_windows}. La senal tiene {len(x)} muestras; se necesitan al "
            f"menos {cfg.nfft + (cfg.min_windows - 1) * cfg.hop}."
        )
    return np.stack(windows, axis=0).astype(np.float32)


def apply_fragment_stats(prbs: np.ndarray, stats: FragmentStats) -> np.ndarray:
    """z-score por canal con la media y desviación del conjunto de entrenamiento."""
    out = prbs.copy()
    out[:, :, 0, :] = (out[:, :, 0, :] - stats.mean_r) / (stats.std_r + 1e-6)
    out[:, :, 1, :] = (out[:, :, 1, :] - stats.mean_i) / (stats.std_i + 1e-6)
    return out.astype(np.float32, copy=False)


def load_iq(path: str, datatype: str = "cf32") -> np.ndarray:
    """Lee un fichero de IQ crudo."""
    dt = {"cf32": np.complex64, "cf64": np.complex128, "int16": np.int16}
    if datatype not in dt:
        raise ValueError(f"Tipo no soportado: {datatype}. Use cf32, cf64 o int16.")
    raw = np.fromfile(path, dtype=dt[datatype])
    if datatype == "int16":
        raw = raw.astype(np.float32).view(np.complex64) if raw.size % 2 == 0 else raw
        raw = (raw[0::2] + 1j * raw[1::2]).astype(np.complex64) if raw.dtype != np.complex64 else raw
    return raw.astype(np.complex64, copy=False)
