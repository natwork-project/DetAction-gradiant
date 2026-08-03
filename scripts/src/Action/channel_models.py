# -*- coding: utf-8 -*-
"""
channel_models.py
-----------------------------------------
Convierte geometría (gNB + UEs) en SNR por UE y PRB:
- Pérdidas de propagación: Friis o 3GPP TR 38.901 UMi LOS
- Shadowing log-normal con correlación espacial (campo gaussiano 2D)
- Reparto uniforme de potencia por PRB
- Ruido térmico por PRB con figura de ruido Rx
- Jitter por PRB (pequeña variación en frecuencia)

La salida es una matriz SNR en dB con shape (num_users, num_prbs).

Decisiones de modelado (iniciales y simples):
- Path loss y shadowing son constantes en frecuencia (por UE).
- La selectividad en frecuencia se emula con un jitter gaussiano por PRB (std pequeño).
- Potencia Tx total se reparte a partes iguales entre PRBs.

Más adelante, si lo deseas, puedes:
- Sustituir el jitter por un modelo de fading OFDM coherente en frecuencia.
- Añadir NLOS, subtrayectos, o un modelo TDL 3GPP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

import numpy as np


# ==========================
# ======  Config Data  =====
# ==========================

PathlossName = Literal["friis", "umi_los"]
FadingKind = Literal["none", "rician_flat", "tdl"]

@dataclass(frozen=True)
class ChannelConfig:
    """
    Parámetros físicos y de modelado del canal.

    Valores por defecto razonables para n78 (≈3.5 GHz) y simulación simple.
    """
    # Frecuencia portadora (n78 ~ 3.5 GHz)
    carrier_fc_hz: float = 3.5e9

    # Ancho de banda de un PRB (OFDM). Debe coincidir con el del simulador.
    # 12 subportadoras * 15 kHz = 180 kHz (LTE/NR SCS=15kHz)
    prb_bandwidth_hz: float = 180e3

    # Potencia total Tx (toda la banda, dBm). Se reparte uniforme entre PRBs.
    tx_power_dbm: float = 0  # 1 mW

    # Figura de ruido del receptor (dB)
    noise_figure_db: float = 9.0

    # Modelo de pérdidas de propagación
    pathloss_model: PathlossName = "umi_los"  # "friis" | "umi_los"

    # Alturas (solo relevantes para UMi LOS)
    bs_height_m: float = 10.0
    ue_height_m: float = 1.5

    # Shadowing log-normal: desviación típica (dB) y longitud de correlación (m)
    shadowing_std_db: float = 6.0
    shadowing_corr_len_m: float = 30.0

    # Selectividad en frecuencia simple: jitter por PRB (dB RMS)
    per_prb_jitter_std_db: float = 1.5

    # ---- Small-scale fading ----
    #- "rician_flat": 20*log10|h| por UE (plano en frecuencia)
    #- "tdl": 20*log10|H(f_p)| con E_f[|H|^2]=1 y media dB=0 por UE (selectivo)
    #- "none": jitter i.i.d. por PRB (atajo no físico)

    fading_kind: FadingKind = "none"  # "none" | "rician_flat" | "tdl"
    K_dB: float = 6.0                 # K=0 -> Rayleigh, >0 -> Rician
    num_taps: int = 6                 # solo usado en "tdl"
    tau_rms_ns: float = 300.0         # solo usado en "tdl" (RMS delay spread)

    # Recorte final de SNR (dB)
    snr_clip_db: Tuple[float, float] = (-10.0, 40.0)

    # Semilla para reproducibilidad (si no se pasa rng explícito)
    rng_seed: Optional[int] = 42


def make_channel_config_from_dict(d: dict) -> ChannelConfig:
    """
    Construye ChannelConfig desde un dict (por ejemplo, sección 'channel' del YAML).
    Los campos no presentes usan los defaults.
    """
    if d is None:
        d = {}
    # Admite listas/tuplas para snr_clip_db
    clip = d.get("snr_clip_db", (-10.0, 40.0))
    clip_tuple = (float(clip[0]), float(clip[1])) if isinstance(clip, (list, tuple)) else (-10.0, 40.0)
    return ChannelConfig(
        carrier_fc_hz=float(d.get("carrier_fc_hz", 3.5e9)),
        prb_bandwidth_hz=float(d.get("prb_bandwidth_hz", 180e3)),
        tx_power_dbm=float(d.get("tx_power_dbm", 0)),
        noise_figure_db=float(d.get("noise_figure_db", 9.0)),
        pathloss_model=d.get("pathloss_model", "friis"),
        bs_height_m=float(d.get("bs_height_m", 10.0)),
        ue_height_m=float(d.get("ue_height_m", 1.5)),
        shadowing_std_db=float(d.get("shadowing_std_db", 6.0)),
        shadowing_corr_len_m=float(d.get("shadowing_corr_len_m", 30.0)),
        per_prb_jitter_std_db=float(d.get("per_prb_jitter_std_db", 1.5)),
        fading_kind=d.get("fading_kind", "none"),
        K_dB=float(d.get("K_dB", 6.0)),
        num_taps=int(d.get("num_taps", 6)),
        tau_rms_ns=float(d.get("tau_rms_ns", 300.0)),
        snr_clip_db=clip_tuple,
        rng_seed=d.get("rng_seed", 42),
    )


# ==========================
# =====  Funciones I/O  ====
# ==========================

def _get_rng(rng: Optional[np.random.Generator], seed: Optional[int]) -> np.random.Generator:
    """
    Devuelve un Generator de NumPy: usa el que llega o crea uno con la semilla.
    """
    return rng if rng is not None else np.random.default_rng(seed)


# ================================
# =====  Utilidades geométricas ==
# ================================

def distance_2d(ues_xy: np.ndarray, gnb_xy: Tuple[float, float]) -> np.ndarray:
    """
    Distancias 2D UE-gNB en metros (shape (N,)).

    Args:
        ues_xy: (N,2)
        gnb_xy: (2,)
    """
    dx = ues_xy[:, 0] - float(gnb_xy[0])
    dy = ues_xy[:, 1] - float(gnb_xy[1])
    return np.sqrt(dx * dx + dy * dy)  # (N,)


# ===================================
# =====  Pérdidas de propagación  ====
# ===================================

def pathloss_db_friis(d_m: np.ndarray, fc_hz: float) -> np.ndarray:
    """
    Friis en espacio libre (válido far-field). Saturamos distancia mínima para evitar PL negativos.

    PL(dB) = 32.44 + 20log10(fc_MHz) + 20log10(d_km)

    Notas:
    - Útil como baseline simple. Ignora entornos urbanos y alturas.
    - Para d < 1 m, forzamos d = 1 m.
    """
    d_m = np.maximum(d_m, 1.0)
    fc_mhz = fc_hz / 1e6
    d_km = d_m / 1e3
    return 32.44 + 20.0 * np.log10(fc_mhz) + 20.0 * np.log10(d_km)


def pathloss_db_umi_los(d_2d_m: np.ndarray, fc_hz: float,
                        hb_m: float, hu_m: float) -> np.ndarray:
    """
    3GPP TR 38.901, UMi (Urban Micro) LOS simplificado (modelo A).

    PL_LOS(dB) = 32.4 + 21*log10(d_3D) + 20*log10(fc_GHz)

    Donde:
      - d_3D en metros
      - fc_GHz
    Notas:
      - Se suele aplicar d_2D >= 10 m en UMi; aquí saturamos a 10 m para evitar
        extrapolaciones demasiado optimistas en distancias cortas.
      - Si necesitas el modelo con breakpoint o NLOS, es extensible.
    """
    d_2d_m = np.maximum(d_2d_m, 10.0)
    d_3d_m = np.sqrt(d_2d_m**2 + (hb_m - hu_m)**2)
    fc_ghz = fc_hz / 1e9
    return 32.4 + 21.0 * np.log10(d_3d_m) + 20.0 * np.log10(fc_ghz)


def pathloss_db(d_m: np.ndarray, cfg: ChannelConfig) -> np.ndarray:
    """
    Selector de modelo de path loss.
    """
    if cfg.pathloss_model == "friis":
        return pathloss_db_friis(d_m, cfg.carrier_fc_hz)
    elif cfg.pathloss_model == "umi_los":
        return pathloss_db_umi_los(d_m, cfg.carrier_fc_hz, cfg.bs_height_m, cfg.ue_height_m)
    else:
        raise ValueError(f"Modelo de path loss no soportado: {cfg.pathloss_model}")


# ===========================================
# =====  Shadowing correlado (log-normal) ====
# ===========================================

def shadowing_lognormal_correlated(
    ues_xy: np.ndarray,
    std_db: float,
    corr_len_m: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Genera shadowing (en dB) correlado espacialmente y con media 0.

    Método:
      - Campo gaussiano con covarianza C(h) = σ² * exp(-(||h|| / L)^2)
        (kernel gaussiano). Para N≲200 es rápido con Cholesky.
      - Devolvemos directamente dB (log-normal en potencia).

    Args:
        ues_xy: (N,2)
        std_db: desviación típica dB del shadowing (≈4–7 dB típico)
        corr_len_m: longitud de correlación espacial (≈20–50 m)
        rng: generador opcional

    Returns:
        (N,) en dB con media 0.
    """
    N = ues_xy.shape[0]
    if N == 0 or std_db <= 0.0:
        return np.zeros((N,), dtype=float)

    rng = _get_rng(rng, seed=None)
    # Matriz de distancias
    dx = ues_xy[:, None, 0] - ues_xy[None, :, 0]
    dy = ues_xy[:, None, 1] - ues_xy[None, :, 1]
    D = np.sqrt(dx * dx + dy * dy)  # (N,N)

    # Kernel gaussiano positivo definido
    sigma2 = std_db ** 2
    K = sigma2 * np.exp(-(D / max(corr_len_m, 1e-6)) ** 2)

    # Regularización numérica (garantiza semidefinida positiva)
    eps = 1e-6 * sigma2
    K[np.diag_indices(N)] += eps

    # Muestra gaussiana correlada
    L = np.linalg.cholesky(K)
    z = rng.normal(0.0, 1.0, size=(N,))
    s_db = L @ z  # media ~0 por construcción
    return s_db


# ==============================
# =====  Potencia y ruido   ====
# ==============================

def tx_power_per_prb_dbm(total_tx_dbm: float, num_prbs: int) -> float:
    """
    Reparte potencia total uniformemente entre PRBs (dBm).
    """
    num_prbs = max(int(num_prbs), 1)
    return float(total_tx_dbm) - 10.0 * np.log10(num_prbs)


def rx_noise_power_dbm(bandwidth_hz: float, noise_figure_db: float) -> float:
    """
    Potencia de ruido térmico en dBm:
      N_dBm = -174 dBm/Hz + 10log10(B) + NF
    """
    return -174.0 + 10.0 * np.log10(max(bandwidth_hz, 1.0)) + float(noise_figure_db)


def per_prb_jitter_db(num_users: int, num_prbs: int, std_db: float,
                      rng: Optional[np.random.Generator]) -> np.ndarray:
    """
    Pequeño rizado en dB por PRB (selectividad en frecuencia simple).
    """
    if std_db <= 0.0:
        return np.zeros((num_users, num_prbs), dtype=float)
    rng = _get_rng(rng, seed=None)
    return rng.normal(0.0, std_db, size=(num_users, num_prbs))

# ===========================================
# =====  Efecto Rician plano (dB)   ====
# ===========================================

def _rician_flat_gains_db(num_users: int, K_dB: float, rng: np.random.Generator) -> np.ndarray:
    """
    Devuelve un vector (N,) con 20*log10|h| para un canal Rician plano por UE.
    No hay selectividad en frecuencia: mismo valor para todos los PRBs del UE.
    """
    K_lin = 10.0**(K_dB/10.0)
    # Descomposición clásica: h = sqrt(K/(K+1)) * e^{j phi0} + sqrt(1/(K+1)) * g, g ~ CN(0,1)
    phi0 = rng.uniform(0.0, 2.0*np.pi, size=(num_users,))
    h_los = np.sqrt(K_lin/(K_lin+1.0)) * np.exp(1j*phi0)
    g = (rng.normal(0.0, 1.0, size=(num_users,)) + 1j*rng.normal(0.0, 1.0, size=(num_users,))) / np.sqrt(2.0)
    h_nlos = np.sqrt(1.0/(K_lin+1.0)) * g
    h = h_los + h_nlos
    gains_db = 20.0*np.log10(np.abs(h) + 1e-12)  # (N,)
    return gains_db  # NO centramos: cambia la SNR efectiva por UE (físico)

# ===========================================
# =====  Efecto TDL (dB)   ====
# ===========================================
def _tdl_cfr_gains_db(
    num_users: int,
    num_prbs: int,
    prb_bw_hz: float,
    tau_rms_ns: float,
    K_dB: float,
    num_taps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Genera 20*log10|H_u(f_p)| para un canal TDL por UE, con:
      - PDP exponencial (delay spread ~ tau_rms_ns)
      - Rician si K_dB>0 (LOS en el tap más temprano), Rayleigh si K_dB=0
      - Normalización por UE para que E_f[|H|^2]=1 (no cambia la SNR media)
      - Centrado en dB por UE (media en frecuencia ≈ 0 dB)

    Devuelve: (N, P) en dB.
    """
    N, P = num_users, num_prbs
    # Frecuencias en el centro de cada PRB, centradas en 0 (banda base)
    f_axis = (np.arange(P) - (P - 1) / 2.0) * float(prb_bw_hz)  # Hz

    # Delays ~ Exponencial con media = tau_rms
    tau_rms_s = float(tau_rms_ns) * 1e-9
    # (N, K) retardos ordenados por UE
    delays = np.sort(rng.exponential(scale=max(tau_rms_s, 1e-12), size=(N, num_taps)), axis=1)

    # Potencias por tap según PDP exponencial y normalización a suma 1 por UE
    p_raw = np.exp(-delays / max(tau_rms_s, 1e-12))           # (N, K)
    p = p_raw / (np.sum(p_raw, axis=1, keepdims=True) + 1e-12)

    # Complejos gaussianos NLOS por tap con var = p_k
    g_real = rng.normal(0.0, 1.0, size=(N, num_taps))
    g_imag = rng.normal(0.0, 1.0, size=(N, num_taps))
    g = (g_real + 1j * g_imag) / np.sqrt(2.0)
    h_nlos = g * np.sqrt(p)  # (N, K)

    # Rician: añade LOS al tap más temprano. Rayleigh si K=0.
    K_lin = 10.0 ** (float(K_dB) / 10.0)
    if K_lin > 0.0:
        # repartir potencia: K/(K+1) LOS, 1/(K+1) NLOS
        h_nlos = h_nlos * np.sqrt(1.0 / (K_lin + 1.0))
        phi0 = rng.uniform(0.0, 2.0 * np.pi, size=(N,))
        h_los = np.sqrt(K_lin / (K_lin + 1.0)) * np.exp(1j * phi0)  # (N,)
        h_taps = h_nlos.copy()
        h_taps[:, 0] += h_los
    else:
        h_taps = h_nlos

    # CFR: H(f) = sum_k h_k e^{-j2π f τ_k}
    phase = np.exp(-1j * 2.0 * np.pi * delays[:, :, None] * f_axis[None, None, :])  # (N, K, P)
    H = np.sum(h_taps[:, :, None] * phase, axis=1)  # (N, P)

    # Normaliza potencia media por UE: E_f[|H|^2] = 1  (conserva SNR media)
    power_mean = np.mean(np.abs(H) ** 2, axis=1, keepdims=True) + 1e-12
    H = H / np.sqrt(power_mean)

    # A dB y centrado por UE (media en frecuencia ~ 0 dB)
    gains_db = 20.0 * np.log10(np.abs(H) + 1e-12)  # (N, P)
    gains_db -= np.mean(gains_db, axis=1, keepdims=True)
    return gains_db

# ===========================================
# =====  Cálculo principal de SNR (dB)   ====
# ===========================================

def compute_snr_matrix(
    ues_xy: np.ndarray,
    gnb_xy: Tuple[float, float],
    num_prbs: int,
    cfg: ChannelConfig,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Devuelve SNR (dB) con shape (num_users, num_prbs) a partir de geometría y config.

    Pasos:
      1) Distancia 2D UE-gNB.
      2) Path loss según cfg.pathloss_model.
      3) Shadowing log-normal correlado (media 0, std cfg.shadowing_std_db).
      4) Potencia por PRB: P_tx_prb = P_tx_total - 10log10(P).
      5) Ruido por PRB: N = -174 + 10log10(B_prb) + NF.
      6) SNR_UE_dB = (P_tx_prb - PL_dB + Shadowing_dB) - N_dBm
      7) Añadir jitter por PRB (rizado en frecuencia).
      8) Clip a cfg.snr_clip_db.

    Nota: Path loss y shadowing varían por UE, no por PRB (coherente con modelo lento en
    frecuencia y tiempo). El jitter aporta variedad por PRB.

    Args:
        ues_xy: (N,2) posiciones de UEs
        gnb_xy: (2,) posición del gNB
        num_prbs: nº de PRBs
        cfg: ChannelConfig
        rng: generador para reproducibilidad entre trials (recomendado pasar el de la simulación)

    Returns:
        snr_prbs_2d: (N,P) en dB
    """
    rng_local = _get_rng(rng, seed=cfg.rng_seed)

    # 1) Distancias y 2) Path loss
    d2d = distance_2d(ues_xy, gnb_xy)               # (N,)
    pl_db = pathloss_db(d2d, cfg)                   # (N,)

    # 3) Shadowing correlado (dB)
    sh_db = shadowing_lognormal_correlated(
        ues_xy, cfg.shadowing_std_db, cfg.shadowing_corr_len_m, rng_local
    )  # (N,)

    # 4) Potencia por PRB y 5) Ruido por PRB
    ptx_prb_dbm = tx_power_per_prb_dbm(cfg.tx_power_dbm, num_prbs)     # escalar
    n_prb_dbm = rx_noise_power_dbm(cfg.prb_bandwidth_hz, cfg.noise_figure_db)  # escalar

    # 6) SNR dB por UE (base, sin jitter por PRB)
    #    Prx_dBm = Ptx_prb_dBm - PL + Shadowing
    prx_ue_dbm = ptx_prb_dbm - pl_db + sh_db          # (N,)
    snr_ue_db = prx_ue_dbm - n_prb_dbm                # (N,)

    # Expande a (N,P)
    N = ues_xy.shape[0]
    base = np.repeat(snr_ue_db[:, None], repeats=num_prbs, axis=1)  # (N,P)

    # 7.1) Small-scale fading
    if cfg.fading_kind == "rician_flat":
        # Fading plano (sin selectividad en frecuencia)
        gains_db = _rician_flat_gains_db(N, cfg.K_dB, rng_local)        # (N,)
        snr_db = base + gains_db[:, None]

    elif cfg.fading_kind == "tdl":
        # Fading selectivo en frecuencia (TDL) con centrado por UE
        gains_db_mat = _tdl_cfr_gains_db(
            num_users=N,
            num_prbs=num_prbs,
            prb_bw_hz=cfg.prb_bandwidth_hz,
            tau_rms_ns=cfg.tau_rms_ns,
            K_dB=cfg.K_dB,
            num_taps=cfg.num_taps,
            rng=rng_local,
        )  # (N, P)
        snr_db = base + gains_db_mat

    else:  # "none"
        # Comportamiento legacy: jitter i.i.d. por PRB (no físico)
        jitter = per_prb_jitter_db(N, num_prbs, cfg.per_prb_jitter_std_db, rng_local)
        snr_db = base + jitter

    # 8) Clip
    lo, hi = cfg.snr_clip_db
    snr_db = np.clip(snr_db, lo, hi)
    return snr_db
