import time
import sys
from contextlib import redirect_stdout
import os
import random
import numpy as np
import pickle
import re
import json
from pymongo import MongoClient
from fractions import Fraction
from scipy.signal import resample_poly
from typing import List
from sklearn.metrics import confusion_matrix
import itertools
from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrogram, plot_spectrum
from NATWORK.scripts.src.utils.mongo_utils import print_comments_by_label


def project_path(relative: str) -> str:
    """Devuelve una ruta completa a partir de PROJECT_ROOT o '.'."""
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def save_json_stats(config, step, fragment_size, sample_rate, mean_r, std_r, mean_i, std_i):
    fs   = float(sample_rate)
    nfft = int(config["nfft"])
    hop  = int(config["hop"])
    scs  = float(config["scs_hz"])
    df   = fs / nfft
    bw_prb = 12.0 * scs
    bins_per_prb = bw_prb / df
    prbs_per_window = nfft // fragment_size

    stats = {
        "step": float(step),
        "fragment_size": int(fragment_size),
        "sample_rate": float(sample_rate),
        "norm_signal": bool(config.get("norm_signal", False)),
        "norm_fragments": bool(config.get("norm_fragments", False)),
        "norm_window_relative": bool(config.get("norm_window_relative", False)),
        "mean_r": float(mean_r),
        "std_r": float(std_r),
        "mean_i": float(mean_i),
        "std_i": float(std_i),
        "nfft": nfft,
        "hop": hop,
        "scs_hz": scs,
        "df_hz": df,
        "bw_prb_hz": bw_prb,
        "bins_per_prb": float(bins_per_prb),
        "prbs_per_window": int(prbs_per_window),
    }

    stats_dir = project_path(config["results_path"])
    os.makedirs(stats_dir, exist_ok=True)
    stats_path = os.path.join(stats_dir, f"mean_var_step_{step}.json")

    with open(stats_path, "w") as fstats:
        json.dump(stats, fstats, indent=2)

    print(f"📝 Guardadas estadísticas de normalización en: {stats_path}")


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Normaliza la señal compleja a [-1, 1] en parte real e imaginaria."""
    real = np.real(signal)
    imag = np.imag(signal)

    if real.max() == real.min() or imag.max() == imag.min():
        print(f"⚠️ Dominio nulo en señal: real [{real.min()}, {real.max()}], imag [{imag.min()}, {imag.max()}]")

    norm_real = 2 * (real - real.min()) / (real.max() - real.min()) - 1
    norm_imag = 2 * (imag - imag.min()) / (imag.max() - imag.min()) - 1
    return (norm_real + 1j * norm_imag).astype(np.complex64)


def normalize_frag(frag, μr, σr, μi, σi):
    real = (frag[0] - μr) / (σr + 1e-6)
    imag = (frag[1] - μi) / (σi + 1e-6)
    return np.stack([real, imag], axis=0).astype(np.float32)


def load_signal_file(path: str, datatype: str) -> np.ndarray:
    print(f"Datatype: {datatype}")
    try:
        if datatype in ["cf32", "cf32_le", "cf32le"]:
            # Forzamos complex64
            return np.fromfile(path, dtype=np.complex64).astype(np.complex64)
        elif datatype in ["cf64", "cf64_le"]:
            # Bajamos de complex128 a complex64
            return np.fromfile(path, dtype=np.complex128).astype(np.complex64)
        elif datatype in ["int16", "i16"]:
            raw = np.fromfile(path, dtype=np.int16)
            return (raw[::2] + 1j * raw[1::2]).astype(np.complex64)
        else:
            print(f"❌ Tipo de dato no soportado: {datatype}")
            return None
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        return None


def resample_full_signal(raw: np.ndarray, sig_rate: float, target_rate: float) -> np.ndarray:
    """
    Remuestrea toda la señal y recorta o rellena hasta longitud deseada.

    Args:
        raw (np.ndarray): Señal original en dominio del tiempo.
        sig_rate (float): Frecuencia de muestreo original.
        target_rate (float): Frecuencia de muestreo objetivo.

    Returns:
        np.ndarray: Señal remuestreada y recortada/padded a `output_length`.
    """
    resample_ratio = target_rate / sig_rate
    fraction = Fraction(resample_ratio).limit_denominator()
    resampled = resample_poly(raw, up=fraction.numerator, down=fraction.denominator)

    '''
    # Ajustar longitud al tamaño esperado
    if len(resampled) >= output_length:
        return resampled[:output_length]
    else:
        # Rellenar con ceros si falta
        padded = np.zeros(output_length, dtype=raw.dtype)
        padded[:len(resampled)] = resampled
        return padded
    '''
    return resampled

def stft_windows(x: np.ndarray, nfft: int, hop: int):
    """Genera ventanas temporales (Hann) de longitud nfft con salto hop."""
    w = np.hanning(nfft).astype(np.float32)
    i = 0
    L = len(x)
    while i < L:
        seg = x[i:i+nfft]
        if len(seg) < nfft:
            seg = np.pad(seg, (0, nfft-len(seg)))
        yield seg.astype(np.complex64), w
        i += hop

def spectrum_from_window(seg: np.ndarray, w: np.ndarray, nfft: int) -> np.ndarray:
    """FFT compleja centrada."""
    S = np.fft.fft(seg * w, n=nfft)
    return np.fft.fftshift(S)  # (nfft,) complejo

def prb_fragmenter_exact(spec_complex: np.ndarray,
                         fs: float,
                         scs_hz: float,
                         nfft: int,
                         fragment_size: int,
                         bw_hz: float | None = None):
    """
    Corta el espectro en fragmentos (2, fragment_size), cada uno = 1 PRB.
    Si bw_hz está definido, recorta centrado a un nº entero de PRBs (opcional).
    """
    df = fs / nfft
    bw_prb = 12.0 * scs_hz
    bins_per_prb = bw_prb / df
    # queremos EXACTAMENTE 1 PRB = fragment_size bins
    if abs(bins_per_prb - fragment_size) > 1e-3:
        raise ValueError(f"Config incoherente: bins/PRB={bins_per_prb:.3f} != fragment_size={fragment_size}. Ajusta fs/nfft/scs.")

    # Si nos dan BW útil (SigMF), recortamos a múltiplo de PRB; si no, usamos banda completa
    if bw_hz and bw_hz > 0:
        n_prb = int(round(bw_hz / bw_prb))
        total_bins = n_prb * fragment_size
        if total_bins > nfft:
            raise ValueError("La banda útil declarada es mayor que NFFT.")
        start = (nfft - total_bins)//2
        end   = start + total_bins
        spec_use = spec_complex[start:end]
    else:
        n_prb = nfft // fragment_size  #192 exacto
        total_bins = n_prb * fragment_size
        start = (nfft - total_bins)//2
        end   = start + total_bins
        spec_use = spec_complex[start:end]

    # Apila Re/Im y corta por PRBs
    ri = np.stack([np.real(spec_use), np.imag(spec_use)], axis=0).astype(np.float32)
    frags = [ri[:, j*fragment_size:(j+1)*fragment_size] for j in range(n_prb)]
    return frags, n_prb

def fft_and_fragment(signal: np.ndarray,
                     fragment_size: int,
                     step: float = 1.0,
                     central_fraction: float = 1.0,
                     debug: bool = False,
                     dbg_tag: str = "") -> List[np.ndarray]:
    """
    FFT -> (opcional) recorte a banda central (central_fraction de [0,1]) -> fragmentos 2xN.
    'central_fraction' = 1.0 => toda la captura; 0<cf<1 => ventana central ±(cf*SR)/2.
    """
    if step <= 0:
        raise ValueError("step must be greater than 0.")

    if debug:
        print(f"[fft_and_fragment] {dbg_tag} | len(signal)={len(signal)} "
              f"frag={fragment_size} step={step} cf={central_fraction}")

    # Comprobaciones rápidas
    if not np.isfinite(signal).all():
        if debug:
            n_bad = np.size(signal) - np.isfinite(signal).sum()
            print(f"[fft_and_fragment][WARN] {dbg_tag} | señal con {n_bad} valores no finitos")
        

    # FFT y centrado
    spec = np.fft.fft(signal)
    spec = np.fft.fftshift(spec)  # DC en el centro
    N = spec.shape[0]

    if debug:
        max_mag = float(np.max(np.abs(spec))) if N > 0 else 0.0
        print(f"[fft_and_fragment] {dbg_tag} | N_fft={N} max|spec|={max_mag:.3e}")

    # Recorte central
    applied_crop = False
    if central_fraction < 1.0:
        cf = max(0.0, min(1.0, float(central_fraction)))
        k_raw = int(round(cf * N))
        k = max(k_raw, fragment_size)  # sacar al menos un frag
        k = min(k, N)
        start = (N - k) // 2
        end = start + k
        spec = spec[start:end]
        applied_crop = True
        if debug:
            print(f"[fft_and_fragment] {dbg_tag} | crop central: "
                  f"cf_in={central_fraction} cf_clamped={cf} k_raw={k_raw} "
                  f"-> k={k} window=[{start}:{end}]")

    # Preparación 2xN
    real_imag = np.stack([np.real(spec), np.imag(spec)], axis=0).astype(np.float32)
    num_samples = real_imag.shape[1]

    if num_samples < fragment_size:
        if debug:
            print(f"[fft_and_fragment][WARN] {dbg_tag} | num_samples={num_samples} < fragment_size={fragment_size} "
                  f"(applied_crop={applied_crop}) -> 0 fragmentos")
        return []

    # Stride (solape)
    stride = max(1, int(step * fragment_size))
    if debug:
        n_frags = 1 + (num_samples - fragment_size) // stride
        print(f"[fft_and_fragment] {dbg_tag} | num_samples={num_samples} stride={stride} "
              f"-> n_frags={n_frags}")

    # Construye fragmentos
    frags = [real_imag[:, i:i + fragment_size]
             for i in range(0, num_samples - fragment_size + 1, stride)]

    if debug:
        # para ver que no son todo ceros
        if frags:
            max0 = float(np.max(np.abs(frags[0])))
            max_last = float(np.max(np.abs(frags[-1])))
            print(f"[fft_and_fragment] {dbg_tag} | frag0_max={max0:.3e} fragLast_max={max_last:.3e}")
        else:
            print(f"[fft_and_fragment] {dbg_tag} | sin fragmentos (inconsistente con cálculo previo)")

    return frags


def _day_from_iso(s):
    if not s: return None
    d = str(s)[:10]
    return d if len(d)==10 and d[4]=="-" and d[7]=="-" else None

def _parse_float_safe(x):
    try:
        return float(x)
    except Exception:
        return None

def collect_candidates(collection, class_labels, exclude_days=None, filter_combined=False):
    """
    Devuelve: dict[label] -> lista de entradas compactas
      entrada = {"_id": str, "datatype": str, "sig_rate": float, "bw_ratio": float en (0,1]}
    Reglas:
      - Excluye documentos cuyo capture[0].core:datetime esté en exclude_days.
      - Para cada label de interés, extrae BW:
          preferencia signal:detail.bandwidth; fallback (upper - lower)
        bw_ratio = 1.0 si no hay BW o si BW/SR >= 0.95
        bw_ratio = BW/SR si 0 < BW/SR < 1
      - Si filter_combined y label=="jamming": exige comentario que case con
        ^(real 5G signal mixed with jamming|5g + jamming) (case-insensitive).
    """
    exclude_days = set(exclude_days or [])
    projection = {
        "_id": 1,
        "metadata.global.core:sample_rate": 1,
        "metadata.global.core:datatype": 1,
        "metadata.captures": 1,
        "metadata.annotations": 1,
    }
    docs = collection.find({}, projection)

    by_label = {lab: [] for lab in class_labels}
    for doc in docs:
        meta = doc.get("metadata", {})
        g = meta.get("global", {})
        anns = meta.get("annotations", []) or []
        caps = meta.get("captures", []) or []
        cap0 = caps[0] if caps else {}
        day = _day_from_iso(cap0.get("core:datetime"))
        if day and day in exclude_days:
            continue

        sr = _parse_float_safe(g.get("core:sample_rate"))
        dt = g.get("core:datatype")
        if sr is None:  # sin SR no podemos normalizar BW entonces se usa todo (pero se puede forzar mitad para jamming más abajo)
            sr = 1.0

        for label in class_labels:
            cand_anns = [a for a in anns
                         if isinstance(a, dict)
                         and str(a.get("core:label","")).strip().lower() == label.strip().lower()]
            if not cand_anns:
                continue

            # si piden filtro por comentario (solo jamming)
            if filter_combined and label.strip().lower() == "jamming":
                r = re.compile(r"^(real 5G signal mixed with jamming|5g + jamming)", re.I)
                cand_anns = [a for a in cand_anns if r.search(str(a.get("core:comment","")) or "")]
                if not cand_anns:
                    continue

            # intenta BW de la primera anotación que lo tenga
            bw_hz = None
            for a in cand_anns:
                detail = a.get("signal:detail", {}) or {}
                bw_hz = _parse_float_safe(detail.get("bandwidth"))
                if bw_hz is None:
                    lo = _parse_float_safe(a.get("core:freq_lower_edge"))
                    hi = _parse_float_safe(a.get("core:freq_upper_edge"))
                    if lo is not None and hi is not None and hi > lo:
                        bw_hz = hi - lo
                if bw_hz is not None:
                    break

            # Para jamming únicamente:
            # - Si no hay bw_hz o si el ratio indica banda ≈ SR (r >= 0.95),
            #   entonces para Jamming asumimos 0.5 (mitad centrada).
            # - Para 5G mantenemos el comportamiento anterior: 1.0.
            if bw_hz is None:
                if label.strip().lower() == "jamming":
                    bw_ratio = 0.5   # asume mitad de la banda para jamming sin BW indicado
                else:
                    bw_ratio = 1.0
            else:
                r = bw_hz / sr if sr > 0 else 1.0
                # Si el BW cubre casi toda la SR o está mal (r <= 0), tratamos como "no fiable".
                if r >= 0.95 or r <= 0:
                    if label.strip().lower() == "jamming":
                        bw_ratio = 0.5   # si jamming y metadata dice "todo" forzamos mitad
                    else:
                        bw_ratio = 1.0
                else:
                    bw_ratio = max(0.0, min(1.0, r))

            # DEBUG: imprime cómo hemos interpretado bw_ratio (opcional)
            if config.get("NAT_DEBUG_BW_RATIO", False):
                print(f"[collect_candidates] id={doc.get('_id')} label={label} bw_hz={bw_hz} sr={sr} => bw_ratio={bw_ratio}")

            by_label[label].append({
                "_id": str(doc["_id"]),
                "datatype": dt,
                "sig_rate": float(sr),
                "bw_ratio": float(bw_ratio),
            })
    return by_label



def prepare_fragment_dataset(config: dict, class_labels: List[str], train_split: float = 0.80):
    # ⚙️ Parámetros extraídos del YAML
    class_limits = config.get("num_signals_per_class_by_label", {}) or {}
    fragment_size = config["fragment_size"]
    sample_rate = config["sample_rate"]
    step = config.get("step", 1.0)
    fs  = float(sample_rate)
    nfft = int(config["nfft"])
    hop  = int(config["hop"])
    scs  = float(config["scs_hz"])
    fragN = int(config["fragment_size"])
    output_path = project_path(config["data_path"])
    os.makedirs(output_path, exist_ok=True)
    
    #DEBUG:
    #random.seed(42)
    #Check sizes
    df = fs / nfft
    bw_prb = 12.0 * scs
    bins_per_prb = bw_prb / df
    if abs(bins_per_prb - fragN) > 1e-3:
        raise ValueError(f"[CONFIG] bins/PRB={bins_per_prb:.6f} != fragment_size={fragN}. Revisa fs/nfft/scs_hz.")


    #Conexión con Mongo y obtención de las señales adecuadas:
    client = MongoClient("mongodb://mongo:27017")
    collection = client["signaldb"]["sigmf"]

    filter_combined = config.get("filter_by_comment", False)
    EXCLUDE_DAYS = {"2023-03-01"}  # ajustable, las capturas de esta fecha no sabíamos qué tenían
    signals_by_class = collect_candidates(
        collection,
        class_labels,
        exclude_days=EXCLUDE_DAYS,
        filter_combined=filter_combined
    )
    for label in class_labels:
        print(f"🔎 {len(signals_by_class[label])} señales candidatas para clase '{label}' (tras filtros)")
    if config.get ("print_core_comments",False):
        print_comments_by_label(label="Jamming")

    # Acumuladores numéricos para normalizar
    sum_r = sumsq_r = 0.0
    sum_i = sumsq_i = 0.0
    count = 0
    train_set, val_set = [], []
    label_to_id = {label: i for i, label in enumerate(class_labels)}
    print("Enumeración de las clases: " + str(label_to_id))
    fragment_count_train = {label: 0 for label in class_labels}
    fragment_count_val = {label: 0 for label in class_labels}
    # Trazabilidad de la DIVERSIDAD de señales, no solo del nº de fragmentos: 150k fragmentos
    # que salen de 45 grabaciones tienen un tamaño muestral efectivo de 45, y el split
    # train/val es por señal. Sin esto no se distingue un corpus amplio de uno memorizable.
    signal_stats = {label: {"disponibles": 0, "pedidas": 0, "train": 0, "val": 0} for label in class_labels}

    #Bucle principal de la generación del dataset
    for label in class_labels:
        entries = signals_by_class[label]
        print(f"🚨 Señales de {label} disponibles en total: {len(entries)}")
        n_per_class = int(class_limits.get(label))
        print(f"🧮 Quiero {n_per_class} señales para la clase '{label}' (disp:{len(entries)})")
        selected = random.sample(entries, min(len(entries), n_per_class))

        train_len = int(len(selected) * train_split)
        train_ids = selected[:train_len]
        val_ids = selected[train_len:]

        signal_stats[label].update(
            disponibles=len(entries), pedidas=n_per_class,
            train=len(train_ids), val=len(val_ids),
        )
        if n_per_class < len(entries):
            print(f"⚠️  Usando {n_per_class}/{len(entries)} señales de '{label}': se descarta "
                  f"{100.0*(1-n_per_class/len(entries)):.0f}% del corpus disponible")
        if len(val_ids) < 5:
            print(f"⚠️  Solo {len(val_ids)} señales de '{label}' en validación: las métricas "
                  f"sobre tan pocas grabaciones no son representativas")

        for subset, target_set in [(train_ids, train_set), (val_ids, val_set)]:
            for sig in subset:
                try:
                    sig_id = sig["_id"]
                    sig_rate = float(sig["sig_rate"])
                    datatype = sig["datatype"]
                    central_fraction = float(sig["bw_ratio"])  # 1.0=toda; <1.0=banda central
                    sigmf_path = f"/data/db/{sig_id}.sigmf-data"
                    raw = load_signal_file(sigmf_path, datatype=datatype)
                    if raw is None:
                        print(f"Signal: {sig_id} es None o tipo no soportado ({datatype})")
                        continue

                    print(f"🔍{label} - ID {sig_id} - min: {np.min(raw)}, max: {np.max(raw)}, len: {len(raw)}, rate: {sig_rate}")

                    max_samples = 20_000_000
                    if len(raw) > max_samples:
                        print(f"✂️ Recortando señal {sig_id}: {len(raw)} muestras -> {max_samples}")
                        # Elige un fragmento aleatorio de la señal original
                        start = np.random.randint(0, len(raw) - max_samples)
                        raw = raw[start:start+max_samples]

                    # Espectrograma original (sin normalizar, sin resamplear)
                    if config.get("generate_spectrograms", False):
                        plot_spectrum(raw, sig_rate, f"Original ({label})", str(sig_id),  config["images_path"]+"/Captures")
                        #plot_spectrogram(raw, sig_rate, f"Original ({label})", str(sig_id), config["images_path"]+"/Captures")


                    # Resampleo si es necesario
                    resampled_sig = resample_full_signal(raw, sig_rate, sample_rate)
                    #DEBUG Para ver la pinta que tiene
                    #print(f"🔍 {label} Resampled - ID {sig_id} - min: {np.min(segment)}, max: {np.max(segment)}, len: {len(segment)}, rate: {sample_rate}")
                    if resampled_sig is None or len(resampled_sig) == 0:
                        print(f"Resampled signal: {sig_id} vacía")
                        continue

                    # Espectrograma tras resampleo
                    if config.get("generate_spectrograms", False):
                        plot_spectrum(resampled_sig, sample_rate, f"Resampleada ({label})", str(sig_id), config["images_path"]+"/Captures")
                        #plot_spectrogram(resampled_sig, sample_rate, f"Resampleada ({label})", str(sig_id), config["images_path"]+"/Captures")
                    
                    if config.get("norm_signal", False):
                        norm = normalize_signal(resampled_sig)
                    else:
                        norm = resampled_sig

                    if not np.isfinite(norm).all():
                        print(f"⚠️ Señal con valores no finitos tras normalización: {sig_id}")
                        continue

                    # Obtener recorte del BW.
                    # El ancho ocupado se mide sobre el rate ORIGINAL de la señal: el resampleo
                    # cambia fs pero no mueve las frecuencias absolutas, así que una señal que
                    # ocupaba cf*sig_rate Hz sigue ocupando lo mismo tras remuestrear.
                    #
                    # Antes se usaba `cf * fs` (fs = sample_rate de config) y solo si cf < 1.0.
                    # Eso dejaba sin recortar todas las señales con cf == 1.0: las 428 capturas
                    # del corpus a sig_rate=20 MHz llenan su propia banda (cf=1.0), pero al
                    # remuestrear a 34.56 MHz solo ocupan 111 de los 192 PRB de la ventana. Los
                    # 81 restantes (42%) entraban en el dataset como fragmentos de puro ruido,
                    # etiquetados como 5G o jamming según de qué señal vinieran -> supervisión
                    # contradictoria sobre casi la mitad del corpus.
                    bw_hz = float(central_fraction) * float(sig_rate)

                    # Predefine variables de PRB por si no hay recorte (para las de 5G)
                    total_prbs = nfft // fragN
                    n_prb_max = nfft // fragN          # número de PRBs que caben en una ventana completa
                    n_prb_use = n_prb_max              # por defecto, usamos toda la banda si no recortamos

                    # Cap a lo que cabe en esta STFT y a múltiplo de PRB
                    if bw_hz and bw_hz > 0:
                        # nº de PRBs solicitados según metadatos
                        n_prb_req = int(round(bw_hz / bw_prb))
                        # limita
                        n_prb_use = max(1, min(n_prb_req, n_prb_max))
                        # obliga a múltiplo de PRB exacto
                        bw_hz = n_prb_use * bw_prb

                    # DEBUG: log del recorte a nivel señal/label
                    if config.get("NAT_DEBUG_RECORTE", False):
                        print(f"[RECORTE] label={label} id={sig_id} cf={central_fraction:.2f} "
                            f"sig_rate={sig_rate/1e6:.2f}MHz -> ocupa {bw_hz/1e6:.2f}MHz "
                            f"-> n_prb_use={n_prb_use}/{total_prbs} "
                            f"({100.0*n_prb_use/total_prbs:.0f}% de la ventana)")

                    # Espectrograma de fragmentos (solo los 3 primeros como ejemplo, se controla más abajo con "plotted")
                    if config.get("generate_spectrograms", False):
                        plotted = 0

                    # Límite de ventanas STFT por señal. Los fragmentos de una misma grabación son
                    # muy redundantes entre sí, así que sin tope el dataset crece con el nº de
                    # señales sin aportar diversidad proporcional: 457 señales sin límite son ~60 GB,
                    # y el .pkl se carga entero en RAM al entrenar (SignalDatasetFFT).
                    # Se eligen ventanas al azar, no las primeras: el arranque de una captura suele
                    # ser silencio o transitorio.
                    max_windows = config.get("max_windows_per_signal")
                    n_windows_total = max(1, int(np.ceil(len(norm) / hop)))
                    if max_windows and n_windows_total > int(max_windows):
                        keep_windows = set(random.sample(range(n_windows_total), int(max_windows)))
                    else:
                        keep_windows = None

                    #STFT y descarte de fragmentos que caen fuera de la parte central
                    for w_idx, (seg, w) in enumerate(stft_windows(norm, nfft=nfft, hop=hop)):
                        if keep_windows is not None and w_idx not in keep_windows:
                            continue
                        spec = spectrum_from_window(seg, w, nfft)

                        # Recorte centrado opcional (si bw_hz es None, usa toda la banda)
                        frags, n_prb = prb_fragmenter_exact(
                            spec_complex=spec,
                            fs=fs,
                            scs_hz=scs,
                            nfft=nfft,
                            fragment_size=fragN,
                            bw_hz=bw_hz
                        )

                        for prb_idx, frag in enumerate(frags):
                            target_set.append({
                                "id": str(sig_id),
                                "prb": prb_idx,
                                "signal": frag,               # (2, 8192) == 1 PRB
                                "label": label_to_id[label]
                            })
                            if target_set is train_set:
                                #Sacamos datos para normalizar solo en el caso de train
                                real, imag = frag[0], frag[1]
                                sum_r   += real.sum()
                                sumsq_r += np.square(real).sum()
                                sum_i   += imag.sum()
                                sumsq_i += np.square(imag).sum()
                                count   += real.size
                                fragment_count_train[label] += 1
                            else:
                                fragment_count_val[label] += 1
                            
                            # para debug/plots: reconstrucción rápida en tiempo de este PRB
                            if config.get("generate_spectrograms", False) and plotted < 3:
                                fft_complex = (frag[0].astype(np.float32) + 1j * frag[1].astype(np.float32))
                                # Reconstrucción "parcial" en tiempo: IFFT de ese bloque (no es la ventana completa)
                                time_recon = np.fft.ifft(np.fft.ifftshift(fft_complex))
                                plot_spectrum(time_recon, sample_rate, f"Fragmento PRB {prb_idx}", str(sig_id), config["images_path"]+"/Captures", fragment_idx=plotted)
                                plotted += 1

                except Exception as e:
                    print(f"❌ Error con señal {sig_id}: {e}")
                    continue

    # Calcular mean/std globales
    if count > 1:
        mean_r = sum_r / count;  mean_i = sum_i / count
        var_r  = (sumsq_r - count * mean_r**2)/(count-1)
        var_i  = (sumsq_i - count * mean_i**2)/(count-1)
        std_r, std_i = np.sqrt(var_r), np.sqrt(var_i)
    else:
        mean_r = mean_i = std_r = std_i = 0.0

    #Normalizar los fragmentos
    if config.get("norm_fragments", False):
        for dataset in (train_set, val_set):
            for item in dataset:
                item["signal"] = normalize_frag(item["signal"], mean_r, std_r, mean_i, std_i)
    
    # Guardar stats de en json:
    save_json_stats(config, step, fragment_size, sample_rate, mean_r, std_r, mean_i, std_i)

    # 💾 Guardar .pkl en la ruta especificada
    with open(os.path.join(output_path, f"train_dataset_step_{step}.pkl"), "wb") as f:
        pickle.dump(train_set, f)
    with open(os.path.join(output_path, f"val_dataset_step_{step}.pkl"), "wb") as f:
        pickle.dump(val_set, f)

    print(f"✅ Guardados {len(train_set)} fragmentos de entrenamiento y {len(val_set)} de validación en '{output_path}'")

    print("\n📊 Resumen del dataset")
    print(f"{'clase':<10} {'disp':>6} {'usadas':>7} {'sig_tr':>7} {'sig_val':>8} "
          f"{'frag_tr':>9} {'frag_val':>9} {'frag/sig':>9}")
    for label in class_labels:
        s = signal_stats[label]
        n_sig = s["train"] + s["val"]
        f_tot = fragment_count_train[label] + fragment_count_val[label]
        print(f"{label:<10} {s['disponibles']:>6} {min(s['pedidas'], s['disponibles']):>7} "
              f"{s['train']:>7} {s['val']:>8} {fragment_count_train[label]:>9} "
              f"{fragment_count_val[label]:>9} {(f_tot/n_sig if n_sig else 0):>9.0f}")

    # Fracción de fragmentos sin energía apreciable. Si es alta, se está clasificando banda
    # de guarda: fragmentos casi idénticos con etiquetas opuestas según su señal de origen.
    print("\n🔎 Fragmentos vacíos (banda sin señal)")
    for name, dataset in (("train", train_set), ("val", val_set)):
        for label in class_labels:
            lid = label_to_id[label]
            mags = [float(np.sqrt(it["signal"][0]**2 + it["signal"][1]**2).mean())
                    for it in dataset if it["label"] == lid]
            if not mags:
                continue
            frac = 100.0 * np.mean(np.array(mags) < 1e-3)
            flag = "  ⚠️ revisar recorte de banda" if frac > 15.0 else ""
            print(f"  {name:<6} {label:<10} {frac:5.1f}% con magnitud < 1e-3{flag}")



if __name__ == "__main__":
    # Ruta de config por argumento, para poder generar el dataset del laboratorio
    # (config_lab.yaml) sin tocar la de producción.
    config_rel = sys.argv[1] if len(sys.argv) > 1 else "NATWORK/scripts/src/utils/config/config.yaml"
    print(f"⚙️  Config: {config_rel}")
    config = load_config(config_rel)
    step = config["step"]
    tag = os.path.splitext(os.path.basename(config_rel))[0]
    results_dir = project_path(config["results_path"])
    os.makedirs(results_dir, exist_ok=True)  # config_lab usa results_lab/, que aún no existe
    log_path = os.path.join(results_dir, f"generate_dataset_step_{step}_{tag}.log")
    print(f"\n Archivo de log guardado en: {log_path}")
    start_time = time.time()
    with open(log_path, "w") as f:
        with redirect_stdout(f):
            prepare_fragment_dataset(config, class_labels=["5G", "jamming"])
            duration = time.time() - start_time
            print(f"\n🕒 Tiempo total de ejecución: {duration:.2f} segundos")
