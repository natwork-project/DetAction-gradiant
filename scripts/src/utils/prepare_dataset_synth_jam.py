"""Etapa C: dataset de entrenamiento con jamming SINTETIZADO sobre 5G limpio del corpus.

Las 426 anotaciones de jamming del corpus no traen posición en frecuencia, así que no se
pueden etiquetar PRBs a partir de ellas. Aquí se invierte el problema: se parte de las
capturas de 5G SIN jammer (tráfico real, canal real, receptor real) y se les suma encima
un jammer generado con los mismos seis waveforms del testbed
(deployment/Jammer_Config/jam_waveform.py, rama feature/testbed-detaction), en PRBs y a
JSR elegidos por nosotros.

La verdad de terreno por PRB no se asume: se MIDE. Señal limpia y jammer se transforman
por separado (la FFT es lineal, STFT(x+j) = STFT(x) + STFT(j)) y cada PRB se etiqueta
según la potencia real que el jammer deposita en él:
    ratio = P_jammer(PRB) / mediana(P_5G por PRB de la ventana)
    ratio >= th_jam_db    -> jamming
    ratio <= th_clean_db  -> 5G
    zona intermedia       -> fragmento DESCARTADO (no se enseña una etiqueta dudosa)
Esto cubre también los casos incómodos: faldas de filtro en los bordes del bloque y el
sweep lento, que dentro de una ventana de ~23 ms solo ocupa una fracción de su span.
"""

import os
import sys
import time
import pickle
from contextlib import redirect_stdout
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly
from pymongo import MongoClient

from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import (
    project_path,
    save_json_stats,
    load_signal_file,
    resample_full_signal,
    stft_windows,
    spectrum_from_window,
    prb_fragmenter_exact,
    normalize_frag,
    _day_from_iso,
    _parse_float_safe,
)

WAVEFORMS_TESTBED = ["gaussian", "uniform", "const", "sine", "2tone", "sweep"]


def collect_clean_5g(collection, exclude_days=None):
    """Capturas con anotación 5G y SIN ninguna anotación de jamming.

    collect_candidates() no sirve aquí: selecciona por presencia de la etiqueta pedida,
    y 300 de las 456 capturas "5G" llevan también jamming. La clase limpia son las 156
    restantes.
    """
    exclude_days = set(exclude_days or [])
    projection = {
        "_id": 1,
        "metadata.global.core:sample_rate": 1,
        "metadata.global.core:datatype": 1,
        "metadata.captures": 1,
        "metadata.annotations": 1,
    }
    out = []
    for doc in collection.find({}, projection):
        meta = doc.get("metadata", {})
        g = meta.get("global", {})
        anns = [a for a in (meta.get("annotations") or []) if isinstance(a, dict)]
        caps = meta.get("captures", []) or []
        day = _day_from_iso((caps[0] if caps else {}).get("core:datetime"))
        if day and day in exclude_days:
            continue

        labels = {str(a.get("core:label", "")).strip().lower() for a in anns}
        if "5g" not in labels or "jamming" in labels:
            continue

        sr = _parse_float_safe(g.get("core:sample_rate")) or 1.0

        # Mismo criterio de BW ocupado que collect_candidates() para la clase 5G
        bw_hz = None
        for a in anns:
            if str(a.get("core:label", "")).strip().lower() != "5g":
                continue
            detail = a.get("signal:detail", {}) or {}
            bw_hz = _parse_float_safe(detail.get("bandwidth"))
            if bw_hz is None:
                lo = _parse_float_safe(a.get("core:freq_lower_edge"))
                hi = _parse_float_safe(a.get("core:freq_upper_edge"))
                if lo is not None and hi is not None and hi > lo:
                    bw_hz = hi - lo
            if bw_hz is not None:
                break
        if bw_hz is None:
            bw_ratio = 1.0
        else:
            r = bw_hz / sr if sr > 0 else 1.0
            bw_ratio = 1.0 if (r >= 0.95 or r <= 0) else max(0.0, min(1.0, r))

        out.append({
            "_id": str(doc["_id"]),
            "datatype": g.get("core:datatype"),
            "sig_rate": float(sr),
            "bw_ratio": float(bw_ratio),
        })
    return out


def jam_window(waveform, n, fs, t0_samples, f_center, bw, rng,
               sweep_period_s=1.0, tones=None):
    """Una ventana de jammer en banda base del receptor. Porta build_buffer() del testbed.

    t0_samples ancla la ventana al tiempo absoluto de la captura: el sweep del laboratorio
    recorre su span en sweep_period_s (BUFFER_SECONDS=1.0 en jam_waveform.py) y en bucle,
    así que cada ventana STFT ve el tramo del barrido que le toca, no el barrido entero.

    Para los jammers de ruido, el laboratorio no filtra: el ancho lo fija el sample rate
    del jammer más los filtros de interpolación del USRP. Se replica esa cadena generando
    el ruido a rate=bw y remuestreando a fs con resample_poly (polifásico, corte abrupto).
    La amplitud de salida es arbitraria: el escalado a JSR se hace después, midiendo.
    """
    t = (t0_samples + np.arange(n)) / fs
    if waveform in ("gaussian", "uniform"):
        frac = Fraction(fs / bw).limit_denominator(1024)
        n_low = int(np.ceil(n * frac.denominator / frac.numerator)) + 64
        if waveform == "gaussian":
            base = (rng.standard_normal(n_low) + 1j * rng.standard_normal(n_low)) / np.sqrt(2)
        else:
            base = rng.uniform(-1, 1, n_low) + 1j * rng.uniform(-1, 1, n_low)
        buf = resample_poly(base, up=frac.numerator, down=frac.denominator)[:n]
        buf = buf * np.exp(2j * np.pi * f_center * t)
    elif waveform == "const":
        # En el aire, la constante del testbed es un tono en la portadora del jammer
        buf = np.exp(2j * np.pi * f_center * t)
    elif waveform == "sine":
        buf = np.exp(2j * np.pi * tones[0] * t)
    elif waveform == "2tone":
        buf = 0.5 * (np.exp(2j * np.pi * tones[0] * t) + np.exp(2j * np.pi * tones[1] * t))
    elif waveform == "sweep":
        span = bw / 2.0
        pos = (t / sweep_period_s) % 1.0            # el buffer del lab se reproduce en bucle
        inst_freq = -span + 2.0 * span * pos        # linspace(-span, span) de build_buffer()
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs
        buf = np.exp(1j * phase) * np.exp(2j * np.pi * f_center * t)
    else:
        raise ValueError(f"Waveform desconocido: '{waveform}'")
    return buf.astype(np.complex64)


def frag_powers(frags):
    """Potencia media por PRB de una lista de fragmentos (2, N)."""
    return np.array([float(np.mean(f[0] ** 2 + f[1] ** 2)) for f in frags])


def synth_window(spec_x, cfg_grid, synth, rng, t0_samples):
    """Procesa una ventana: decide jammer, suma espectros y etiqueta cada PRB midiendo.

    Devuelve (frag, label, meta) por PRB; label None = fragmento descartado por ambiguo.
    """
    fs, nfft, scs, fragN, bw_hz = (cfg_grid[k] for k in
                                   ("fs", "nfft", "scs", "fragN", "bw_hz"))
    frags_x, n_prb = prb_fragmenter_exact(spec_x, fs, scs, nfft, fragN, bw_hz)
    Px = frag_powers(frags_x)
    Px_med = float(np.median(Px))
    if Px_med <= 0 or not np.isfinite(Px_med):
        return []

    # Normalización por ventana (norm_window_relative): divide cada fragmento por la raíz
    # de la potencia mediana por PRB de SU ventana. La etiqueta se define como potencia
    # relativa a la ventana, pero el modelo solo ve el fragmento aislado: sin esto, el
    # criterio que define la etiqueta no es computable desde la entrada (AUC ~0.6 en la
    # primera pasada de la etapa D; el detector trivial de potencia relativa daba 0.80).
    # La mediana sobre la ventana COMPUESTA es robusta al jammer (ocupa <=16 de 51 PRBs)
    # y es lo único disponible en inferencia, donde no existe la señal limpia.
    def norm_win(frags):
        if not cfg_grid.get("norm_window"):
            return frags
        med = float(np.median(frag_powers(frags)))
        if med <= 0 or not np.isfinite(med):
            return frags
        g = np.float32(1.0 / np.sqrt(med))
        return [(f * g).astype(np.float32) for f in frags]

    if rng.random() < float(synth["p_clean_window"]):
        return [(f, 0, {"waveform": "", "jsr_db": None, "jam_prbs": None})
                for f in norm_win(frags_x)]

    # Bloque de PRBs a jammear y su posición en frecuencia dentro del recorte
    waveform = str(rng.choice(synth["waveforms"]))
    choices = [c for c in synth["n_prb_jam_choices"] if c <= n_prb] or [1]
    n_jam = int(rng.choice(choices))
    start_prb = int(rng.integers(0, n_prb - n_jam + 1))
    df = fs / nfft
    bw_prb = 12.0 * scs
    start_bin = (nfft - n_prb * fragN) // 2
    f_lo = (start_bin + start_prb * fragN - nfft // 2) * df
    bw_jam = n_jam * bw_prb
    f_center = f_lo + bw_jam / 2.0
    tones = sorted(rng.uniform(f_lo + 0.05 * bw_jam, f_lo + 0.95 * bw_jam, size=2))

    jam = jam_window(waveform, nfft, fs, t0_samples, f_center, bw_jam, rng,
                     sweep_period_s=float(synth["sweep_period_s"]), tones=tones)
    w = np.hanning(nfft).astype(np.float32)
    spec_j = spectrum_from_window(jam, w, nfft)
    frags_j, _ = prb_fragmenter_exact(spec_j, fs, scs, nfft, fragN, bw_hz)
    Pj = frag_powers(frags_j)

    # Escala para el JSR pedido: potencia media del jammer en SUS PRBs (los que concentran
    # su energía, no todo el recorte) referida a la potencia mediana por PRB del 5G
    occ = Pj > Pj.max() * 1e-2
    Pj_occ = float(np.mean(Pj[occ])) if occ.any() else 0.0
    if Pj_occ <= 0:
        return []
    jsr_db = float(rng.uniform(*synth["jsr_db_range"]))
    s = np.sqrt(10.0 ** (jsr_db / 10.0) * Px_med / Pj_occ)

    th_jam = 10.0 ** (float(synth["th_jam_db"]) / 10.0)
    th_clean = 10.0 ** (float(synth["th_clean_db"]) / 10.0)
    meta = {"waveform": waveform, "jsr_db": round(jsr_db, 2),
            "jam_prbs": (start_prb, n_jam)}
    composites = norm_win([(frags_x[k] + np.float32(s) * frags_j[k]).astype(np.float32)
                           for k in range(n_prb)])
    out = []
    for k in range(n_prb):
        # Etiqueta con las potencias SIN normalizar: el factor de ventana es común a
        # todos los PRBs y no cambia el ratio
        ratio = (s ** 2) * Pj[k] / Px_med
        if ratio >= th_jam:
            out.append((composites[k], 1, meta))
        elif ratio <= th_clean:
            out.append((composites[k], 0, meta))
        else:
            out.append((composites[k], None, meta))  # ambiguo: falda de filtro o jammer marginal
    return out


def prepare_synth_dataset(config, train_split=0.80):
    synth = config["synth_jam"]
    rng = np.random.default_rng(int(synth.get("rng_seed", 1531)))

    fs = float(config["sample_rate"])
    nfft = int(config["nfft"])
    hop = int(config["hop"])
    scs = float(config["scs_hz"])
    fragN = int(config["fragment_size"])
    step = config.get("step", 1.0)
    bw_prb = 12.0 * scs
    if abs(bw_prb / (fs / nfft) - fragN) > 1e-3:
        raise ValueError(f"[CONFIG] bins/PRB={bw_prb / (fs / nfft):.6f} != fragment_size={fragN}")

    output_path = project_path(config["data_path"])
    os.makedirs(output_path, exist_ok=True)

    client = MongoClient("mongodb://mongo:27017")
    collection = client["signaldb"]["sigmf"]
    entries = collect_clean_5g(collection, exclude_days={"2023-03-01"})
    print(f"🔎 {len(entries)} capturas de 5G limpio (5G sin anotación de jamming)")
    if not entries:
        raise RuntimeError("No hay capturas de 5G limpio: revisa la conexión a Mongo")

    order = rng.permutation(len(entries))
    train_len = int(len(entries) * train_split)
    splits = [("train", [entries[i] for i in order[:train_len]]),
              ("val", [entries[i] for i in order[train_len:]])]
    print(f"📚 Split por señal: {train_len} train / {len(entries) - train_len} val")

    sum_r = sumsq_r = sum_i = sumsq_i = 0.0
    count = 0
    train_set, val_set = [], []
    frag_count = {name: {0: 0, 1: 0, "descartados": 0} for name, _ in splits}
    waveform_count = {wf: 0 for wf in synth["waveforms"]}
    max_windows = config.get("max_windows_per_signal")

    for name, subset in splits:
        target_set = train_set if name == "train" else val_set
        for sig in subset:
            sig_id = sig["_id"]
            try:
                raw = load_signal_file(f"/data/db/{sig_id}.sigmf-data", datatype=sig["datatype"])
                if raw is None:
                    continue
                max_samples = 20_000_000
                if len(raw) > max_samples:
                    start = int(rng.integers(0, len(raw) - max_samples))
                    raw = raw[start:start + max_samples]
                norm = resample_full_signal(raw, sig["sig_rate"], fs)
                if norm is None or len(norm) == 0 or not np.isfinite(norm).all():
                    print(f"⚠️ Señal {sig_id} vacía o con valores no finitos tras remuestrear")
                    continue

                # Recorte al BW ocupado, medido sobre el rate ORIGINAL (mismo criterio que
                # prepare_fragment_dataset). El jammer se coloca DENTRO de ese recorte:
                # jammear banda de guarda vacía enseñaría el problema equivocado.
                bw_hz = float(sig["bw_ratio"]) * float(sig["sig_rate"])
                n_prb_max = nfft // fragN
                n_prb_use = max(1, min(int(round(bw_hz / bw_prb)), n_prb_max))
                bw_hz = n_prb_use * bw_prb
                cfg_grid = {"fs": fs, "nfft": nfft, "scs": scs, "fragN": fragN,
                            "bw_hz": bw_hz,
                            "norm_window": bool(config.get("norm_window_relative", False))}

                # Solo ventanas COMPLETAS: con solape (hop < nfft) las últimas posiciones
                # de la STFT van rellenas de ceros y su potencia mediana no representa
                # nada físico (y la normalización por ventana las amplificaría)
                n_windows_total = max(1, (len(norm) - nfft) // hop + 1)
                if max_windows and n_windows_total > int(max_windows):
                    keep = set(rng.choice(n_windows_total, int(max_windows), replace=False).tolist())
                    n_kept = int(max_windows)
                else:
                    keep = None
                    n_kept = n_windows_total
                print(f"🧾 {name} id={sig_id} rate={sig['sig_rate'] / 1e6:.1f}M "
                      f"-> {n_prb_use}/{n_prb_max} PRBs útiles | "
                      f"{n_kept}/{n_windows_total} ventanas ({len(norm) / 1e6:.1f}M muestras)")

                for w_idx, (seg, w) in enumerate(stft_windows(norm, nfft=nfft, hop=hop)):
                    if w_idx >= n_windows_total:
                        break
                    if keep is not None and w_idx not in keep:
                        continue
                    spec_x = spectrum_from_window(seg, w, nfft)
                    results = synth_window(spec_x, cfg_grid, synth, rng, w_idx * hop)

                    # Tope de PRBs limpios por ventana: los limpios de una misma ventana
                    # son casi redundantes y sin tope aplastan a la clase jamming (32:1
                    # en la primera pasada). Los PRBs jammeados se guardan siempre todos.
                    clean_idx = [k for k, (_, lab, _) in enumerate(results) if lab == 0]
                    cap = synth.get("max_clean_prbs_per_window")
                    if cap and len(clean_idx) > int(cap):
                        keep_clean = set(rng.choice(clean_idx, int(cap), replace=False).tolist())
                    else:
                        keep_clean = set(clean_idx)

                    for prb_idx, (frag, label, meta) in enumerate(results):
                        if label is None:
                            frag_count[name]["descartados"] += 1
                            continue
                        if label == 0 and prb_idx not in keep_clean:
                            continue
                        target_set.append({
                            "id": sig_id, "prb": prb_idx, "signal": frag, "label": label,
                            "waveform": meta["waveform"], "jsr_db": meta["jsr_db"],
                        })
                        frag_count[name][label] += 1
                        if label == 1:
                            waveform_count[meta["waveform"]] += 1
                        if name == "train":
                            real, imag = frag[0], frag[1]
                            sum_r += real.sum();  sumsq_r += np.square(real).sum()
                            sum_i += imag.sum();  sumsq_i += np.square(imag).sum()
                            count += real.size
            except Exception as e:
                print(f"❌ Error con señal {sig_id}: {e}")
                continue

    if count > 1:
        mean_r = sum_r / count;  mean_i = sum_i / count
        std_r = np.sqrt((sumsq_r - count * mean_r ** 2) / (count - 1))
        std_i = np.sqrt((sumsq_i - count * mean_i ** 2) / (count - 1))
    else:
        mean_r = mean_i = std_r = std_i = 0.0

    if config.get("norm_fragments", False):
        for dataset in (train_set, val_set):
            for item in dataset:
                item["signal"] = normalize_frag(item["signal"], mean_r, std_r, mean_i, std_i)

    save_json_stats(config, step, fragN, fs, mean_r, std_r, mean_i, std_i)
    with open(os.path.join(output_path, f"train_dataset_step_{step}.pkl"), "wb") as f:
        pickle.dump(train_set, f)
    with open(os.path.join(output_path, f"val_dataset_step_{step}.pkl"), "wb") as f:
        pickle.dump(val_set, f)
    print(f"✅ Guardados {len(train_set)} fragmentos de train y {len(val_set)} de val en '{output_path}'")

    print("\n📊 Resumen (etiquetas medidas, no supuestas)")
    print(f"{'split':<7} {'5G':>8} {'jamming':>9} {'descartados':>12}")
    for name, _ in splits:
        c = frag_count[name]
        print(f"{name:<7} {c[0]:>8} {c[1]:>9} {c['descartados']:>12}")
    print("\n🎛️ Fragmentos de jamming por waveform del testbed")
    for wf, n in waveform_count.items():
        print(f"  {wf:<10} {n}")


if __name__ == "__main__":
    config_rel = sys.argv[1] if len(sys.argv) > 1 else \
        "NATWORK/scripts/src/utils/config/config_lab_synth.yaml"
    print(f"⚙️  Config: {config_rel}")
    config = load_config(config_rel)
    step = config["step"]
    results_dir = project_path(config["results_path"])
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, f"generate_synth_dataset_step_{step}.log")
    print(f"\n Archivo de log guardado en: {log_path}")
    start_time = time.time()
    with open(log_path, "w") as f:
        with redirect_stdout(f):
            prepare_synth_dataset(config)
            print(f"\n🕒 Tiempo total de ejecución: {time.time() - start_time:.2f} segundos")
