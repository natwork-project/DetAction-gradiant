# -*- coding: utf-8 -*-

import os
import matplotlib
matplotlib.use("Agg")  # headless para docker
import matplotlib.pyplot as plt
import numpy as np
from pymongo import MongoClient
from collections import Counter
from datetime import datetime
import re  # [NEW] para el regex del comentario "5G + jamming"

from NATWORK.scripts.src.utils.config import load_config

def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def safe_get(d, path, default=None):
    cur = d
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur

def first(lst, default=None):
    return lst[0] if isinstance(lst, list) and len(lst) > 0 else default

def extract_rows(doc, allowed_labels=None):
    rows = []
    annotations = safe_get(doc, "metadata.annotations", [])
    captures = safe_get(doc, "metadata.captures", [])
    cap0 = first(captures, {}) or {}

    # Campos globales
    global_sr = safe_get(doc, "metadata.global.core:sample_rate")
    global_dt = safe_get(doc, "metadata.global.core:datatype")
    global_sc = safe_get(doc, "metadata.global.core:sample_count")

    # Campos de la primera captura (si existe)
    cap_freq = cap0.get("core:frequency")
    cap_dt   = cap0.get("core:datetime")

    if not isinstance(annotations, list) or len(annotations) == 0:
         if allowed_labels is None:
            rows.append({
                "_id": str(doc.get("_id", "")),
                "label": None,
                "comment": None,
                "sample_rate": global_sr,
                "sample_count": global_sc,
                "datatype": global_dt,
                "cap_frequency": cap_freq,
                "cap_datetime": cap_dt,
                # placeholders de annotation
                "ann_sample_start": None,
                "ann_freq_lo": None,
                "ann_freq_hi": None,
                "ann_bw": None,
                "mod_class": None,
                "standard": None,
                "sig_type": None,
                "duplexing": None,
            })
            return rows

    for ann in annotations:
        lbl = ann.get("core:label")
        if allowed_labels is not None and lbl not in allowed_labels:
            continue  # ⬅️ DESCARTAR LTE u otras

        ann_lo = ann.get("core:freq_lower_edge")
        ann_hi = ann.get("core:freq_upper_edge")

        # 1) BW por edges (upper - lower)
        edge_bw = None
        try:
            if ann_lo is not None and ann_hi is not None:
                edge_bw = float(ann_hi) - float(ann_lo)
                if not np.isfinite(edge_bw) or edge_bw <= 0:
                    edge_bw = None
        except Exception:
            edge_bw = None

        detail = ann.get("signal:detail", {}) or {}

        # 2) BW por detail.bandwidth (asume Hz)
        detail_bw = detail.get("bandwidth")
        try:
            if detail_bw is not None and str(detail_bw).strip() != "":
                detail_bw = float(detail_bw)  # asumiendo Hz
            else:
                detail_bw = None
        except Exception:
            detail_bw = None

        # 3) Preferencia: detail primero, fallback a edges
        ann_bw = detail_bw if detail_bw is not None else edge_bw
        bw_src = "detail" if detail_bw is not None else ("edges" if edge_bw is not None else None)

        rows.append({
            "_id": str(doc.get("_id", "")),
            "label": lbl,
            "comment": ann.get("core:comment"),
            "sample_rate": global_sr,
            "sample_count": ann.get("core:sample_count", global_sc),
            "datatype": global_dt,
            "cap_frequency": cap_freq,
            "cap_datetime": cap_dt,
            "ann_sample_start": ann.get("core:sample_start"),
            "ann_freq_lo": ann_lo,
            "ann_freq_hi": ann_hi,
            "ann_bw": ann_bw,
            "ann_bw_source": bw_src,
            "mod_class": detail.get("mod_class"),
            "standard": detail.get("standard"),
            "sig_type": detail.get("type"),
            "duplexing": detail.get("duplexing"),
        })
    return rows

def plot_counts_by_day(date_strings, title, path):
    """Bar chart de nº de elementos por día (YYYY-MM-DD)."""
    from collections import Counter
    days = []
    for s in date_strings:
        if not s:
            continue
        # Formato SigMF suele ser ISO: 2024-07-18T11:53:39.946297Z
        day = str(s)[:10]
        # Validación mínima
        if len(day) == 10 and day[4] == "-" and day[7] == "-":
            days.append(day)
    if not days:
        return
    counts = Counter(days)
    items = sorted(counts.items())  # por fecha
    labels = [d for d, _ in items]
    vals = [c for _, c in items]

    # Ajusta ancho según nº de días
    width = max(9, int(len(labels) * 0.4))
    plt.figure(figsize=(width, 5))
    plt.bar(labels, vals)
    plt.xticks(rotation=75)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def make_out_dir(config, sub="EDA"):
    base = project_path(config.get("results_path", "NATWORK/scripts/results"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base, f"{sub}_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def plot_hist(values, title, path, bins=50, log=False):
    values = [v for v in values if v is not None]
    if not values: return
    plt.figure(figsize=(8,5))
    plt.hist(values, bins=bins)
    if log: plt.yscale("log")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def plot_bar(counter, title, path, top=None, rotate=0):
    if not counter: return
    items = counter.most_common(top)
    labels, counts = zip(*items)
    plt.figure(figsize=(9,5))
    plt.bar(labels, counts)
    plt.xticks(rotation=rotate)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def plot_hexbin(x_vals, y_vals, title, path, gridsize=60, log_c=True, xlabel="", ylabel=""):
    x = [float(v) for v in x_vals if v is not None]
    y = [float(v) for v in y_vals if v is not None]
    if not x or not y or len(x) != len(y): return
    import numpy as np
    mask = np.isfinite(np.array(x)) & np.isfinite(np.array(y))
    x = np.array(x)[mask]; y = np.array(y)[mask]
    if x.size == 0 or y.size == 0: return

    plt.figure(figsize=(7, 6))
    hb = plt.hexbin(x, y, gridsize=gridsize, bins=('log' if log_c else None))
    plt.xlabel(xlabel or "x")
    plt.ylabel(ylabel or "y")
    plt.title(title)
    cb = plt.colorbar(hb)
    cb.set_label("Nº de señales" + (" (log)" if log_c else ""))
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def coverage_by_label(rows, labels_of_interest, source=None):
    """
    Cuenta, por label, cuántas anotaciones tienen ancho de banda.
    - source=None       -> cuenta si r['ann_bw'] no es None (cualquier origen)
    - source='detail'   -> solo si r['ann_bw_source']=='detail'
    - source='edges'    -> solo si r['ann_bw_source']=='edges'
    Devuelve (tot, have) como dicts por label.
    """
    tot = {lbl: 0 for lbl in labels_of_interest}
    have = {lbl: 0 for lbl in labels_of_interest}
    for r in rows:
        lbl = r.get("label")
        if lbl not in tot:
            continue
        tot[lbl] += 1
        if source is None:
            if r.get("ann_bw") is not None:
                have[lbl] += 1
        else:
            if r.get("ann_bw_source") == source:
                have[lbl] += 1
    return tot, have

def print_coverage(tot, have, header):
    print(f"\n=== {header} ===")
    for lbl in tot.keys():
        t, h = tot[lbl], have[lbl]
        pct = (100.0 * h / t) if t > 0 else 0.0
        print(f"{lbl:8s}: {h}/{t}  ({pct:.1f}%)")

def plot_coverage_stacked(tot, have, title, path):
    import numpy as np
    labels = list(tot.keys())
    present = np.array([have[l] for l in labels], dtype=float)
    missing = np.array([tot[l] - have[l] for l in labels], dtype=float)

    x = np.arange(len(labels))
    plt.figure(figsize=(8,5))
    plt.bar(x, present, label="con bandwidth")
    plt.bar(x, missing, bottom=present, label="sin bandwidth")
    plt.xticks(x, labels, rotation=0)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def day_from_iso(s):
    """Extrae 'YYYY-MM-DD' de una fecha ISO (o None)."""
    if not s:
        return None
    day = str(s)[:10]
    if len(day) == 10 and day[4] == "-" and day[7] == "-":
        return day
    return None

def coverage_by_day_docs(rows):
    """
    Cobertura por día a nivel de DOCUMENTO (sigmf-meta).
    - Para cada _id (doc), usa el día de cap_datetime (capture[0]) y
      marca has_bw=True si alguna anotación del doc tiene ann_bw.
    Devuelve dos dicts: tot_by_day, have_by_day.
    """
    per_doc = {}  # _id -> {"day": "YYYY-MM-DD", "has_bw": bool}
    for r in rows:
        doc_id = r.get("_id")
        day = day_from_iso(r.get("cap_datetime"))
        if not doc_id or not day:
            continue
        if doc_id not in per_doc:
            per_doc[doc_id] = {"day": day, "has_bw": False}
        # si alguna anotación trae bandwidth, el doc pasa a "present"
        if r.get("ann_bw") is not None:
            per_doc[doc_id]["has_bw"] = True

    tot_by_day = {}
    have_by_day = {}
    for doc in per_doc.values():
        d = doc["day"]
        tot_by_day[d] = tot_by_day.get(d, 0) + 1
        if doc["has_bw"]:
            have_by_day[d] = have_by_day.get(d, 0) + 1
    return tot_by_day, have_by_day

def plot_coverage_by_day_stacked(tot_by_day, have_by_day, title, path):
    """Barras apiladas por día: con bandwidth (present) vs sin (missing)."""
    if not tot_by_day:
        return
    # orden cronológico
    days = sorted(tot_by_day.keys())
    present = [have_by_day.get(d, 0) for d in days]
    missing = [tot_by_day[d] - have_by_day.get(d, 0) for d in days]

    # ancho dinámico según nº de días
    width = max(9, int(len(days) * 0.4))
    x = np.arange(len(days))

    plt.figure(figsize=(width, 5))
    plt.bar(x, present, label="con bandwidth")
    plt.bar(x, missing, bottom=present, label="sin bandwidth")
    plt.xticks(x, days, rotation=75)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

# ============================
# [NEW] Timeline split por comentario "5G + jamming"
# ============================
def plot_counts_by_day_jamming_split(rows, title, path):
    """
    Genera barras apiladas por día SOLO para jamming/Jamming,
    separando:
      - base (azul): anotaciones SIN comentario de '5G + jamming'
      - top  (naranja): anotaciones CON comentario que cumple el patrón.

    El patrón es robusto a espacios y mayúsculas:
      ^(real 5g signal mixed with jamming | 5g + jamming)
    """
    # Patrón robusto (insensible a mayúsculas y espacios); incluye "5g + jamming"
    # y "real 5g signal mixed with jamming"
    pattern = re.compile(
        r"^(real\s*5g\s*signal\s*mixed\s*with\s*jamming|5g\s*\+\s*jamming)",
        re.IGNORECASE
    )

    counts_match = Counter()   # CON comentario "5G + jamming"
    counts_nomatch = Counter() # SIN ese comentario

    for r in rows:
        lbl = (r.get("label") or "")
        # Solo procesamos jamming (aunque rows ya vengan filtradas)
        if str(lbl).strip().lower() != "jamming":
            continue

        day = day_from_iso(r.get("cap_datetime"))
        if not day:
            continue

        comment = str(r.get("comment") or "")
        if pattern.search(comment):
            counts_match[day] += 1
        else:
            counts_nomatch[day] += 1

    if not counts_match and not counts_nomatch:
        return

    # Eje X: todos los días presentes en cualquiera de los dos contadores
    days = sorted(set(counts_match.keys()) | set(counts_nomatch.keys()))
    vals_nomatch = [counts_nomatch.get(d, 0) for d in days]
    vals_match   = [counts_match.get(d, 0)   for d in days]

    # Ancho dinámico
    width = max(9, int(len(days) * 0.4))
    x = np.arange(len(days))

    plt.figure(figsize=(width, 5))
    # Base: SIN comentario "5G + jamming"
    plt.bar(x, vals_nomatch, label="jamming sin '5G + jamming'", zorder=2)
    # Encima: CON comentario
    plt.bar(x, vals_match, bottom=vals_nomatch, label="jamming con '5G + jamming'", zorder=2)

    plt.xticks(x, days, rotation=75)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def main():
    # ⚙️ Configuración fija aquí (sin CLI)
    mongo_uri = "mongodb://mongo:27017"
    db_name = "signaldb"
    col_name = "sigmf"
    labels_filter = {"Jamming", "jamming"}   # Ej: ["5G","jamming"] o None para todo
    limit = 0              # 0 = sin límite

    config = load_config("NATWORK/scripts/src/utils/config/config.yaml")
    out_dir = make_out_dir(config)

    client = MongoClient(mongo_uri)
    col = client[db_name][col_name]

    query = {}
    if labels_filter:
        query = {"metadata.annotations.core:label": {"$in": list(labels_filter)}}

    projection = {
        "_id": 1,
        "metadata.annotations": 1,
        "metadata.captures": 1,
        "metadata.global.core:sample_rate": 1,
        "metadata.global.core:datatype": 1,
        "metadata.global.core:sample_count": 1,
    }

    cursor = col.find(query, projection)
    if limit > 0:
        cursor = cursor.limit(limit)

    rows = []
    for doc in cursor:
       rows.extend(extract_rows(doc, allowed_labels=labels_filter))

    print(f"📦 Filas generadas: {len(rows)}")
    if not rows:
        return

    # Extraer listas
    labels = [r["label"] for r in rows if r["label"]]
    datatypes = [r["datatype"] for r in rows if r["datatype"]]
    sample_rates = [float(r["sample_rate"]) for r in rows if r["sample_rate"]]
    sample_counts = [float(r["sample_count"]) for r in rows if r["sample_count"]]
    cap_freqs   = [float(r["cap_frequency"]) for r in rows if r.get("cap_frequency") is not None]
    ann_bws     = [float(r["ann_bw"]) for r in rows if r.get("ann_bw") is not None]
    mod_classes = [r["mod_class"] for r in rows if r.get("mod_class")]
    standards   = [r["standard"] for r in rows if r.get("standard")]
    sig_types   = [r["sig_type"] for r in rows if r.get("sig_type")]
    duplexings  = [r["duplexing"] for r in rows if r.get("duplexing")]
    cap_dates   = [r["cap_datetime"] for r in rows if r.get("cap_datetime")]

    # Resúmenes por consola
    print("\n=== RESUMEN ===")
    print("Labels:", Counter(labels))
    print("Datatypes:", Counter(datatypes))
    if sample_rates: print("Sample Rate min/max:", min(sample_rates), max(sample_rates))
    if sample_counts: print("Sample Count min/max:", min(sample_counts), max(sample_counts))

    # Gráficos básicos
    plot_bar(Counter(labels), "Conteo por label", os.path.join(out_dir,"count_by_label.png"), rotate=45)
    plot_bar(Counter(datatypes), "Conteo por datatype", os.path.join(out_dir,"count_by_datatype.png"), rotate=45)
    plot_hist(sample_rates, "Histograma sample_rate", os.path.join(out_dir,"hist_sample_rate.png"))
    plot_hist(sample_counts, "Histograma sample_count (log)", os.path.join(out_dir,"hist_sample_count_logY.png"), log=True)
    # 2D: sample_count vs sample_rate (hexbin)
    plot_hexbin(
        sample_rates, sample_counts,
        "sample_count vs sample_rate (hexbin)",
        os.path.join(out_dir, "hexbin_sr_vs_sc.png"),
        gridsize=60, log_c=True,
        xlabel="global.core:sample_rate (Hz)", ylabel="annotation.core:sample_count (#)"
    )

    # Ancho de banda de anotación (Hz)
    plot_hist(ann_bws, "Histograma annotation bandwidth (freq_hi - freq_lo)", os.path.join(out_dir, "hist_annotation_bw.png"), bins=60)

    # ============================
    # [NEW] Timeline apilado por día, separando jamming con/sin comentario "5G + jamming"
    # ============================
    plot_counts_by_day_jamming_split(
        rows,
        title="Capturas por día (solo jamming) — dividido por comentario '5G + jamming'",
        path=os.path.join(out_dir, "counts_by_day_jamming_split.png")
    )

    # [CHANGED] Opcional: si prefieres mantener también el timeline simple (solo jamming, sin split),
    # descomenta esta línea:
    # plot_counts_by_day(cap_dates, "Capturas por día (solo jamming)", os.path.join(out_dir, "counts_by_day.png"))

    # 2D extra: sample_count vs capture_frequency (hexbin)
    plot_hexbin(
        cap_freqs, sample_counts,
        "sample_count vs capture.core:frequency (hexbin)",
        os.path.join(out_dir, "hexbin_sc_vs_capfreq.png"),
        gridsize=60, log_c=True,
        xlabel="capture.core:frequency (Hz)", ylabel="annotation.core:sample_count (#)"
    )

    # Cobertura global (cualquier origen)
    tot_any, have_any = coverage_by_label(rows, list({"Jamming","jamming"}), source=None)  # [CHANGED] asegura labels
    print_coverage(tot_any, have_any, "Cobertura de bandwidth (ANY source)")

    # Guardar a TXT
    cov_path = os.path.join(out_dir, "bandwidth_coverage.txt")
    with open(cov_path, "w", encoding="utf-8") as f:
        def dump_block(title, tot, have):
            f.write(f"{title}\n")
            for lbl in list({"Jamming","jamming"}):
                t, h = tot.get(lbl, 0), have.get(lbl, 0)
                pct = (100.0 * h / t) if t > 0 else 0.0
                f.write(f"{lbl:8s}: {h}/{t}  ({pct:.1f}%)\n")
            f.write("\n")
        dump_block("Cobertura de bandwidth (ANY source)", tot_any, have_any)

    # Cobertura por día a nivel de documento (sigmf-meta)
    tot_day, have_day = coverage_by_day_docs(rows)

    # TXT opcional con el desglose por día
    cov_day_txt = os.path.join(out_dir, "bandwidth_coverage_by_day.txt")
    with open(cov_day_txt, "w", encoding="utf-8") as f:
        f.write("Cobertura de bandwidth por día (a nivel de documento)\n")
        for d in sorted(tot_day.keys()):
            t = tot_day[d]
            h = have_day.get(d, 0)
            pct = (100.0 * h / t) if t > 0 else 0.0
            f.write(f"{d}: {h}/{t}  ({pct:.1f}%)\n")

    # Gráfico apilado por día (documentos con/sin bandwidth)
    plot_coverage_by_day_stacked(
        tot_day, have_day,
        "Cobertura de bandwidth por día (documentos)",
        os.path.join(out_dir, "bandwidth_coverage_by_day.png")
    )

    print(f"💾 Cobertura guardada en: {cov_path}")
    print(f"✅ Resultados guardados en: {out_dir}")

if __name__ == "__main__":
    main()
