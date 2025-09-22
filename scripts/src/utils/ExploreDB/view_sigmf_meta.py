#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
from typing import Any, Dict, List, Tuple, Union
from datetime import datetime
from collections import Counter
from copy import deepcopy
from pymongo import MongoClient
from bson import ObjectId

# Usa tu util de config para rutas (results_path, etc.)
from NATWORK.scripts.src.utils.config import load_config


# ============ UTILIDADES DE RUTA / SALIDA ============

def project_path(relative: str) -> str:
    return os.path.join(os.environ.get("PROJECT_ROOT", "."), relative)

def make_out_dir(config: Dict[str, Any], sub="META"):
    base = project_path(config.get("results_path", "NATWORK/scripts/results"))
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(base, f"{sub}_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    return out_dir

def save_json(obj: Any, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def save_text(lines: List[str], path: str):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line.rstrip("\n") + "\n")


# ============ EXTRACCIÓN Y FLATTEN DE CLAVES ============

def type_name(x: Any) -> str:
    if x is None: return "null"
    if isinstance(x, bool): return "bool"
    if isinstance(x, int): return "int"
    if isinstance(x, float): return "float"
    if isinstance(x, str): return "str"
    if isinstance(x, list): return "list"
    if isinstance(x, dict): return "dict"
    return type(x).__name__

def flatten_keys(d: Any, prefix: str = "") -> List[Tuple[str, str]]:
    """
    Aplana un dict/list a pares (keypath, typename).
    - Diccionarios: clave compuesta "a.b.c"
    - Listas: usamos '[]' para indicar lista; no expandimos todos los índices para no generar miles de paths.
    """
    results: List[Tuple[str, str]] = []
    if isinstance(d, dict):
        for k, v in d.items():
            new_prefix = f"{prefix}.{k}" if prefix else str(k)
            results.extend(flatten_keys(v, new_prefix))
    elif isinstance(d, list):
        # Marcamos que es lista y miramos un ejemplo (si existe)
        key = f"{prefix}[]"
        results.append((key, "list"))
        if d:
            # Unión de claves de los dicts de la lista (si son dicts)
            if all(isinstance(x, dict) for x in d):
                # Tomamos algunas muestras para no explotar si la lista es enorme
                sample_elems = d[: min(3, len(d))]
                merged: Dict[str, Any] = {}
                for elem in sample_elems:
                    if isinstance(elem, dict):
                        for kk, vv in elem.items():
                            merged.setdefault(kk, vv)
                for kk, vv in merged.items():
                    results.extend(flatten_keys(vv, f"{prefix}[].{kk}"))
            else:
                # Si no son dicts, solo anotamos el tipo de los primeros
                for i, elem in enumerate(d[:3]):
                    results.append((f"{prefix}[{i}]", type_name(elem)))
    else:
        results.append((prefix, type_name(d)))
    return results


# ============ LECTURA DE MONGO O FICHERO ============

def fetch_from_mongo(uri: str, db: str, col: str,
                     pick_by_id: Union[str, None] = None,
                     label_regex: Union[str, None] = None) -> Dict[str, Any]:
    """
    Devuelve el documento completo de Mongo (no solo metadata).
    - pick_by_id: si se indica, busca por _id exacto (string de ObjectId).
    - label_regex: si se indica, elige uno aleatorio con esa etiqueta (case-insensitive).
    - si ambos son None: coge uno aleatorio de la colección.
    """
    client = MongoClient(uri)
    collection = client[db][col]

    if pick_by_id:
        doc = collection.find_one({"_id": pick_by_id})
        if not doc:
            raise ValueError(f"No se encontró documento con _id='{pick_by_id}'")
        return doc

    import random

    query = {}
    if label_regex:
        query = {
            "metadata.annotations": {
                "$elemMatch": {
                    "core:label": {"$regex": label_regex, "$options": "i"}
                }
            }
        }

    # Muestreamos alguno
    total = collection.count_documents(query or {})
    if total == 0:
        raise ValueError("No hay documentos que cumplan el filtro.")
    skip = random.randint(0, max(0, total - 1))
    cursor = collection.find(query or {}).skip(skip).limit(1)
    doc = next(cursor, None)
    if not doc:
        raise RuntimeError("Cursor vacío tras muestreo aleatorio.")
    return doc

def fetch_random_by_day_and_labels(
    uri: str,
    db: str,
    col: str,
    day_yyyy_mm_dd: str,
    labels: List[str],
) -> Dict[str, Any]:
    """
    Devuelve un documento aleatorio cuyo metadata cumple:
      - Alguna anotación con core:label en 'labels'
      - Alguna captura con core:datetime que empiece por 'YYYY-MM-DD'
    """
    client = MongoClient(uri)
    collection = client[db][col]

    pipeline = [
        {
            "$match": {
                "$and": [
                    {  # al menos una anotación con una de las labels
                        "metadata.annotations": {
                            "$elemMatch": {
                                "core:label": {"$in": list(labels)}
                            }
                        }
                    },
                    {  # al menos una captura en ese día
                        "metadata.captures": {
                            "$elemMatch": {
                                "core:datetime": {"$regex": f"^{day_yyyy_mm_dd}"}
                            }
                        }
                    },
                ]
            }
        },
        {"$sample": {"size": 1}},
    ]

    docs = list(collection.aggregate(pipeline))
    if not docs:
        raise ValueError(
            f"No hay documentos para día={day_yyyy_mm_dd} con labels={labels}"
        )
    return docs[0]


def load_meta_from_file(path: str) -> Dict[str, Any]:
    """
    Carga un archivo .sigmf / .sigmf-meta (JSON).
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No existe el fichero: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============ RESUMENES ÚTILES DEL SIGMF ============

def summarize_sigmf(metadata: Dict[str, Any]) -> List[str]:
    """
    Devuelve líneas de resumen de campos típicos SigMF.
    """
    lines: List[str] = []
    if not isinstance(metadata, dict):
        return ["(metadata no es un dict)"]

    global_md = metadata.get("global", {})
    captures = metadata.get("captures", [])
    annotations = metadata.get("annotations", [])

    sr   = global_md.get("core:sample_rate")
    dt   = global_md.get("core:datatype")
    hw   = global_md.get("core:hw")
    desc = global_md.get("core:description")

    lines.append("=== RESUMEN SIGMF ===")
    lines.append(f"global.core:sample_rate: {sr}")
    lines.append(f"global.core:datatype   : {dt}")
    lines.append(f"global.core:hw         : {hw}")
    lines.append(f"global.core:description: {desc}")
    lines.append(f"captures: {len(captures)}   | annotations: {len(annotations)}")

    # Captures (algunos campos típicos)
    if captures:
        c0 = captures[0]
        lines.append("\n-- capture[0] --")
        for k in ["core:sample_start", "core:frequency", "core:datetime", "core:global_index"]:
            if k in c0:
                lines.append(f"{k}: {c0.get(k)}")

    # Labels y comentarios
    if annotations:
        labels = [ann.get("core:label") for ann in annotations if ann.get("core:label")]
        comments = [ann.get("core:comment") for ann in annotations if ann.get("core:comment")]
        lines.append("\n-- labels/annotations --")
        lines.append(f"labels únicos: {sorted(set(labels))}")
        lines.append(f"conteo labels : {dict(Counter(labels))}")
        # sample_count por anotación (si existe)
        sc_vals = [ann.get("core:sample_count") for ann in annotations if ann.get("core:sample_count") is not None]
        if sc_vals:
            try:
                sc_vals_num = [float(x) for x in sc_vals]
                lines.append(f"sample_count (min/max): {min(sc_vals_num)} / {max(sc_vals_num)}")
            except Exception:
                pass
        # mostramos un comentario de ejemplo
        if comments:
            lines.append(f"ejemplo comment: {comments[0][:120]}{'...' if len(comments[0])>120 else ''}")

    # Top-level keys
    lines.append("\n-- top-level keys en metadata --")
    lines.append(", ".join(metadata.keys()))

    return lines


# ============ MAIN ============

def main():
    """
    CONFIGURACIÓN: ajusta estos valores y ejecuta con tu .sh (sin flags).
    """
    # --- Filtro específico que quieres ahora ---
    TARGET_DAY = "2023-11-06"         # <-- cambia el día aquí (YYYY-MM-DD)
    TARGET_LABELS = ["Jamming", "jamming"]

    # --- MODO: "mongo" o "file" ---
    MODE = "mongo"   # "mongo" para DB, "file" para leer un .sigmf/.sigmf-meta del disco

    # --- Parámetros Mongo ---
    MONGO_URI = "mongodb://mongo:27017"
    DB_NAME   = "signaldb"
    COL_NAME  = "sigmf"

    # Si conoces un _id exacto, ponlo aquí (string). Si None, tomará aleatorio según filtro
    PICK_BY_ID = None      # e.g. "66b0c9e9e4b0a6d1cf39b1a2"
    # Para elegir aleatorio por etiqueta (case-insensitive). Ej: r"^(5G|jamming)$" o solo r"^jamming$"
    LABEL_REGEX = r"^(Jamming|jamming)$"   # o None para cualquier doc

    # --- Parámetros de fichero ---
    # Si MODE=="file", pon ruta directa; o deja None y pon DOC_ID para construir /data/db/<DOC_ID>.sigmf-meta
    FILE_PATH = None
    DOC_ID_FOR_FILE = None   # e.g. "66b0c9e9e4b0a6d1cf39b1a2"

    # Carga config para rutas de salida
    config = load_config("NATWORK/scripts/src/utils/config/config.yaml")
    out_dir = make_out_dir(config, sub="META")

    # 1) Cargar metadata
    meta: Dict[str, Any]
    origin_tag = ""

    if MODE == "mongo":
        if PICK_BY_ID:
            # Si das un _id concreto, priorízalo
            client = MongoClient(MONGO_URI)
            try:
                oid = ObjectId(PICK_BY_ID)
            except Exception:
                raise ValueError(f"PICK_BY_ID no es un ObjectId válido: {PICK_BY_ID}")
            full_doc = client[DB_NAME][COL_NAME].find_one({"_id": oid})
            if not full_doc:
                raise ValueError(f"No se encontró documento con _id='{PICK_BY_ID}'")
        else:
            # Aleatorio por día y labels (Jamming/jamming)
            full_doc = fetch_random_by_day_and_labels(
                uri=MONGO_URI,
                db=DB_NAME,
                col=COL_NAME,
                day_yyyy_mm_dd=TARGET_DAY,
                labels=TARGET_LABELS,
            )

        origin_tag = f"mongo_{full_doc.get('_id')}"
        # --- _id como string y guardado del doc completo ---
        doc_id = str(full_doc.get("_id"))
        origin_tag = f"mongo_{doc_id}"

        full_doc_copy = deepcopy(full_doc)
        full_doc_copy["_id"] = doc_id  # ObjectId -> str para JSON
        json_out_full = os.path.join(out_dir, f"mongo_full_doc_{doc_id}.json")
        save_json(full_doc_copy, json_out_full)
        print(f"_id del documento: {doc_id}")
        print(f"💾 Documento completo guardado en: {json_out_full}")

        # Tu colección suele tener el JSON SigMF en la clave 'metadata'
        meta = full_doc.get("metadata", full_doc)  # fallback por si ya está plano
    elif MODE == "file":
        if FILE_PATH is None:
            if not DOC_ID_FOR_FILE:
                raise ValueError("En modo 'file' debes definir FILE_PATH o DOC_ID_FOR_FILE.")
            # Ruta típica donde montas los .sigmf-meta
            candidate = f"/data/db/{DOC_ID_FOR_FILE}.sigmf-meta"
            if not os.path.isfile(candidate):
                # probar .sigmf también
                candidate2 = f"/data/db/{DOC_ID_FOR_FILE}.sigmf"
                if os.path.isfile(candidate2):
                    candidate = candidate2
                else:
                    raise FileNotFoundError(f"No se encontró {candidate} ni {candidate2}")
            FILE_PATH = candidate
        origin_tag = f"file_{os.path.basename(FILE_PATH)}"
        meta = load_meta_from_file(FILE_PATH)
    else:
        raise ValueError("MODE debe ser 'mongo' o 'file'.")

    # 2) Guardar JSON bonito (metadata completo)
    json_out = os.path.join(out_dir, f"sigmf_metadata_{origin_tag}.json")
    save_json(meta, json_out)

    # 3) Resumen por consola (y a .txt)
    lines = summarize_sigmf(meta)
    txt_out = os.path.join(out_dir, f"summary_{origin_tag}.txt")
    save_text(lines, txt_out)

    print("\n".join(lines))
    print(f"\n💾 Metadata completa guardada en: {json_out}")
    print(f"💾 Resumen guardado en: {txt_out}")

    # 4) Claves aplanadas (para ver “qué campos usamos” y su tipo)
    flat = flatten_keys(meta, prefix="metadata")
    flat_sorted = sorted(flat, key=lambda x: x[0])
    keys_txt = [f"{k} :: {t}" for (k, t) in flat_sorted]
    keys_out = os.path.join(out_dir, f"metadata_keys_{origin_tag}.txt")
    save_text(keys_txt, keys_out)
    print(f"💾 Lista de claves/Tipos guardada en: {keys_out}")

if __name__ == "__main__":
    main()
