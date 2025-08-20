from pymongo import MongoClient
import numpy as np
from bson import ObjectId
import os

MONGO_URI = "mongodb://mongo:27017"
DB_NAME = "signaldb"
COLLECTION_NAME = "sigmf"

def safe_int(val):
    try:
        return int(val)
    except:
        return -1

def load_signal_file(path: str, datatype: str) -> np.ndarray:
    print(f"Intentando cargar: {path} | Datatype: {datatype}")
    try:
        if datatype in ["cf32", "cf32_le", "cf32le"]:
            # Ya es complex64, pero por si acaso forzamos el tipo
            return np.fromfile(path, dtype=np.complex64).astype(np.complex64)
        elif datatype in ["cf64", "cf64_le"]:
            # Convertimos de complex128 a complex64 para ahorrar RAM
            return np.fromfile(path, dtype=np.complex128).astype(np.complex64)
        elif datatype in ["int16", "i16"]:
            raw = np.fromfile(path, dtype=np.int16)
            # Convertimos el array complejo a complex64 explícitamente
            return (raw[::2] + 1j * raw[1::2]).astype(np.complex64)
        else:
            print(f"❌ Tipo de dato no soportado: {datatype}")
            return None
    except Exception as e:
        print(f"❌ Error loading {path}: {e}")
        return None

def main():
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    projection = {
        "_id": 1,
        "metadata.annotations.core:sample_count": 1,
        "metadata.annotations.core:label": 1
    }

    cursor = collection.find({}, projection)

    # Solo guardamos señales 5G o jamming
    rows = []
    for doc in cursor:
        sig_id = str(doc["_id"])
        annotations = doc.get("metadata", {}).get("annotations", [])
        if isinstance(annotations, list) and len(annotations) > 0:
            label = annotations[0].get("core:label", "N/A")
            sample_count = annotations[0].get("core:sample_count", "N/A")
        elif isinstance(annotations, dict):
            label = annotations.get("core:label", "N/A")
            sample_count = annotations.get("core:sample_count", "N/A")
        else:
            label = "N/A"
            sample_count = "N/A"
        # Filtramos solo las que son 5G o jamming
        if str(label).strip().lower() in ["5g", "jamming"]:
            rows.append((label, sig_id, sample_count))

    # Ordenamos por sample_count ascendente
    rows_sorted = sorted(rows, key=lambda x: safe_int(x[2]))

    # Imprimimos tabla
    print(f"{'Label':<10}{'ID':<30}{'Sample count'}")
    print("-" * 60)
    for label, sig_id, sample_count in rows_sorted:
        print(f"{label:<10}{sig_id:<30}{sample_count}")

    # Estadísticas finales
    total = len(rows)
    count_5g = sum(1 for label, _, _ in rows if str(label).strip().lower() == "5g")
    count_jamming = sum(1 for label, _, _ in rows if str(label).strip().lower() == "jamming")

    print("\nResumen:")
    print(f"  Total de señales (solo 5G y jamming): {total}")
    print(f"  Señales 5G: {count_5g}")
    print(f"  Señales Jamming: {count_jamming}")


def load_specific_signals():
    """Carga manualmente ciertas señales para probarlas en memoria."""
    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    sig_ids = [
        "63ff6a2305d30049adb87e92",
        "654509a03f0ce5ffcc900bba",
        "654510905d76fbe03b317c5a",
        "65450a72e8b0409d6a42cc59"
    ]

    for sig_id in sig_ids:
        doc = collection.find_one({"_id": ObjectId(sig_id)})
        if not doc:
            print(f"❌ No encontrado: {sig_id}")
            continue

        # Saca el datatype de global (ajusta la ruta si tu colección lo tiene en otro sitio)
        try:
            datatype = doc["metadata"]["global"]["core:datatype"]
        except Exception as e:
            print(f"❌ No se pudo extraer datatype para {sig_id}: {e}")
            datatype = None

        sigmf_path = f"/data/db/{sig_id}.sigmf-data"
        if not os.path.isfile(sigmf_path):
            print(f"❌ Archivo no encontrado: {sigmf_path}")
            continue

        raw = load_signal_file(sigmf_path, datatype)
        if raw is not None:
            print(f"✅ Señal cargada: {sig_id}")
            print(f"  - Shape: {raw.shape}")
            print(f"  - Dtype: {raw.dtype}")
            print(f"  - Tamaño en RAM: {raw.nbytes / (1024*1024):.2f} MB")
            print()
        else:
            print(f"❌ Fallo al cargar {sig_id}")

if __name__ == "__main__":
    main()
    load_specific_signals()
