import os
import numpy as np
import matplotlib.pyplot as plt
from pymongo import MongoClient
from bson import ObjectId
from scipy.signal import spectrogram

from NATWORK.scripts.src.utils.config import load_config
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrogram
from NATWORK.scripts.src.utils.plot_spectrum import plot_spectrum
from NATWORK.scripts.src.utils.prepare_dataset_from_mongo import load_signal_file
def main_visualize_signal(sig_id, output_dir="outputs"):
    """
    Busca el id en Mongo, carga la señal y dibuja espectro y espectrograma.
    """
    # --- Config Mongo y paths ---
    MONGO_URI = "mongodb://mongo:27017"
    DB_NAME = "signaldb"
    COLLECTION_NAME = "sigmf"

    client = MongoClient(MONGO_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    # --- Busca el doc ---
    doc = collection.find_one({"_id": ObjectId(sig_id)})
    if not doc:
        print(f"❌ Señal no encontrada: {sig_id}")
        return

    try:
        datatype = doc["metadata"]["global"]["core:datatype"]
        sample_rate = float(doc["metadata"]["global"]["core:sample_rate"])
        label = doc["metadata"]["annotations"][0].get("core:label", "N/A")
    except Exception as e:
        print(f"❌ Error extrayendo metadatos: {e}")
        return

    sigmf_path = f"/data/db/{sig_id}.sigmf-data"
    if not os.path.isfile(sigmf_path):
        print(f"❌ Archivo .sigmf-data no encontrado: {sigmf_path}")
        return

    # --- Carga señal ---
    signal = load_signal_file(sigmf_path, datatype)
    if signal is None:
        print("❌ No se pudo cargar la señal")
        return

    print(f"✅ Señal {sig_id} cargada | Shape: {signal.shape} | Dtype: {signal.dtype} | Label: {label}")

    # --- Visualiza espectro ---
    os.makedirs(output_dir, exist_ok=True)
    plot_spectrum(signal, sample_rate, f"{label}", sig_id, output_dir)
    plot_spectrogram(signal, sample_rate, f"{label}", sig_id, output_dir)

    print(f"✅ Espectro y espectrograma guardados en {output_dir}/")

# --- Para ejecutar desde terminal ---
if __name__ == "__main__":
    # Pide el ID manualmente, o ponlo fijo para pruebas
    #sig_id = input("Introduce el sig_id de la señal: ").strip()
    sig_id = "65489f67e083aa646a363490"
    config = load_config("NATWORK/scripts/src/utils/config/config.yaml") 
    output_path = config["images_path"]+"/Testing"
    main_visualize_signal(sig_id, output_path)
