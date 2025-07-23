from pymongo import MongoClient

MONGO_URI = "mongodb://mongo:27017"
DB_NAME = "signaldb"
COLLECTION_NAME = "sigmf"

def safe_int(val):
    try:
        return int(val)
    except:
        return -1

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

if __name__ == "__main__":
    main()
