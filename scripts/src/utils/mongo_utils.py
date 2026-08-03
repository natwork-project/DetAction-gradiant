from pymongo import MongoClient

def print_comments_by_label(label: str, mongo_uri: str = "mongodb://mongo:27017", db_name: str = "signaldb", collection_name: str = "sigmf"):
    """
    Imprime los comentarios (core:comment) de todas las anotaciones cuyo core:label coincide con `label`.

    Args:
        label (str): Valor del campo core:label a buscar.
        mongo_uri (str): URI de conexión a MongoDB.
        db_name (str): Nombre de la base de datos.
        collection_name (str): Nombre de la colección.
    """
    client = MongoClient(mongo_uri)
    collection = client[db_name][collection_name]

    query = {"metadata.annotations.core:label": label}

    results = collection.find(query, {
        "_id": 1,
        "metadata.annotations": 1
    })

    print(f"\n📄 Comentarios para señales con label = '{label}':")
    found = False
    for doc in results:
        annotations = doc.get("metadata", {}).get("annotations", [])
        for ann in annotations:
            if ann.get("core:label") == label:
                comment = ann.get("core:comment", "<sin comentario>")
                print(f"🧾 ID: {doc['_id']} → comment: {comment}")
                found = True
    if not found:
        print("⚠️ No se encontraron comentarios para este label.")
