from pymongo import MongoClient
import pytest

@pytest.mark.external
def test_mongo_connection():
    client = MongoClient("mongodb://mongo:27017")
    db_names = client.list_database_names()

    assert isinstance(db_names, list), "La lista de bases de datos no es válida"
    assert "admin" in db_names or len(db_names) > 0, "No se encontraron bases de datos"

    print("✅ Conexión exitosa a MongoDB")
    print("Bases de datos disponibles:", db_names)
