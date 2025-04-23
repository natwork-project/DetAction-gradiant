# Test MongoDB docker network connection

from pymongo import MongoClient

def main():
    client = MongoClient("mongodb://mongo:27017")
    db_names = client.list_database_names()
    print("✅ Conexión exitosa a MongoDB")
    print("Bases de datos disponibles:", db_names)

if __name__ == "__main__":
    main()
