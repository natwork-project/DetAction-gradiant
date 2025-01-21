import yaml

def load_config(config_path: str):
    """
    Carga el archivo de configuración YAML.

    Args:
        config_path (str): Ruta al archivo YAML.

    Returns:
        dict: Configuración cargada como un diccionario.
    """
    try:
        with open(config_path, "r") as file:
            config = yaml.safe_load(file)
        return config
    except FileNotFoundError:
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {config_path}")
    except yaml.YAMLError as e:
        raise ValueError(f"Error al leer el archivo YAML: {e}")
