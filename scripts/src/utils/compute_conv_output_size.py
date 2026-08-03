import math
from typing import List

def compute_conv_output_size(
    input_size: int,
    kernel_sizes: List[int],
    strides: List[int],
    paddings: List[int] = None,
    dilations: List[int] = None
) -> int:
    """
    Calcula la dimensión final tras aplicar una secuencia de capas Conv2D en un eje (ancho o alto).
    
    :param input_size: Tamaño de entrada en ese eje (ej. 8192).
    :param kernel_sizes: Lista de tamaños de kernel por capa (ej. [3,3,3]).
    :param strides: Lista de strides por capa.
    :param paddings: Lista de paddings por capa (por defecto 0).
    :param dilations: Lista de dilataciones por capa (por defecto 1).
    :return: Tamaño final tras aplicar todas las convoluciones.
    """
    if paddings is None:
        paddings = [0] * len(kernel_sizes)
    if dilations is None:
        dilations = [1] * len(kernel_sizes)

    size = input_size
    for k, s, p, d in zip(kernel_sizes, strides, paddings, dilations):
        size = math.floor((size + 2 * p - d * (k - 1) - 1) / s + 1)
    return size
