"""Comprobaciones que comparten todos los pasos de preprocesado.

Todos los pasos cumplen estas reglas:
    - Entrada: imagen BGR uint8 con forma (alto, ancho, 3), como la devuelve cv.imread.
    - Salida: imagen BGR uint8 con la misma forma que la entrada.

Así cualquier paso se puede encadenar con otro, y la máscara de referencia
sigue sirviendo para evaluar el resultado.
"""

import numpy as np


def comprobar_bgr(imagen, nombre="imagen"):
    """Comprueba que la imagen es BGR uint8 de 3 canales.

    Parámetros:
        imagen (np.ndarray): imagen que se quiere comprobar.
        nombre (str): nombre que sale en el mensaje de error.

    Errores:
        TypeError: si no es un array de NumPy o no es uint8.
        ValueError: si no tiene forma (alto, ancho, 3).
    """
    if not isinstance(imagen, np.ndarray):
        raise TypeError(f"{nombre} debe ser un array de NumPy, no {type(imagen).__name__}")
    if imagen.dtype != np.uint8:
        raise TypeError(f"{nombre} debe ser uint8, no {imagen.dtype}")
    if imagen.ndim != 3 or imagen.shape[2] != 3:
        raise ValueError(f"{nombre} debe tener forma (alto, ancho, 3), no {imagen.shape}")


def comprobar_impar(valor, nombre):
    """Comprueba que un tamaño de kernel es impar y positivo, como pide OpenCV.

    Parámetros:
        valor (int): tamaño del kernel.
        nombre (str): nombre del parámetro, para el mensaje de error.

    Errores:
        ValueError: si el valor es par o menor que 1.
    """
    if valor < 1 or valor % 2 == 0:
        raise ValueError(f"{nombre} debe ser un entero impar positivo, no {valor}")