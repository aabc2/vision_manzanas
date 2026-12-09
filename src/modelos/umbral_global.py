"""Umbralización global con umbrales fijos.

Un píxel es manzana si su valor en el canal elegido está dentro de un
intervalo [minimo, maximo]. El intervalo es el mismo para todas las imágenes:
no se recalcula en cada una ni se aprende de las máscaras, sino que se elige
probando valores en la rejilla y en Optuna.

Se puede usar un segundo canal con su propio intervalo y combinar los dos
con "and" u "or".
"""

import cv2 as cv
import numpy as np

from src.preprocesado.color import canal as extraer_canal


def _intervalo(imagen, nombre, minimo, maximo):
    """Marca los píxeles cuyo valor en un canal está dentro de [minimo, maximo].

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        nombre (str): canal que se usa, por ejemplo "gris", "Cr" o "b".
        minimo (int): límite inferior del intervalo (incluido).
        maximo (int): límite superior del intervalo (incluido).

    Devuelve:
        np.ndarray: máscara booleana del mismo alto y ancho que la imagen.
    """
    if not (0 <= minimo <= maximo <= 255):
        raise ValueError("El intervalo debe cumplir 0 <= minimo <= maximo <= 255")
    valores = extraer_canal(imagen, nombre)
    # inRange devuelve 255 dentro del intervalo y 0 fuera; se pasa a booleano
    return cv.inRange(valores, int(minimo), int(maximo)) > 0


def umbral_global(
    imagen,
    canal="gris",
    minimo=128,
    maximo=255,
    canal2=None,
    minimo2=128,
    maximo2=255,
    operacion="or",
):
    """Segmenta las manzanas con umbrales fijos en uno o dos canales.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        canal (str): primer canal (ver src/preprocesado/color.py).
        minimo, maximo (int): intervalo del primer canal, entre 0 y 255.
        canal2 (str o None): segundo canal. Si es None solo se usa el primero.
        minimo2, maximo2 (int): intervalo del segundo canal.
        operacion (str): "or" u "and", forma de juntar los dos canales.

    Devuelve:
        np.ndarray: máscara uint8 (0 fondo, 255 manzana).
    """
    if not isinstance(imagen, np.ndarray) or imagen.dtype != np.uint8 or imagen.ndim != 3 or imagen.shape[2] != 3:
        raise ValueError("Se requiere imagen BGR uint8 con tres canales")

    seleccion = _intervalo(imagen, canal, minimo, maximo)
    # el segundo canal es opcional
    if canal2 is not None:
        seleccion2 = _intervalo(imagen, canal2, minimo2, maximo2)
        if operacion == "or":
            seleccion = seleccion | seleccion2
        elif operacion == "and":
            seleccion = seleccion & seleccion2
        else:
            raise ValueError("operacion debe ser 'or' o 'and'")

    # True/False -> 255/0
    return (seleccion.astype(np.uint8) * 255)
