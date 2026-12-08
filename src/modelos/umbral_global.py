"""Umbralización global fija sobre canales del temario (no utiliza máscaras reales)."""

import cv2 as cv
import numpy as np

from src.preprocesado.color import canal as extraer_canal


def _intervalo(imagen, nombre, minimo, maximo):
    if not (0 <= minimo <= maximo <= 255):
        raise ValueError("El intervalo debe cumplir 0 <= minimo <= maximo <= 255")
    valores = extraer_canal(imagen, nombre)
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
    """Segmenta mediante umbrales fijos, sin reajustarlos por imagen.

    La salida es una máscara binaria 2D de tipo uint8 (0 = fondo; 255 = manzana).
    """
    if not isinstance(imagen, np.ndarray) or imagen.dtype != np.uint8 or imagen.ndim != 3 or imagen.shape[2] != 3:
        raise ValueError("Se requiere imagen BGR uint8 con tres canales")

    seleccion = _intervalo(imagen, canal, minimo, maximo)
    if canal2 is not None:
        seleccion2 = _intervalo(imagen, canal2, minimo2, maximo2)
        if operacion == "or":
            seleccion = seleccion | seleccion2
        elif operacion == "and":
            seleccion = seleccion & seleccion2
        else:
            raise ValueError("operacion debe ser 'or' o 'and'")

    return (seleccion.astype(np.uint8) * 255)
