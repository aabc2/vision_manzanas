"""Umbralización adaptativa.

Cada píxel tiene su propio umbral T(x, y), calculado con su vecindad (un
cuadrado de bloque x bloque píxeles). Si el píxel supera ese umbral, es manzana.

Métodos:
    - media:     T = media de la vecindad - C
    - gaussiana: T = media ponderada con una gaussiana - C
    - niblack:   T = media + k * desviación típica - C (hecho a mano con
      cv.boxFilter, porque la versión de OpenCV solo está en opencv-contrib)

Lo probamos porque las manzanas en sombra tienen Cr y b* más bajos que las
iluminadas y un umbral global no sirve para los dos casos.

Parámetros a tener en cuenta:
    - C negativo, para que el píxel tenga que superar claramente la media.
      Con C >= 0 se marca mucho fondo en zonas uniformes (cielo, hojas).
    - bloque más grande que una manzana, si no el centro queda hueco.
"""

import cv2 as cv
import numpy as np

from src.preprocesado import canal as extraer_canal

METODOS = ("media", "gaussiana", "niblack")
# métodos que ya trae cv.adaptiveThreshold
_OPENCV = {"media": cv.ADAPTIVE_THRESH_MEAN_C, "gaussiana": cv.ADAPTIVE_THRESH_GAUSSIAN_C}


def _comprobar_bloque(bloque):
    """Lanza un ValueError si el bloque es par o menor que 3 (OpenCV no lo acepta)."""
    if bloque < 3 or bloque % 2 == 0:
        raise ValueError(f"bloque debe ser impar y >= 3, no {bloque}")


def _niblack(valores, bloque, k, C):
    """Umbralización de Niblack: manzana si valor > media + k * desviación - C.

    Parámetros:
        valores (np.ndarray): canal de la imagen, uint8.
        bloque (int): lado de la vecindad (impar).
        k (float): peso de la desviación típica.
        C (float): constante que se resta al umbral.

    Devuelve:
        np.ndarray: máscara uint8 0/255.
    """
    # float32 para que x * x no se desborde
    x = valores.astype(np.float32)
    media = cv.boxFilter(x, -1, (bloque, bloque), borderType=cv.BORDER_REFLECT)
    media_cuadrados = cv.boxFilter(x * x, -1, (bloque, bloque), borderType=cv.BORDER_REFLECT)
    # var = media(x^2) - media(x)^2, el máximo con 0 evita negativos por redondeo
    desviacion = np.sqrt(np.maximum(media_cuadrados - media * media, 0))
    umbral = media + k * desviacion - C
    return np.where(x > umbral, 255, 0).astype(np.uint8)


def _segmentar_canal(imagen, canal, metodo, bloque, C, k, invertir):
    """Aplica la umbralización adaptativa a un solo canal.

    Los parámetros son los mismos que en adaptativa().

    Devuelve:
        np.ndarray: máscara uint8 0/255.
    """
    _comprobar_bloque(bloque)
    valores = extraer_canal(imagen, canal)
    if invertir:
        valores = 255 - valores  # la manzana pasa a ser lo que destaca por arriba
    if metodo in _OPENCV:
        # THRESH_BINARY pone 255 donde el valor es mayor que T(x, y)
        return cv.adaptiveThreshold(valores, 255, _OPENCV[metodo], cv.THRESH_BINARY, bloque, C)
    if metodo == "niblack":
        return _niblack(valores, bloque, k, C)
    raise ValueError(f"método desconocido '{metodo}'. Opciones: {METODOS}")


def adaptativa(imagen, canal="Cr", metodo="media", bloque=101, C=-10, k=0.5, invertir=False):
    """Umbralización adaptativa sobre un único canal.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        canal (str): "gris", "Cr", "a", "b", "H", "S", "V"... (ver src/preprocesado/color.py).
        metodo (str): "media", "gaussiana" o "niblack".
        bloque (int): lado de la vecindad en píxeles (impar).
        C (float): constante que se resta al umbral (más negativa = más exigente).
        k (float): peso de la desviación típica, solo para niblack.
        invertir (bool): True si la manzana es más oscura que el fondo en ese canal.

    Devuelve:
        np.ndarray: máscara uint8 (0 fondo, 255 manzana).
    """
    return _segmentar_canal(imagen, canal, metodo, bloque, C, k, invertir)


def adaptativa_combinada(imagen, canales=("Cr", "b"), operacion="and", metodo="media",
                         bloque=101, C=-10, k=0.5, invertir=()):
    """Umbralización adaptativa en varios canales, juntando las máscaras.

    Cr detecta mejor las manzanas rojas y b* las amarillas. Con "and" se gana
    precisión y con "or" se gana recall.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        canales (tuple): canales que se umbralizan.
        operacion (str): "and" u "or".
        metodo, bloque, C, k: igual que en adaptativa().
        invertir (tuple): canales que hay que invertir, por ejemplo ("H",).

    Devuelve:
        np.ndarray: máscara uint8 0/255.
    """
    if operacion not in ("and", "or"):
        raise ValueError("operacion debe ser 'and' u 'or'")
    mascaras = [_segmentar_canal(imagen, c, metodo, bloque, C, k, c in invertir) for c in canales]
    resultado = mascaras[0]
    # se juntan las máscaras de una en una
    for m in mascaras[1:]:
        resultado = np.bitwise_and(resultado, m) if operacion == "and" else np.bitwise_or(resultado, m)
    return resultado
