"""Eliminación de ruido con filtros.

Todos los filtros trabajan sobre los tres canales BGR a la vez, así que
conservan el color de la imagen.

Cuándo usar cada uno:
    - media:     el más simple, difumina igual los bordes y el ruido.
    - gaussiano: da más peso a los píxeles cercanos, difumina menos que la
                 media con el mismo tamaño. Es el habitual antes de umbralizar.
    - mediana:   quita píxeles sueltos con valores extremos (ruido sal y
                 pimienta) y conserva mejor los bordes que la media.
    - bilateral: suaviza las zonas uniformes y conserva los bordes, porque solo
                 promedia píxeles cercanos y de color parecido. Es más lento.
"""

import cv2 as cv

from ._comun import comprobar_bgr, comprobar_impar


def media(imagen, k=5):
    """Filtro de media.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        k (int): tamaño del kernel (impar).

    Devuelve:
        np.ndarray: imagen BGR uint8 filtrada.
    """
    comprobar_bgr(imagen)
    comprobar_impar(k, "k")
    return cv.blur(imagen, (k, k))


def gaussiano(imagen, k=5, sigma=0):
    """Filtro gaussiano.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        k (int): tamaño del kernel (impar).
        sigma (float): desviación de la gaussiana. Con 0, OpenCV la calcula a partir de k.

    Devuelve:
        np.ndarray: imagen BGR uint8 filtrada.
    """
    comprobar_bgr(imagen)
    comprobar_impar(k, "k")
    return cv.GaussianBlur(imagen, (k, k), sigma)


def mediana(imagen, k=5):
    """Filtro de mediana.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        k (int): tamaño del kernel (impar).

    Devuelve:
        np.ndarray: imagen BGR uint8 filtrada.
    """
    comprobar_bgr(imagen)
    comprobar_impar(k, "k")
    return cv.medianBlur(imagen, k)


def bilateral(imagen, d=9, sigma_color=75, sigma_espacio=75):
    """Filtro bilateral.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        d (int): diámetro de la vecindad en píxeles.
        sigma_color (float): cuánto pueden diferir dos colores para promediarse
            (cuanto mayor, más colores distintos se mezclan).
        sigma_espacio (float): cuánto influyen los píxeles lejanos.

    Devuelve:
        np.ndarray: imagen BGR uint8 filtrada.
    """
    comprobar_bgr(imagen)
    return cv.bilateralFilter(imagen, d, sigma_color, sigma_espacio)
