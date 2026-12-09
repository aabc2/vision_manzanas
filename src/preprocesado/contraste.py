"""Corrección de iluminación y contraste.

Todos estos pasos modifican solo la luminancia (canal L de Lab) y dejan igual
los canales de color a y b. Si se ecualizaran B, G y R por separado, cada
canal se estiraría de forma distinta y cambiaría el tono de la imagen, que es
justo lo que usamos para encontrar las manzanas.
"""

import cv2 as cv
import numpy as np

from ._comun import comprobar_bgr


def _sobre_luminancia(imagen, transformar):
    """Aplica una transformación solo al canal L de Lab.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        transformar (callable): función que recibe el canal L y devuelve el nuevo.

    Devuelve:
        np.ndarray: imagen BGR uint8 con la luminancia cambiada.
    """
    comprobar_bgr(imagen)
    lab = cv.cvtColor(imagen, cv.COLOR_BGR2Lab)
    l, a, b = cv.split(lab)
    l = transformar(l)
    return cv.cvtColor(cv.merge((l, a, b)), cv.COLOR_Lab2BGR)


def ecualizar(imagen):
    """Ecualización global del histograma de la luminancia.

    Reparte los niveles de brillo por todo el rango [0, 255]. Al ser global,
    puede sobreexponer el cielo o aumentar el ruido en las sombras.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.

    Devuelve:
        np.ndarray: imagen BGR uint8 ecualizada.
    """
    return _sobre_luminancia(imagen, cv.equalizeHist)


def clahe(imagen, clip=2.0, rejilla=8):
    """Ecualización adaptativa con contraste limitado (CLAHE).

    Divide la imagen en una rejilla de regiones y ecualiza cada una por
    separado, así corrige mejor que la ecualización global la iluminación
    desigual (sol directo y sombras).

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        clip (float): límite de contraste. Valores altos realzan más pero
            aumentan el ruido; cerca de 1 apenas cambia la imagen.
        rejilla (int): número de regiones por lado.

    Devuelve:
        np.ndarray: imagen BGR uint8 ecualizada.
    """
    operador = cv.createCLAHE(clipLimit=clip, tileGridSize=(rejilla, rejilla))
    return _sobre_luminancia(imagen, operador.apply)


def gamma(imagen, valor=1.0):
    """Corrección gamma de la luminancia: s = 255 * (r / 255) ** valor.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        valor (float): menor que 1 aclara las sombras, mayor que 1 oscurece los tonos claros.

    Devuelve:
        np.ndarray: imagen BGR uint8 corregida.
    """
    if valor <= 0:
        raise ValueError(f"gamma debe ser positivo, no {valor}")
    # se calcula una vez el resultado de los 256 niveles y se aplica con cv.LUT
    tabla = (255.0 * (np.arange(256) / 255.0) ** valor).round().astype(np.uint8)
    return _sobre_luminancia(imagen, lambda l: cv.LUT(l, tabla))


def estirar(imagen, p_bajo=1.0, p_alto=99.0):
    """Estiramiento lineal del contraste de la luminancia.

    Los percentiles p_bajo y p_alto de L pasan a 0 y 255, y lo de en medio se
    reparte linealmente. Usamos percentiles en vez del mínimo y el máximo para
    que unos pocos píxeles muy claros u oscuros no anulen el efecto.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        p_bajo (float): percentil que pasa a 0.
        p_alto (float): percentil que pasa a 255.

    Devuelve:
        np.ndarray: imagen BGR uint8 con más contraste.
    """
    if not 0 <= p_bajo < p_alto <= 100:
        raise ValueError("se necesita 0 <= p_bajo < p_alto <= 100")

    def _estirar(l):
        """Estira el canal L entre los dos percentiles."""
        r1, r2 = np.percentile(l, (p_bajo, p_alto))
        # si la imagen es casi uniforme no se puede estirar
        if r2 <= r1:
            return l
        salida = (l.astype(np.float32) - r1) * 255.0 / (r2 - r1)
        return np.clip(salida, 0, 255).astype(np.uint8)

    return _sobre_luminancia(imagen, _estirar)
