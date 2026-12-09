"""Postprocesado de la máscara predicha: morfología y componentes conectadas.

Todos los pasos reciben y devuelven una máscara uint8 0/255 del mismo tamaño,
así se pueden encadenar en cualquier orden.

Ejemplo:
    from src.postprocesado import aplicar
    limpia = aplicar(mascara, [("apertura", {"k": 5}), ("filtrar_area", {"minima": 100})])
"""

import cv2 as cv
import numpy as np


def _comprobar(mascara, nombre="la máscara"):
    """Lanza un ValueError si la máscara no es uint8 de 2 dimensiones."""
    if mascara.dtype != np.uint8 or mascara.ndim != 2:
        raise ValueError(f"{nombre} debe ser uint8 de 2 dimensiones, no {mascara.dtype} {mascara.shape}")


def _elemento(k, forma):
    """Crea el elemento estructurante para la morfología.

    Parámetros:
        k (int): tamaño del elemento (impar y positivo).
        forma (str): "elipse", "rect" o "cruz".

    Devuelve:
        np.ndarray: elemento estructurante de k x k.
    """
    formas = {"elipse": cv.MORPH_ELLIPSE, "rect": cv.MORPH_RECT, "cruz": cv.MORPH_CROSS}
    if forma not in formas:
        raise ValueError(f"forma desconocida '{forma}'. Opciones: {list(formas)}")
    if k < 1 or k % 2 == 0:
        raise ValueError(f"k debe ser impar y positivo, no {k}")
    return cv.getStructuringElement(formas[forma], (k, k))


def apertura(mascara, k=5, forma="elipse"):
    """Erosión y luego dilatación: quita puntos sueltos pequeños.

    Parámetros:
        mascara (np.ndarray): máscara uint8 0/255.
        k (int): tamaño del elemento estructurante (impar).
        forma (str): "elipse", "rect" o "cruz".

    Devuelve:
        np.ndarray: máscara uint8 0/255 del mismo tamaño.
    """
    return cv.morphologyEx(mascara, cv.MORPH_OPEN, _elemento(k, forma))


def cierre(mascara, k=5, forma="elipse"):
    """Dilatación y luego erosión: rellena huecos pequeños dentro de las manzanas.

    Parámetros:
        mascara (np.ndarray): máscara uint8 0/255.
        k (int): tamaño del elemento estructurante (impar).
        forma (str): "elipse", "rect" o "cruz".

    Devuelve:
        np.ndarray: máscara uint8 0/255 del mismo tamaño.
    """
    return cv.morphologyEx(mascara, cv.MORPH_CLOSE, _elemento(k, forma))


def filtrar_area(mascara, minima=0, maxima=None):
    """Quita las manchas (componentes conectadas) con área fuera de [minima, maxima].

    Parámetros:
        mascara (np.ndarray): máscara uint8 0/255.
        minima (int): área mínima en píxeles para conservar una mancha.
        maxima (int o None): área máxima en píxeles. Si es None no hay límite.

    Devuelve:
        np.ndarray: máscara uint8 0/255 solo con las manchas válidas.
    """
    n, etiquetas, stats, _ = cv.connectedComponentsWithStats(mascara, connectivity=8)
    areas = stats[:, cv.CC_STAT_AREA]
    validas = areas >= minima
    if maxima is not None:
        validas &= areas <= maxima
    validas[0] = False  # la etiqueta 0 es el fondo
    # cada píxel se queda o no según si su mancha es válida
    return np.where(validas[etiquetas], 255, 0).astype(np.uint8)


# nombre del paso -> función, es lo que se escribe en los experimentos
PASOS = {
    "apertura": apertura,
    "cierre": cierre,
    "filtrar_area": filtrar_area,
}


def aplicar(mascara, pasos):
    """Aplica los pasos de postprocesado en orden.

    Después de cada paso se comprueba que la salida sigue siendo una máscara
    válida y del mismo tamaño.

    Parámetros:
        mascara (np.ndarray): máscara predicha por el modelo.
        pasos (list): lista de nombres o de parejas (nombre, parámetros).

    Devuelve:
        np.ndarray: máscara uint8 0/255 ya postprocesada.
    """
    _comprobar(mascara)
    salida = np.where(mascara > 0, 255, 0).astype(np.uint8)
    for paso in pasos:
        # un paso puede ser solo el nombre o (nombre, parámetros)
        nombre, params = (paso, {}) if isinstance(paso, str) else (paso[0], dict(paso[1] or {}))
        if nombre not in PASOS:
            raise ValueError(f"paso de postprocesado desconocido '{nombre}'. Opciones: {sorted(PASOS)}")
        try:
            salida = PASOS[nombre](salida, **params)
        except TypeError as error:
            raise TypeError(f"parámetros incorrectos en el paso '{nombre}': {error}") from error
        _comprobar(salida, f"la salida del paso '{nombre}'")
        if salida.shape != mascara.shape:
            raise ValueError(f"el paso '{nombre}' ha cambiado el tamaño de la máscara")
    return salida


def describir(pasos):
    """Escribe los pasos en texto, para mostrarlos por pantalla y en los resultados.

    Parámetros:
        pasos (list): lista de nombres o de parejas (nombre, parámetros).

    Devuelve:
        str: por ejemplo "apertura(k=5) + filtrar_area(minima=80)".
    """
    if not pasos:
        return "sin postprocesado"
    partes = []
    for paso in pasos:
        nombre, params = (paso, {}) if isinstance(paso, str) else (paso[0], dict(paso[1] or {}))
        args = ", ".join(f"{k}={v}" for k, v in params.items())
        partes.append(f"{nombre}({args})" if args else nombre)
    return " + ".join(partes)
