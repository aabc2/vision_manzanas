"""Segmentación Watershed con marcadores generados automáticamente.

Las máscaras de referencia se usan SOLO en la evaluación externa, nunca aquí.
La máscara candidata viene de criterios cromáticos; la separación de regiones
se obtiene con marcadores y cv.watershed (Tema 5).
"""

import cv2 as cv
import numpy as np

from .umbral_global import umbral_global


def watershed(
    imagen,
    umbral_cr=145,
    umbral_b=150,
    operacion="or",
    apertura_k=3,
    dilatacion_k=3,
    iter_dilatacion=2,
    semillas="distancia",
    distancia_rel=0.35,
    erosion_k=5,
):
    """Devuelve una máscara binaria uint8 de las mismas dimensiones que imagen.

    semillas='distancia': núcleos basados en la transformada de distancia.
    semillas='erosion': núcleos basados en una erosión morfológica.
    Los parámetros de kernels son impares positivos.
    """
    if not isinstance(imagen, np.ndarray) or imagen.dtype != np.uint8 or imagen.ndim != 3 or imagen.shape[2] != 3:
        raise ValueError("Se requiere imagen BGR uint8 con tres canales")
    for nombre, k in (("apertura_k", apertura_k), ("dilatacion_k", dilatacion_k), ("erosion_k", erosion_k)):
        if not isinstance(k, int) or k < 1 or k % 2 == 0:
            raise ValueError(f"{nombre} debe ser un entero impar positivo")
    if not 0 < distancia_rel < 1:
        raise ValueError("distancia_rel debe estar entre 0 y 1")
    if iter_dilatacion < 1:
        raise ValueError("iter_dilatacion debe ser >= 1")

    candidata = umbral_global(
        imagen, canal="Cr", minimo=umbral_cr,
        canal2="b", minimo2=umbral_b, operacion=operacion,
    )
    k_ap = cv.getStructuringElement(cv.MORPH_ELLIPSE, (apertura_k, apertura_k))
    candidata = cv.morphologyEx(candidata, cv.MORPH_OPEN, k_ap)
    if not np.any(candidata):
        return np.zeros(imagen.shape[:2], dtype=np.uint8)

    k_dil = cv.getStructuringElement(cv.MORPH_ELLIPSE, (dilatacion_k, dilatacion_k))
    fondo_seguro = cv.dilate(candidata, k_dil, iterations=int(iter_dilatacion))

    if semillas == "distancia":
        distancia = cv.distanceTransform(candidata, cv.DIST_L2, 5)
        max_dist = float(distancia.max())
        primer_plano = np.where(distancia > (distancia_rel * max_dist), 255, 0).astype(np.uint8)
    elif semillas == "erosion":
        k_er = cv.getStructuringElement(cv.MORPH_ELLIPSE, (erosion_k, erosion_k))
        primer_plano = cv.erode(candidata, k_er, iterations=1)
    else:
        raise ValueError("semillas debe ser 'distancia' o 'erosion'")

    if not np.any(primer_plano):
        return np.zeros(imagen.shape[:2], dtype=np.uint8)

    _, etiquetas = cv.connectedComponents(primer_plano, connectivity=8)
    marcadores = (etiquetas + 1).astype(np.int32)
    zona_desconocida = cv.subtract(fondo_seguro, primer_plano)
    marcadores[zona_desconocida > 0] = 0
    cv.watershed(imagen.copy(), marcadores)

    # La región marcada como fondo (1) y las fronteras (-1) quedan excluidas.
    # La intersección impide que Watershed crezca fuera de la zona candidata;
    # evita abarcar hojas lejanas, pero puede limitar el recall.
    salida = (marcadores > 1) & (candidata > 0)
    return (salida.astype(np.uint8) * 255)
