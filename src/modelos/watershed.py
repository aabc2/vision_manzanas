"""Segmentación con Watershed y marcadores automáticos.

Pasos:
    1. Máscara candidata con umbrales fijos en Cr y b* (umbral_global), limpiada
       con una apertura.
    2. Primer plano seguro (los núcleos de cada manzana), con la transformada de
       distancia o con una erosión.
    3. Zona desconocida: lo que queda entre el primer plano y la candidata dilatada.
    4. cv.watershed reparte esa zona desconocida entre los marcadores.
    5. El resultado se cruza con la candidata para que no crezca hacia hojas
       lejanas, aunque esto puede bajar algo el recall.

Las máscaras de referencia no se usan aquí, solo en la evaluación.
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
    """Segmenta las manzanas con Watershed a partir de marcadores automáticos.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        umbral_cr (int): valor mínimo de Cr para la máscara candidata.
        umbral_b (int): valor mínimo de b* para la máscara candidata.
        operacion (str): "or" u "and", forma de juntar Cr y b*.
        apertura_k (int): tamaño del elemento de la apertura (impar).
        dilatacion_k (int): tamaño del elemento de la dilatación (impar).
        iter_dilatacion (int): veces que se dilata la candidata.
        semillas (str): "distancia" (transformada de distancia) o "erosion".
        distancia_rel (float): entre 0 y 1, parte de la distancia máxima a partir
            de la cual un píxel es primer plano seguro. Solo con "distancia".
        erosion_k (int): tamaño del elemento de la erosión (impar). Solo con "erosion".

    Devuelve:
        np.ndarray: máscara uint8 (0 fondo, 255 manzana) del mismo alto y ancho.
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

    # 1. máscara candidata con umbrales fijos y una apertura para quitar ruido
    candidata = umbral_global(
        imagen, canal="Cr", minimo=umbral_cr,
        canal2="b", minimo2=umbral_b, operacion=operacion,
    )
    k_ap = cv.getStructuringElement(cv.MORPH_ELLIPSE, (apertura_k, apertura_k))
    candidata = cv.morphologyEx(candidata, cv.MORPH_OPEN, k_ap)
    if not np.any(candidata):
        return np.zeros(imagen.shape[:2], dtype=np.uint8)

    # candidata dilatada: todo lo que queda fuera de ella es fondo seguro
    k_dil = cv.getStructuringElement(cv.MORPH_ELLIPSE, (dilatacion_k, dilatacion_k))
    fondo_seguro = cv.dilate(candidata, k_dil, iterations=int(iter_dilatacion))

    # 2. primer plano seguro
    if semillas == "distancia":
        # los píxeles más alejados del borde son el centro de las manzanas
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

    # 3. marcadores: cada núcleo una etiqueta, el +1 deja el fondo en 1 y no en 0
    _, etiquetas = cv.connectedComponents(primer_plano, connectivity=8)
    marcadores = (etiquetas + 1).astype(np.int32)
    # el 0 indica a watershed la zona que todavía no sabe a quién pertenece
    zona_desconocida = cv.subtract(fondo_seguro, primer_plano)
    marcadores[zona_desconocida > 0] = 0
    # 4. watershed rellena los 0 y pone -1 en las fronteras (modifica marcadores)
    cv.watershed(imagen.copy(), marcadores)

    # solo las regiones de manzana (> 1) que además están dentro de la candidata
    salida = (marcadores > 1) & (candidata > 0)
    return (salida.astype(np.uint8) * 255)
