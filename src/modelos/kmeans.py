"""Segmentación con K-means sobre el color de los píxeles.

Pasos (imagen a imagen, sin entrenamiento):
    1. Cada píxel se convierte en un vector de color (por ejemplo, Cr y b*).
    2. K-means agrupa esos vectores en K clústeres. Se repite varias veces con
       distinta inicialización y OpenCV se queda con la mejor solución.
    3. Como K-means no sabe qué clúster es la manzana, se elige con una regla
       sobre el color medio de cada clúster en Cr y b*.

Para que vaya rápido, los centroides se calculan con una muestra de píxeles y
luego se asignan todos los píxeles a su centroide más cercano.

K-means no tiene en cuenta la posición de los píxeles y la manzana ocupa poco
de la imagen (~5 %), así que con K pequeño acaba mezclada con fondo. Por eso
probamos varios K.
"""

import cv2 as cv
import numpy as np

from src.preprocesado import canal as extraer_canal

# canales que forman el vector de cada píxel
CARACTERISTICAS = {
    "bgr": ("B", "G", "R"),     # sin cambiar de espacio de color
    "lab": ("L", "a", "b"),
    "ab": ("a", "b"),           # Lab sin la luminosidad
    "Cr_b": ("Cr", "b"),        # los dos canales que mejor funcionaron en Otsu
}
SELECCIONES = ("max_Cr", "max_suma", "max_Cr_o_max_b", "relativa")


def _vectores(imagen, caracteristicas):
    """Convierte la imagen en una matriz con un vector de color por píxel.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        caracteristicas (str): clave del diccionario de características.

    Devuelve:
        np.ndarray: matriz float32 de tamaño (número de píxeles, número de canales),
            que es el formato que pide cv.kmeans.
    """
    if caracteristicas not in CARACTERISTICAS:
        raise ValueError(f"características desconocidas '{caracteristicas}'. Opciones: {list(CARACTERISTICAS)}")
    # cada canal se aplana a una columna y se juntan
    canales = [extraer_canal(imagen, c).reshape(-1) for c in CARACTERISTICAS[caracteristicas]]
    return np.stack(canales, axis=1).astype(np.float32)


def _asignar(vectores, centros):
    """Asigna cada píxel al centroide más cercano (distancia euclídea).

    Usamos |x - c|^2 = |x|^2 - 2 x·c + |c|^2 para no crear una matriz enorme
    de diferencias. |x|^2 es igual para todos los centroides, así que no hace
    falta para saber cuál es el más cercano.

    Parámetros:
        vectores (np.ndarray): un vector de color por píxel.
        centros (np.ndarray): centroides obtenidos con cv.kmeans.

    Devuelve:
        np.ndarray: índice del centroide más cercano de cada píxel.
    """
    distancias = -2.0 * vectores @ centros.T + (centros ** 2).sum(axis=1)[None, :]
    return np.argmin(distancias, axis=1)


def _clusteres_manzana(imagen, etiquetas, k, seleccion, margen):
    """Decide qué clústeres son manzana según su color medio en Cr y b*.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        etiquetas (np.ndarray): clúster de cada píxel.
        k (int): número de clústeres.
        seleccion (str): regla para elegir (ver kmeans()).
        margen (float): solo para la regla "relativa".

    Devuelve:
        list: índices de los clústeres que se consideran manzana.
    """
    cr = extraer_canal(imagen, "Cr").reshape(-1).astype(np.float64)
    b = extraer_canal(imagen, "b").reshape(-1).astype(np.float64)
    # media de Cr y b* de cada clúster con bincount (suma por clúster / número de píxeles)
    cuenta = np.bincount(etiquetas, minlength=k)
    validos = cuenta > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        cr_medio = np.bincount(etiquetas, weights=cr, minlength=k) / cuenta
        b_medio = np.bincount(etiquetas, weights=b, minlength=k) / cuenta
    # los clústeres vacíos no se pueden elegir nunca
    cr_medio[~validos] = -np.inf
    b_medio[~validos] = -np.inf

    if seleccion == "max_Cr":
        return [int(np.argmax(cr_medio))]
    if seleccion == "max_suma":
        return [int(np.argmax(cr_medio + b_medio))]
    if seleccion == "max_Cr_o_max_b":
        return sorted({int(np.argmax(cr_medio)), int(np.argmax(b_medio))})
    if seleccion == "relativa":
        # clústeres cuyo color medio destaca sobre la media de toda la imagen
        destaca = (cr_medio - cr.mean() > margen) | (b_medio - b.mean() > margen)
        return [int(i) for i in np.flatnonzero(destaca & validos)]
    raise ValueError(f"selección desconocida '{seleccion}'. Opciones: {SELECCIONES}")


def kmeans(imagen, caracteristicas="Cr_b", k=4, seleccion="max_Cr", margen=20,
           muestras=20000, intentos=3, iteraciones=20, semilla=0):
    """Segmentación con K-means sobre el color de los píxeles.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        caracteristicas (str): "bgr", "lab", "ab" o "Cr_b".
        k (int): número de clústeres (mínimo 2).
        seleccion (str): regla para elegir los clústeres de manzana:
            - "max_Cr": el de mayor Cr medio (el más rojo).
            - "max_suma": el de mayor Cr + b* medio.
            - "max_Cr_o_max_b": el más rojo y el más amarillo.
            - "relativa": todos los que superan la media de la imagen en Cr
              o en b* por más de margen.
        margen (float): solo para "relativa".
        muestras (int): píxeles usados para calcular los centroides.
        intentos (int): repeticiones con distinta inicialización.
        iteraciones (int): máximo de iteraciones de cada intento.
        semilla (int): para que el resultado sea siempre el mismo.

    Devuelve:
        np.ndarray: máscara uint8 (0 fondo, 255 manzana).
    """
    if k < 2:
        raise ValueError(f"k debe ser >= 2, no {k}")
    alto, ancho = imagen.shape[:2]
    vectores = _vectores(imagen, caracteristicas)

    # centroides calculados con una muestra aleatoria de píxeles
    rng = np.random.default_rng(semilla)
    n = vectores.shape[0]
    indices = rng.choice(n, size=min(muestras, n), replace=False)
    cv.setRNGSeed(semilla)
    # se para cuando los centroides casi no se mueven o se llega al máximo de iteraciones
    criterio = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, iteraciones, 0.5)
    _, _, centros = cv.kmeans(vectores[indices], k, None, criterio, intentos, cv.KMEANS_RANDOM_CENTERS)

    # ahora sí se asignan todos los píxeles a su centroide
    etiquetas = _asignar(vectores, centros)

    # máscara con los píxeles de los clústeres elegidos
    elegidos = _clusteres_manzana(imagen, etiquetas, k, seleccion, margen)
    mascara = np.isin(etiquetas, elegidos)
    return np.where(mascara, 255, 0).astype(np.uint8).reshape(alto, ancho)
