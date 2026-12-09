"""Crecimiento de regiones a partir de semillas.

Algoritmo:
    1. Semillas: píxeles que casi seguro son manzana. Por defecto se usa Otsu
       iterado sobre Cr y b* juntos (and), que marca poco pero casi siempre
       acierta. Cada mancha de semillas es una región.
    2. En cada iteración, cada región mira sus vecinos (vecindad 8) y añade los
       que cumplen:
         - criterio de color: su color se parece al color medio de la región
           (distancia <= tolerancia);
         - criterio geométrico (opcional): están dentro del círculo mínimo que
           envuelve la semilla, ampliado por factor. Como las manzanas son
           redondas, la región no debería salirse de ese círculo.
    3. Se repite hasta que ninguna región crece o se llega a las iteraciones.

Lo probamos porque Otsu pierde la parte en sombra de las manzanas. Aquí se
parte de lo que Otsu ya encontró y se compara con el color de esa misma
manzana, no con un umbral global. El tono H va bien para esto porque depende
poco del brillo.
"""

import cv2 as cv
import numpy as np

from src.preprocesado import canal as extraer_canal

from .otsu import otsu_combinado

COLORES = ("H", "ab", "Crb")
# vecindad 8 para la dilatación
_VECINDAD = np.ones((3, 3), np.uint8)


def _semillas(imagen, metodo, percentil):
    """Calcula la máscara inicial de semillas.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        metodo (str): "otsu" o "percentil".
        percentil (float): solo para "percentil".

    Devuelve:
        np.ndarray: máscara uint8 0/255 con las semillas.
    """
    if metodo == "otsu":
        return otsu_combinado(imagen, canales=("Cr", "b"), operacion="and", variante="iterado")
    if metodo == "percentil":
        # alternativa sin Otsu: el percentil % de píxeles más altos en Cr y en b*
        cr = extraer_canal(imagen, "Cr")
        b = extraer_canal(imagen, "b")
        umbral_cr = np.percentile(cr, 100 - percentil)
        umbral_b = np.percentile(b, 100 - percentil)
        return np.where((cr >= umbral_cr) & (b >= umbral_b), 255, 0).astype(np.uint8)
    raise ValueError(f"semillas desconocidas '{metodo}'. Opciones: otsu, percentil")


def _caracteristicas(imagen, color):
    """Valores de color de cada píxel, para compararlos con la media de la región.

    H se guarda como ángulo (coseno y seno) para que la media y la distancia
    sean circulares, ya que el rojo está en los dos extremos (0 y 179).

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        color (str): "H", "ab" o "Crb".

    Devuelve:
        tuple: (tono, valores). tono es el canal H en float32 (None si no se
            usa H) y valores es una matriz (alto, ancho, canales) en float32.
    """
    if color == "H":
        h = extraer_canal(imagen, "H").astype(np.float32)
        # en OpenCV H va de 0 a 179, así que 180 equivale a una vuelta completa
        angulo = h * (2 * np.pi / 180)
        return h, np.stack([np.cos(angulo), np.sin(angulo)], axis=-1)
    canales = {"ab": ("a", "b"), "Crb": ("Cr", "b")}[color]
    valores = np.stack([extraer_canal(imagen, c).astype(np.float32) for c in canales], axis=-1)
    return None, valores


def _zona_geometrica(semillas, factor):
    """Zona por la que pueden crecer las regiones.

    Parámetros:
        semillas (np.ndarray): máscara uint8 0/255 de las semillas.
        factor (float): cuánto se amplía el círculo de cada semilla.

    Devuelve:
        np.ndarray: máscara booleana con la unión de los círculos mínimos de
            cada semilla, ampliados por factor.
    """
    zona = np.zeros_like(semillas)
    contornos, _ = cv.findContours(semillas, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contorno in contornos:
        (x, y), radio = cv.minEnclosingCircle(contorno)
        # el -1 rellena el círculo
        cv.circle(zona, (int(round(x)), int(round(y))), int(np.ceil(radio * factor)), 255, -1)
    return zona > 0


def crecimiento(imagen, color="H", tolerancia=3, iteraciones=25, geometrico=True, factor=1.0,
                semillas="otsu", percentil=3.0):
    """Segmenta las manzanas haciendo crecer regiones desde unas semillas.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        color (str): criterio de parecido: "H" (tono, distancia circular de 0 a
            179), "ab" (a* y b* de Lab) o "Crb" (Cr y b*).
        tolerancia (float): distancia máxima entre el píxel y el color medio
            de la región.
        iteraciones (int): máximo de pasos de crecimiento (cada paso avanza un píxel).
        geometrico (bool): si es True, la región no sale del círculo de su semilla.
        factor (float): ampliación de ese círculo (1.0 = el círculo mínimo).
        semillas (str): "otsu" o "percentil".
        percentil (float): % de píxeles más altos en Cr y b*, solo con "percentil".

    Devuelve:
        np.ndarray: máscara uint8 (0 fondo, 255 manzana).
    """
    if color not in COLORES:
        raise ValueError(f"color desconocido '{color}'. Opciones: {COLORES}")

    inicial = _semillas(imagen, semillas, percentil)
    # cada mancha de semillas recibe su propia etiqueta (0 = fondo)
    n, etiquetas = cv.connectedComponents(inicial, connectivity=8)
    if n <= 1 or iteraciones <= 0:
        return inicial
    etiquetas = etiquetas.astype(np.uint16)  # cv.dilate admite uint16

    tono, valores = _caracteristicas(imagen, color)
    planos = [valores[..., i].ravel() for i in range(valores.shape[-1])]
    permitido = _zona_geometrica(inicial, factor) if geometrico else np.ones(inicial.shape, bool)

    for _ in range(iteraciones):
        # color medio de cada región (la etiqueta 0 es el fondo y no se usa)
        plano_etiquetas = etiquetas.ravel()
        cuenta = np.maximum(np.bincount(plano_etiquetas, minlength=n), 1)
        medias = np.stack([np.bincount(plano_etiquetas, p, n) / cuenta for p in planos], axis=-1)

        # la dilatación da a cada píxel la etiqueta de sus vecinos, así salen los candidatos
        vecina = cv.dilate(etiquetas, _VECINDAD)
        candidatos = (etiquetas == 0) & (vecina > 0) & permitido
        if not candidatos.any():
            break
        region = vecina[candidatos]

        if color == "H":
            # el tono medio sale del ángulo medio y se pasa otra vez a la escala 0-179
            tono_medio = np.mod(np.arctan2(medias[region, 1], medias[region, 0]), 2 * np.pi) * (180 / (2 * np.pi))
            diferencia = np.abs(tono[candidatos] - tono_medio)
            # distancia circular: 178 y 2 están a 4 de distancia, no a 176
            distancia = np.minimum(diferencia, 180 - diferencia)
        else:
            distancia = np.linalg.norm(valores[candidatos] - medias[region], axis=1)

        aceptados = distancia <= tolerancia
        if not aceptados.any():
            break
        # los píxeles aceptados pasan a formar parte de su región
        posiciones = np.flatnonzero(candidatos.ravel())[aceptados]
        etiquetas.ravel()[posiciones] = region[aceptados]

    return np.where(etiquetas > 0, 255, 0).astype(np.uint8)
