"""Operaciones geométricas: recorte de la región de interés y cambio de tamaño.

- roi() sí forma parte de la cadena de preprocesado: anula lo que queda fuera
  de la región de interés, pero mantiene el tamaño de la imagen.
- redimensionar() no forma parte de la cadena, porque cambia el tamaño. La usa
  la evaluación para acelerar los modelos lentos: se reduce la imagen, se
  segmenta y la máscara se devuelve al tamaño original antes de calcular las
  métricas.
"""

import cv2 as cv

from ._comun import comprobar_bgr


def roi(imagen, y_ini=0.0, y_fin=1.0, x_ini=0.0, x_fin=1.0):
    """Pone a negro todo lo que queda fuera del rectángulo indicado.

    Los límites son fracciones de la imagen (0 = arriba o izquierda, 1 = abajo
    o derecha), así que sirven para cualquier resolución. Por ejemplo,
    roi(img, y_fin=0.75) descarta el 25 % inferior. Un píxel negro no tiene
    color de manzana, así que los métodos de color lo tomarán como fondo.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        y_ini, y_fin (float): límites verticales, entre 0 y 1.
        x_ini, x_fin (float): límites horizontales, entre 0 y 1.

    Devuelve:
        np.ndarray: imagen BGR uint8 del mismo tamaño.
    """
    comprobar_bgr(imagen)
    if not (0 <= y_ini < y_fin <= 1 and 0 <= x_ini < x_fin <= 1):
        raise ValueError("los límites deben cumplir 0 <= ini < fin <= 1")
    alto, ancho = imagen.shape[:2]
    # de fracciones a píxeles
    y1, y2 = round(y_ini * alto), round(y_fin * alto)
    x1, x2 = round(x_ini * ancho), round(x_fin * ancho)

    salida = imagen.copy()
    salida[:y1] = 0
    salida[y2:] = 0
    salida[:, :x1] = 0
    salida[:, x2:] = 0
    return salida


def redimensionar(imagen, escala=None, tamano=None, es_mascara=False):
    """Cambia el tamaño de una imagen o de una máscara.

    Parámetros:
        imagen (np.ndarray): imagen o máscara.
        escala (float o None): factor de escala (0.5 = la mitad de alto y de ancho).
        tamano (tuple o None): (ancho, alto) de destino, como en cv.resize. Si
            se indica, tiene prioridad sobre la escala.
        es_mascara (bool): si es True se usa el vecino más cercano, para que la
            máscara siga teniendo solo 0 y 255 (con otra interpolación saldrían
            grises en los bordes).

    Devuelve:
        np.ndarray: imagen o máscara con el nuevo tamaño.
    """
    if tamano is None:
        if escala is None or escala <= 0:
            raise ValueError("indica una escala positiva o un tamano (ancho, alto)")
        alto, ancho = imagen.shape[:2]
        tamano = (max(1, round(ancho * escala)), max(1, round(alto * escala)))

    if es_mascara:
        interpolacion = cv.INTER_NEAREST
    elif tamano[0] < imagen.shape[1]:
        interpolacion = cv.INTER_AREA  # la recomendada por OpenCV para reducir
    else:
        interpolacion = cv.INTER_LINEAR
    return cv.resize(imagen, tamano, interpolation=interpolacion)
