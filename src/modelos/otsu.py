"""Umbralización de Otsu.

Algoritmo (lo hemos hecho con NumPy y da el mismo umbral que cv.threshold con
THRESH_OTSU):
    1. Se calcula el histograma normalizado del canal, p(i) para i = 0..255.
    2. Cada umbral t separa dos clases, [0, t] y [t+1, 255], con pesos w0, w1
       y medias mu0, mu1.
    3. Se calcula la varianza interclase: w0 * w1 * (mu0 - mu1)^2.
    4. Se elige el t que la hace máxima.

Problema en este dataset: Otsu funciona mejor con dos clases de tamaño parecido,
pero el fondo ocupa ~95 % de la imagen y tiene varias partes (cielo, hojas,
hierba). El umbral acaba separando unas partes del fondo de otras y se marca
mucho fondo como manzana. Por eso probamos también dos variantes:
    - multi-Otsu: 3 clases con 2 umbrales, la manzana es la clase de arriba.
    - Otsu iterado: se vuelve a calcular el umbral solo con los píxeles que
      quedaron por encima del anterior.
"""

import numpy as np

from src.preprocesado import canal as extraer_canal

VARIANTES = ("clasico", "multi", "iterado")


def _histograma(canal_2d, minimo=0):
    """Histograma de 256 niveles, poniendo a 0 los niveles por debajo de minimo.

    Parámetros:
        canal_2d (np.ndarray): canal uint8 de la imagen.
        minimo (int): primer nivel que se tiene en cuenta (lo usa Otsu iterado).

    Devuelve:
        np.ndarray: histograma float64 de 256 posiciones.
    """
    hist = np.bincount(canal_2d.ravel(), minlength=256).astype(np.float64)
    hist[:minimo] = 0
    return hist


def umbral_otsu(hist):
    """Calcula el umbral de Otsu de un histograma.

    Parámetros:
        hist (np.ndarray): histograma de 256 niveles.

    Devuelve:
        int: umbral t. La clase de arriba son los niveles > t, igual que en OpenCV.
    """
    total = hist.sum()
    if total == 0:
        return 0
    p = hist / total
    niveles = np.arange(256)
    w0 = np.cumsum(p)                  # peso de la clase [0, t]
    mu_acum = np.cumsum(p * niveles)   # suma de i * p(i) en [0, t]
    mu_total = mu_acum[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        # misma varianza interclase escrita de otra forma, para dividir solo una vez
        varianza_inter = (mu_total * w0 - mu_acum) ** 2 / (w0 * (1 - w0))
    # los umbrales que dejan una clase vacía dan nan o inf y se descartan
    varianza_inter = np.nan_to_num(varianza_inter, nan=-1.0, posinf=-1.0)
    return int(np.argmax(varianza_inter))


def umbrales_multiotsu(hist):
    """Multi-Otsu con 3 clases: [0, t1), [t1, t2) y [t2, 255].

    Se prueban todas las parejas t1 < t2 a la vez con sumas acumuladas. Maximizar
    la varianza interclase equivale a maximizar la suma, para cada clase, de
    (suma de i * p en la clase)^2 / (peso de la clase).

    Parámetros:
        hist (np.ndarray): histograma de 256 niveles.

    Devuelve:
        tuple: los dos umbrales (t1, t2).
    """
    total = hist.sum()
    if total == 0:
        return 0, 0
    p = hist / total
    # P[k] y M[k]: peso y suma de i * p de los niveles 0..k-1
    P = np.concatenate(([0.0], np.cumsum(p)))
    M = np.concatenate(([0.0], np.cumsum(p * np.arange(256))))

    # matriz con todas las combinaciones de t1 (filas) y t2 (columnas)
    t1 = np.arange(1, 255)[:, None]
    t2 = np.arange(2, 256)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        termino = lambda a, b: np.where(P[b] - P[a] > 0, (M[b] - M[a]) ** 2 / (P[b] - P[a]), 0.0)
        objetivo = termino(0, t1) + termino(t1, t2) + termino(t2, 256)
    # las parejas con t2 <= t1 no tienen sentido
    objetivo = np.where(t2 > t1, objetivo, -np.inf)
    i, j = np.unravel_index(np.argmax(objetivo), objetivo.shape)
    return int(t1[i, 0]), int(t2[0, j])


def umbral(canal_2d, variante="clasico", pasos=2):
    """Calcula el umbral de un canal según la variante de Otsu elegida.

    Parámetros:
        canal_2d (np.ndarray): canal uint8 de la imagen.
        variante (str): "clasico", "multi" o "iterado".
        pasos (int): veces que se repite Otsu en la variante iterado.

    Devuelve:
        int: umbral. Los píxeles de manzana son los que valen >= umbral.
    """
    if variante == "clasico":
        # +1 porque umbral_otsu deja la clase de arriba en > t
        return umbral_otsu(_histograma(canal_2d)) + 1
    if variante == "multi":
        # nos quedamos con el segundo umbral, el de la clase de arriba
        return umbrales_multiotsu(_histograma(canal_2d))[1]
    if variante == "iterado":
        t = -1
        for _ in range(pasos):
            # cada vuelta solo mira los niveles por encima del umbral anterior
            hist = _histograma(canal_2d, minimo=t + 1)
            if hist.sum() == 0:
                break
            t = umbral_otsu(hist)
        return t + 1
    raise ValueError(f"variante desconocida '{variante}'. Opciones: {VARIANTES}")


def _segmentar_canal(imagen, canal, variante, pasos, invertir):
    """Aplica Otsu a un solo canal. Los parámetros son los mismos que en otsu().

    Devuelve:
        np.ndarray: máscara uint8 0/255.
    """
    valores = extraer_canal(imagen, canal)
    if invertir:
        valores = 255 - valores  # la manzana pasa a ser la parte alta del histograma
    t = umbral(valores, variante, pasos)
    return np.where(valores >= t, 255, 0).astype(np.uint8)


def otsu(imagen, canal="Cr", variante="clasico", pasos=2, invertir=False):
    """Segmenta las manzanas con Otsu sobre un único canal.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        canal (str): "gris", "Cr", "a", "b", "H", "S", "V"... (ver src/preprocesado/color.py).
        variante (str): "clasico" (2 clases), "multi" (3 clases, se queda la de
            arriba) o "iterado" (repite Otsu sobre la parte alta).
        pasos (int): repeticiones de la variante iterado.
        invertir (bool): True si la manzana es más oscura que el fondo en ese
            canal (por ejemplo en H).

    Devuelve:
        np.ndarray: máscara uint8 (0 fondo, 255 manzana).
    """
    return _segmentar_canal(imagen, canal, variante, pasos, invertir)


def otsu_combinado(imagen, canales=("Cr", "b"), operacion="and", variante="multi", pasos=2, invertir=()):
    """Otsu en varios canales, juntando las máscaras.

    Cr separa bien las manzanas rojas y b* las amarillas, pero ninguno sirve
    para las dos. Con "and" se gana precisión y con "or" se gana recall.

    Parámetros:
        imagen (np.ndarray): imagen BGR uint8.
        canales (tuple): canales que se umbralizan.
        operacion (str): "and" u "or".
        variante, pasos: igual que en otsu().
        invertir (tuple): canales que hay que invertir, por ejemplo ("H",).

    Devuelve:
        np.ndarray: máscara uint8 0/255.
    """
    if operacion not in ("and", "or"):
        raise ValueError("operacion debe ser 'and' u 'or'")
    mascaras = [_segmentar_canal(imagen, c, variante, pasos, c in invertir) for c in canales]
    resultado = mascaras[0]
    # se juntan las máscaras de una en una
    for m in mascaras[1:]:
        resultado = np.bitwise_and(resultado, m) if operacion == "and" else np.bitwise_or(resultado, m)
    return resultado
