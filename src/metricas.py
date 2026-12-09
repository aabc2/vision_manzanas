"""Métricas de segmentación calculadas con NumPy.

Se compara la máscara predicha con la de referencia píxel a píxel (todo lo que
no sea 0 cuenta como manzana):
    TP = manzana bien detectada        FP = fondo marcado como manzana
    FN = manzana que no se detecta     TN = fondo bien detectado

    exactitud     (TP+TN) / total   -> aquí sirve poco, el fondo es ~95 % de la imagen
    precision     TP / (TP+FP)      -> de lo que marcamos, cuánto es manzana
    recall        TP / (TP+FN)      -> de las manzanas reales, cuánto encontramos
    especificidad TN / (TN+FP)
    fpr           FP / (FP+TN)      -> 1 - especificidad
    iou           TP / (TP+FP+FN)   -> índice de Jaccard
    dice          2TP / (2TP+FP+FN) -> es lo mismo que el F1 a nivel de píxel

Si sale 0/0 (imagen sin manzanas y predicción vacía) devolvemos 1, porque la
predicción es correcta. Así no aparecen NaN.
"""

import numpy as np

NOMBRES = ("exactitud", "precision", "recall", "especificidad", "fpr", "iou", "dice")


def matriz_confusion(prediccion, referencia):
    """Cuenta los aciertos y fallos de una predicción.

    Parámetros:
        prediccion (np.ndarray): máscara predicha.
        referencia (np.ndarray): máscara de referencia, del mismo tamaño.

    Devuelve:
        tuple: (TP, FP, FN, TN) en número de píxeles.
    """
    if prediccion.shape != referencia.shape:
        raise ValueError(f"tamaños distintos: predicción {prediccion.shape}, referencia {referencia.shape}")
    pred = prediccion > 0
    ref = referencia > 0
    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred & ~ref))
    fn = int(np.count_nonzero(~pred & ref))
    # el resto de píxeles son TN
    tn = int(pred.size - tp - fp - fn)
    return tp, fp, fn, tn


def _cociente(numerador, denominador, si_cero=1.0):
    """Divide y, si el denominador es 0, devuelve si_cero en vez de dar error."""
    return numerador / denominador if denominador > 0 else si_cero


def desde_confusion(tp, fp, fn, tn):
    """Calcula todas las métricas a partir de la matriz de confusión.

    Parámetros:
        tp, fp, fn, tn (int): valores de la matriz de confusión.

    Devuelve:
        dict: nombre de la métrica -> valor entre 0 y 1.
    """
    return {
        "exactitud": _cociente(tp + tn, tp + fp + fn + tn),
        "precision": _cociente(tp, tp + fp),
        "recall": _cociente(tp, tp + fn),
        "especificidad": _cociente(tn, tn + fp),
        # aquí 0/0 significa que no hay falsos positivos, así que vale 0
        "fpr": _cociente(fp, fp + tn, si_cero=0.0),
        "iou": _cociente(tp, tp + fp + fn),
        "dice": _cociente(2 * tp, 2 * tp + fp + fn),
    }


def calcular(prediccion, referencia):
    """Calcula las métricas de una imagen.

    Parámetros:
        prediccion (np.ndarray): máscara predicha.
        referencia (np.ndarray): máscara de referencia.

    Devuelve:
        dict: tp, fp, fn, tn y todas las métricas.
    """
    tp, fp, fn, tn = matriz_confusion(prediccion, referencia)
    resultado = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    resultado.update(desde_confusion(tp, fp, fn, tn))
    return resultado


def agregar(filas):
    """Resume las métricas de varias imágenes.

    Se calculan dos tipos de resumen:
        - media_<m> y std_<m>: media y desviación por imagen, todas pesan igual.
          Es la que usamos para comparar.
        - global_<m>: sumando TP, FP, FN y TN de todas las imágenes, así pesan
          más las que tienen más manzanas.

    Parámetros:
        filas (list): un diccionario de métricas por imagen (lo que devuelve calcular).

    Devuelve:
        dict: número de imágenes y las medias, desviaciones y valores globales.
    """
    if not filas:
        raise ValueError("no hay filas que agregar")
    resumen = {"n_imagenes": len(filas)}
    for m in NOMBRES:
        valores = np.array([fila[m] for fila in filas], dtype=float)
        resumen[f"media_{m}"] = float(valores.mean())
        resumen[f"std_{m}"] = float(valores.std())
    totales = [sum(fila[k] for fila in filas) for k in ("tp", "fp", "fn", "tn")]
    for m, valor in desde_confusion(*totales).items():
        resumen[f"global_{m}"] = valor
    return resumen
