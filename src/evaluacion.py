"""Ejecuta un experimento sobre un conjunto de imágenes y guarda los resultados.

Un experimento es un diccionario así:

    {
        "nombre": "exp30_otsu_multi_Cr",              # carpeta en resultados/ (única)
        "descripcion": "Línea base sin preprocesado", # opcional, para la memoria
        "preprocesado": [("gaussiano", {"k": 5})],    # pasos de src.preprocesado ([] = ninguno)
        "modelo": ("otsu", {"canal": "Cr"}),           # nombre en src.modelos y sus parámetros
        "postprocesado": [("apertura", {"k": 5})],    # opcional, pasos de src.postprocesado
        "escala": 1.0,                                # opcional, < 1 para acelerar modelos lentos
    }

Para cada imagen: cargar -> preprocesar -> (reducir) -> modelo -> (ampliar) -> postprocesar -> métricas.
Las métricas siempre se calculan a tamaño real, contra la máscara original.

Conjuntos posibles: "ajuste" (80), "validacion" (20), "train" (100) y "test".
En ajuste y train también se guarda el Dice de cada fold.

Se guarda en resultados/<nombre>/ (test) o resultados/<nombre>__<conjunto>/ (el resto):
    metricas.csv   una fila por imagen
    resumen.json   la configuración y las métricas medias
    mascaras/      las máscaras predichas
    figuras/       original | referencia | predicción | superposición

Cada resultado lleva una etiqueta con la versión del protocolo, y resumen.py
oculta los de versiones anteriores:
    sin etiqueta        -> partición antigua 70/30
    "cv5_train+test"    -> se elegía con los 5 folds (100 imágenes)
    la actual           -> se elige con 80 de ajuste, se valida con 20 y al final test
"""

import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from src import datos, metricas, modelos, postprocesado, visualizacion
from src.preprocesado import aplicar as preprocesar
from src.preprocesado import describir as describir_pre
from src.preprocesado import redimensionar

DIR_RESULTADOS = datos.RAIZ / "resultados"
# versión actual del protocolo (ver arriba)
PROTOCOLO = "cv4_ajuste80+val20+test"
CONJUNTOS_CON_FOLDS = ("train", "ajuste")
CLAVES_VALIDAS = {"nombre", "descripcion", "preprocesado", "modelo", "postprocesado", "escala"}


def validar(config):
    """Revisa que el experimento esté bien escrito antes de ejecutarlo.

    Parámetros:
        config (dict): experimento con el formato explicado arriba.

    Errores:
        ValueError: si falta alguna clave, sobra alguna, el nombre no sirve
            como carpeta, la escala no es válida o el modelo no existe.
    """
    desconocidas = set(config) - CLAVES_VALIDAS
    if desconocidas:
        raise ValueError(f"claves desconocidas en el experimento: {sorted(desconocidas)}")
    for clave in ("nombre", "preprocesado", "modelo"):
        if clave not in config:
            raise ValueError(f"falta la clave '{clave}' en el experimento")
    nombre = config["nombre"]
    # el nombre se usa como carpeta, así que no puede tener caracteres raros
    if not nombre or any(c in nombre for c in r' /\:*?"<>|'):
        raise ValueError(f"nombre de experimento no válido para una carpeta: '{nombre}'")
    escala = config.get("escala", 1.0)
    if not 0 < escala <= 1:
        raise ValueError(f"la escala debe estar en (0, 1], no {escala}")
    modelo, _ = config["modelo"]
    if modelo not in modelos.MODELOS and modelo not in modelos.ENTRENABLES:
        raise ValueError(f"modelo desconocido '{modelo}'")


def _preparar_entrada(imagen, pasos, escala):
    """Preprocesa la imagen y, si la escala es menor que 1, la reduce."""
    entrada = preprocesar(imagen, pasos)
    return redimensionar(entrada, escala) if escala < 1 else entrada


def _normalizar_prediccion(prediccion, alto, ancho, nombre_imagen):
    """Deja la salida del modelo como máscara 0/255 a tamaño real.

    Parámetros:
        prediccion (np.ndarray): lo que devuelve el modelo.
        alto, ancho (int): tamaño original de la imagen.
        nombre_imagen (str): para el mensaje de error.

    Devuelve:
        np.ndarray: máscara uint8 0/255 de tamaño (alto, ancho).
    """
    if not isinstance(prediccion, np.ndarray) or prediccion.ndim != 2:
        raise ValueError(f"{nombre_imagen}: el modelo debe devolver una máscara 2D, "
                         f"no {getattr(prediccion, 'shape', type(prediccion))}")
    prediccion = np.where(prediccion > 0, 255, 0).astype(np.uint8)
    # si se trabajó a escala reducida, se vuelve al tamaño original
    if prediccion.shape != (alto, ancho):
        prediccion = redimensionar(prediccion, tamano=(ancho, alto), es_mascara=True)
    return prediccion


def ejecutar(config, conjunto="test", guardar_figuras=True, verbose=True):
    """Ejecuta un experimento sobre un conjunto de imágenes y guarda todo en resultados/.

    Parámetros:
        config (dict): experimento con el formato explicado arriba.
        conjunto (str): "ajuste", "validacion", "train" o "test".
        guardar_figuras (bool): si es True se guarda una figura por imagen.
        verbose (bool): si es True se va mostrando el progreso por pantalla.

    Devuelve:
        dict: lo mismo que se guarda en resumen.json (configuración y métricas).
    """
    validar(config)
    nombre = config["nombre"]
    pasos_pre = config["preprocesado"]
    modelo, params = config["modelo"]
    pasos_post = config.get("postprocesado", [])
    escala = config.get("escala", 1.0)

    # test va en resultados/<nombre>/ y el resto en <nombre>__<conjunto>/ para no pisarse
    carpeta = DIR_RESULTADOS / (nombre if conjunto == "test" else f"{nombre}__{conjunto}")
    if carpeta.exists():
        shutil.rmtree(carpeta)  # se borra para no mezclar con una ejecución anterior
    (carpeta / "mascaras").mkdir(parents=True)

    def log(texto):
        """Imprime el texto solo si verbose es True."""
        if verbose:
            print(texto, flush=True)

    log(f"\n=== {nombre} ({conjunto}) ===")
    log(f"  preprocesado:  {describir_pre(pasos_pre)}")
    log(f"  modelo:        {modelo} {params}")
    log(f"  postprocesado: {postprocesado.describir(pasos_post)}")
    if escala < 1:
        log(f"  escala:        {escala}")

    # solo para modelos entrenables: nunca se entrena con las imágenes que se evalúan
    imagenes_train = mascaras_train = None
    tiempo_entrenamiento = 0.0
    if modelos.es_entrenable(modelo):
        if conjunto not in ("validacion", "test"):
            raise ValueError("los métodos entrenables solo se evalúan sobre validacion o test, "
                             "para no evaluar con lo aprendido")
        # para validación se entrena con las 80 de ajuste y para test con las 100 de train
        conjunto_entrenamiento = "ajuste" if conjunto == "validacion" else "train"
        log(f"  entrenando con el conjunto {conjunto_entrenamiento}...")
        imagenes_train, mascaras_train = [], []
        for n in datos.nombres(conjunto_entrenamiento):
            imagen, mascara = datos.cargar_pareja(n)
            imagenes_train.append(_preparar_entrada(imagen, pasos_pre, escala))
            mascaras_train.append(redimensionar(mascara, escala, es_mascara=True) if escala < 1 else mascara)
        inicio = time.perf_counter()
    segmentar = modelos.preparar(modelo, params, imagenes_train, mascaras_train)
    if imagenes_train is not None:
        tiempo_entrenamiento = time.perf_counter() - inicio
        log(f"  entrenado en {tiempo_entrenamiento:.1f} s")

    # evaluar imagen a imagen
    filas = []
    lista = datos.nombres(conjunto)
    for i, n in enumerate(lista, 1):
        imagen, referencia = datos.cargar_pareja(n)
        alto, ancho = referencia.shape

        # el tiempo incluye preprocesado, modelo y postprocesado
        inicio = time.perf_counter()
        entrada = _preparar_entrada(imagen, pasos_pre, escala)
        prediccion = _normalizar_prediccion(segmentar(entrada), alto, ancho, n)
        prediccion = postprocesado.aplicar(prediccion, pasos_post)
        tiempo = time.perf_counter() - inicio

        fila = {"imagen": n, "tiempo_s": round(tiempo, 4)}
        if conjunto in CONJUNTOS_CON_FOLDS:
            fila["fold"] = datos.fold_de(n)
        fila.update(metricas.calcular(prediccion, referencia))
        filas.append(fila)

        cv.imwrite(str(carpeta / "mascaras" / f"{n}.png"), prediccion)
        if guardar_figuras:
            fig = visualizacion.figura_comparacion(imagen, referencia, prediccion, f"{nombre} · {n}", fila)
            visualizacion.guardar(fig, carpeta / "figuras" / f"{n}.png", dpi=80)
        log(f"  [{i:3d}/{len(lista)}] {n}  iou {fila['iou']:.3f}  dice {fila['dice']:.3f}  ({tiempo:.2f} s)")

    # guardar resultados
    with open(carpeta / "metricas.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)

    resumen = metricas.agregar(filas)
    resumen["tiempo_medio_s"] = float(np.mean([f["tiempo_s"] for f in filas]))
    resumen["tiempo_entrenamiento_s"] = round(tiempo_entrenamiento, 2)
    if conjunto in CONJUNTOS_CON_FOLDS:
        resumen.update(resumen_folds(filas))
    salida = {
        "nombre": nombre,
        "descripcion": config.get("descripcion", ""),
        "conjunto": conjunto,
        "protocolo": PROTOCOLO,
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "preprocesado": describir_pre(pasos_pre),
        "modelo": modelo,
        "parametros_modelo": params,
        "postprocesado": postprocesado.describir(pasos_post),
        "escala": escala,
        "config": config,
        "resumen": resumen,
    }
    with open(carpeta / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False, default=str)

    log(f"  -> IoU {resumen['media_iou']:.3f} ± {resumen['std_iou']:.3f}   "
        f"Dice {resumen['media_dice']:.3f} ± {resumen['std_dice']:.3f}   "
        f"({resumen['tiempo_medio_s']:.2f} s/imagen)")
    if conjunto in CONJUNTOS_CON_FOLDS:
        log(f"     Dice por fold: {', '.join(f'{d:.3f}' for d in resumen['dice_por_fold'])}   "
            f"-> {resumen['media_dice_folds']:.3f} ± {resumen['std_dice_folds']:.3f} entre folds")
    log(f"  resultados en {carpeta.relative_to(datos.RAIZ)}/")
    return salida


def resumen_folds(filas, clave="dice"):
    """Calcula la media de una métrica en cada fold, y la media y desviación entre folds.

    Si la desviación entre folds es pequeña, la configuración funciona parecido
    con cualquier grupo de imágenes, es decir, es estable.

    Parámetros:
        filas (list): métricas por imagen, cada una con su fold.
        clave (str): métrica que se resume.

    Devuelve:
        dict: <clave>_por_fold, media_<clave>_folds y std_<clave>_folds.
    """
    por_fold = {}
    for fila in filas:
        por_fold.setdefault(fila["fold"], []).append(fila[clave])
    medias = [float(np.mean(por_fold[f])) for f in sorted(por_fold)]
    return {
        f"{clave}_por_fold": medias,
        f"media_{clave}_folds": float(np.mean(medias)),
        f"std_{clave}_folds": float(np.std(medias)),
    }


def cargar_resumenes(directorio=DIR_RESULTADOS):
    """Lee todos los resumen.json que hay dentro de resultados/.

    Parámetros:
        directorio (Path): carpeta donde buscar.

    Devuelve:
        list: un diccionario por cada resumen.json encontrado.
    """
    resumenes = []
    for ruta in sorted(Path(directorio).glob("*/resumen.json")):
        with open(ruta, encoding="utf-8") as f:
            resumenes.append(json.load(f))
    return resumenes
