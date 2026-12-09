"""Carga de imágenes y máscaras, y reparto en ajuste, validación y test.

Estructura de carpetas (data/ no se sube a GitHub):
    data/train/imagenes/  y  data/train/mascaras/   -> 100 imágenes (img_000 ... img_099)
    data/test/imagenes/   y  data/test/mascaras/    -> 30 imágenes de test (img_150 ... img_179)
Las máscaras valen 0 en el fondo y 255 en la manzana.

Cómo repartimos los datos:
    - Las 100 de train están en 5 folds fijos, guardados en src/particion.json.
    - 4 folds (80 imágenes) son de ajuste: con ellos se eligen los hiperparámetros.
    - 1 fold (20 imágenes) es de validación: la mejor configuración se mide ahí una vez.
    - El test solo se usa al final.

Ejemplo:
    from src.datos import cargar_pareja, nombres, fold_de

    for nombre in nombres("ajuste"):         # "train", "ajuste", "validacion" o "test"
        imagen, mascara = cargar_pareja(nombre)
        fold = fold_de(nombre)               # 0..4 (solo imágenes de train)
"""

import json
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "data"
DIRECTORIOS = {
    "train": DIR_DATOS / "train",
    "test": DIR_DATOS / "test",
}
# rutas por defecto (train), las usaba el código antiguo
DIR_IMAGENES = DIRECTORIOS["train"] / "imagenes"
DIR_MASCARAS = DIRECTORIOS["train"] / "mascaras"
RUTA_PARTICION = Path(__file__).resolve().parent / "particion.json"

CONJUNTOS = ("train", "test")
# ajuste y validacion no son carpetas, salen de los folds
SUBCONJUNTOS = ("ajuste", "validacion")
FOLD_VALIDACION_POR_DEFECTO = 4


def _comprobar_estructura():
    """Lanza un error si data/ todavía tiene la estructura antigua (sin train y test)."""
    if (DIR_DATOS / "imagenes").exists() and not DIRECTORIOS["train"].exists():
        raise FileNotFoundError(
            "La estructura de data/ ha cambiado. Mueve data/imagenes y data/mascaras a "
            "data/train/imagenes y data/train/mascaras, y pon el test de Moodle en "
            "data/test/imagenes y data/test/mascaras (ver README)."
        )


def listar_disponibles(conjunto="train"):
    """Busca las imágenes de una carpeta que tienen su máscara.

    Parámetros:
        conjunto (str): "train" o "test".

    Devuelve:
        list: nombres de las imágenes sin la extensión .png, ordenados.

    Errores:
        FileNotFoundError: si alguna imagen no tiene máscara (o al revés) o la carpeta está vacía.
    """
    if conjunto not in CONJUNTOS:
        raise ValueError(f"conjunto desconocido '{conjunto}'. Opciones: {CONJUNTOS}")
    _comprobar_estructura()
    carpeta = DIRECTORIOS[conjunto]
    imagenes = {p.stem for p in (carpeta / "imagenes").glob("*.png")}
    mascaras = {p.stem for p in (carpeta / "mascaras").glob("*.png")}
    # diferencia simétrica: nombres que están en una carpeta pero no en la otra
    sin_pareja = imagenes ^ mascaras
    if sin_pareja:
        raise FileNotFoundError(f"{conjunto}: imágenes o máscaras sin pareja: {sorted(sin_pareja)}")
    if not imagenes:
        raise FileNotFoundError(f"no hay imágenes en {carpeta / 'imagenes'}. ¿Has colocado el dataset? (ver README)")
    return sorted(imagenes)


@lru_cache(maxsize=None)
def _ubicacion(nombre):
    """Devuelve la carpeta (data/train o data/test) donde está una imagen.

    Se guarda en caché para no buscar en disco cada vez.

    Parámetros:
        nombre (str): nombre de la imagen sin extensión.

    Devuelve:
        Path: carpeta del conjunto al que pertenece.
    """
    _comprobar_estructura()
    encontradas = [c for c, d in DIRECTORIOS.items() if (d / "imagenes" / f"{nombre}.png").exists()]
    if not encontradas:
        raise FileNotFoundError(f"no existe {nombre}.png ni en data/train ni en data/test")
    # una misma imagen no puede estar en train y en test
    if len(encontradas) > 1:
        raise ValueError(f"{nombre}.png está a la vez en train y en test: los conjuntos no se pueden mezclar")
    return DIRECTORIOS[encontradas[0]]


def cargar_imagen(nombre):
    """Lee una imagen en color.

    Parámetros:
        nombre (str): nombre de la imagen sin extensión.

    Devuelve:
        np.ndarray: imagen BGR uint8, igual que cv.imread.
    """
    ruta = _ubicacion(nombre) / "imagenes" / f"{nombre}.png"
    imagen = cv.imread(str(ruta), cv.IMREAD_COLOR)
    if imagen is None:
        raise FileNotFoundError(f"no se pudo leer {ruta}")
    return imagen


def cargar_mascara(nombre):
    """Lee la máscara de referencia de una imagen.

    Parámetros:
        nombre (str): nombre de la imagen sin extensión.

    Devuelve:
        np.ndarray: máscara uint8 con valores 0 y 255.
    """
    ruta = _ubicacion(nombre) / "mascaras" / f"{nombre}.png"
    mascara = cv.imread(str(ruta), cv.IMREAD_GRAYSCALE)
    if mascara is None:
        raise FileNotFoundError(f"no se pudo leer {ruta}")
    # por si la máscara tiene algún gris en los bordes
    return np.where(mascara > 127, 255, 0).astype(np.uint8)


def cargar_pareja(nombre):
    """Lee una imagen junto con su máscara y comprueba que miden lo mismo.

    Parámetros:
        nombre (str): nombre de la imagen sin extensión (de train o de test).

    Devuelve:
        tuple: (imagen BGR uint8, máscara uint8 0/255).
    """
    imagen = cargar_imagen(nombre)
    mascara = cargar_mascara(nombre)
    if imagen.shape[:2] != mascara.shape:
        raise ValueError(f"{nombre}: la imagen {imagen.shape[:2]} y la máscara {mascara.shape} no miden lo mismo")
    return imagen, mascara


def leer_particion():
    """Lee el archivo src/particion.json.

    Devuelve:
        dict: con k, semilla, la lista de folds y el fold de validación.

    Errores:
        FileNotFoundError: si el archivo no existe.
        ValueError: si tiene el formato antiguo, sin folds.
    """
    if not RUTA_PARTICION.exists():
        raise FileNotFoundError(
            f"no existe {RUTA_PARTICION.name}. Créala una sola vez con: "
            "uv run python scripts/crear_particion.py"
        )
    with open(RUTA_PARTICION, encoding="utf-8") as f:
        particion = json.load(f)
    if "folds" not in particion:
        raise ValueError(
            f"{RUTA_PARTICION.name} tiene el formato antiguo (70/30). Haz git pull para tener "
            "la versión con folds, o créala con: uv run python scripts/crear_particion.py --forzar"
        )
    return particion


def folds():
    """Devuelve los 5 folds de train, comprobando que tenemos todas sus imágenes.

    Devuelve:
        list: una lista de nombres de imagen por cada fold.
    """
    particion = leer_particion()
    disponibles = set(listar_disponibles("train"))
    faltan = sorted({n for f in particion["folds"] for n in f} - disponibles)
    if faltan:
        raise FileNotFoundError(f"la partición incluye imágenes que no tienes en data/train: {faltan[:5]}...")
    return [list(f) for f in particion["folds"]]


@lru_cache(maxsize=None)
def _mapa_folds():
    """Diccionario nombre de imagen -> número de fold, guardado en caché."""
    return {n: i for i, lista in enumerate(leer_particion()["folds"]) for n in lista}


def fold_de(nombre):
    """Devuelve el número de fold (0-4) de una imagen de train, o None si es de test."""
    return _mapa_folds().get(nombre)


def fold_validacion():
    """Devuelve qué fold se usa como validación (por defecto el 4).

    Devuelve:
        int: índice del fold de validación, leído de particion.json.
    """
    particion = leer_particion()
    indice = particion.get("fold_validacion", FOLD_VALIDACION_POR_DEFECTO)
    if not 0 <= indice < len(particion["folds"]):
        raise ValueError(f"fold_validacion = {indice} no existe en {RUTA_PARTICION.name}")
    return indice


def folds_ajuste():
    """Devuelve los folds de ajuste, es decir, todos menos el de validación."""
    validacion = fold_validacion()
    return [f for i, f in enumerate(folds()) if i != validacion]


def nombres(conjunto="test"):
    """Devuelve los nombres de las imágenes de un conjunto.

    Parámetros:
        conjunto (str): uno de estos:
            - "train": las 100 de data/train.
            - "ajuste": las 80 con las que se eligen los hiperparámetros.
            - "validacion": las 20 reservadas para medir la mejor configuración.
            - "test": las 30 de data/test.

    Devuelve:
        list: nombres de las imágenes ordenados.
    """
    if conjunto not in CONJUNTOS + SUBCONJUNTOS:
        raise ValueError(f"conjunto desconocido '{conjunto}'. Opciones: {CONJUNTOS + SUBCONJUNTOS}")
    if conjunto == "test":
        return listar_disponibles("test")
    if conjunto == "ajuste":
        return sorted(n for f in folds_ajuste() for n in f)
    if conjunto == "validacion":
        return sorted(folds()[fold_validacion()])
    return sorted(n for f in folds() for n in f)
