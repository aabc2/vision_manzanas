"""Registro de los métodos de segmentación.

Aquí se juntan todos los modelos para poder usarlos solo con su nombre.

Hay dos tipos:
    1. Sin entrenamiento: metodo(imagen_bgr, **params) -> máscara uint8 0/255.
       Van en el diccionario de modelos.
    2. Con entrenamiento: entrenar(imagenes, mascaras, **params) -> segmentador.
       Van en el diccionario de entrenables (ahora mismo vacío).

Los nombres quedan guardados en experimentos y resultados, mejor no cambiarlos.
"""

from . import adaptativa
from . import kmeans
from . import otsu, regiones
from . import umbral_global, watershed

# nombre del método -> función que segmenta una imagen
MODELOS = {
    "otsu": otsu.otsu,
    "otsu_combinado": otsu.otsu_combinado,
    "crecimiento": regiones.crecimiento,
    "adaptativa": adaptativa.adaptativa,
    "adaptativa_combinada": adaptativa.adaptativa_combinada,
    "kmeans": kmeans.kmeans,
    "umbral_global": umbral_global.umbral_global,
    "watershed": watershed.watershed,
}

# nombre del método -> función que entrena y devuelve un segmentador
ENTRENABLES = {
}


def preparar(nombre, params=None, imagenes_train=None, mascaras_train=None):
    """Devuelve una función que recibe una imagen y devuelve su máscara.

    Si el método es entrenable, primero se entrena con las imágenes de train.

    Parámetros:
        nombre (str): nombre del método.
        params (dict o None): hiperparámetros del método.
        imagenes_train (list o None): imágenes para entrenar (solo entrenables).
        mascaras_train (list o None): máscaras de esas imágenes.

    Devuelve:
        callable: función imagen_bgr -> máscara uint8 0/255.
    """
    # copia para no modificar el diccionario del experimento
    params = dict(params or {})
    if nombre in MODELOS:
        funcion = MODELOS[nombre]
        # se fijan los parámetros y solo queda pasarle la imagen
        return lambda imagen: funcion(imagen, **params)
    if nombre in ENTRENABLES:
        if not imagenes_train:
            raise ValueError(f"el método '{nombre}' necesita imágenes de entrenamiento")
        return ENTRENABLES[nombre](imagenes_train, mascaras_train, **params)
    raise ValueError(f"método desconocido '{nombre}'. Opciones: {sorted(MODELOS) + sorted(ENTRENABLES)}")


def es_entrenable(nombre):
    """Devuelve True si el método necesita entrenamiento."""
    return nombre in ENTRENABLES
