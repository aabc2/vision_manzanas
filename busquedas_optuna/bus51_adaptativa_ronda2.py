"""Búsqueda con Optuna de la umbralización adaptativa, ronda 2.

En bus50 el mejor cierre salió en el borde del rango (9, el máximo), así que
aquí se amplía la zona de búsqueda:
    - cierre hasta 15 (y apertura hasta 15, por simetría),
    - bloque hasta 701 (el mejor fue 391, lejos del borde, pero por si acaso).


Uso:
    uv run python scripts/optimizar.py bus51 --pruebas 150
    uv run python scripts/optimizar.py bus51 --evaluar-test     # al final, una vez
"""

from src.optimizacion import sugerir_preprocesado

# solo las combinaciones, b y Cr solos fueron peores
CANALES = {
    "Cr_and_b": ("adaptativa_combinada", {"canales": ("Cr", "b"), "operacion": "and"}),
    "Cr_or_b": ("adaptativa_combinada", {"canales": ("Cr", "b"), "operacion": "or"}),
}

PUNTOS_DE_PARTIDA = [
    # mejor de la ronda 1, se lee de busquedas_optuna/mejores/bus50_adaptativa_ronda1.json
    "bus50_adaptativa_ronda1",
]


def espacio(trial):
    """Define los valores que puede probar Optuna en cada prueba.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        dict: experimento con el formato de src/evaluacion.py.
    """
    modelo, params = CANALES[trial.suggest_categorical("canal", list(CANALES))]
    params = dict(params)  # copia para no modificar el diccionario de arriba
    params["metodo"] = trial.suggest_categorical("metodo", ["media", "gaussiana", "niblack"])
    params["bloque"] = trial.suggest_int("bloque", 51, 701, step=2)
    params["C"] = trial.suggest_int("C", -50, 0)
    if params["metodo"] == "niblack":
        params["k"] = trial.suggest_float("k", 0.0, 1.5)

    # postprocesado propio, con apertura y cierre hasta 15
    post = []
    k_apertura = trial.suggest_categorical("post_apertura", [0, 3, 5, 7, 9, 11, 13, 15])
    k_cierre = trial.suggest_categorical("post_cierre", [0, 3, 5, 7, 9, 11, 13, 15])
    area = trial.suggest_int("post_area", 0, 400, step=20)
    if k_apertura:
        post.append(("apertura", {"k": k_apertura}))
    if k_cierre:
        post.append(("cierre", {"k": k_cierre}))
    if area:
        post.append(("filtrar_area", {"minima": area}))

    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": (modelo, params),
        "postprocesado": post,
    }