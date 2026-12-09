"""Búsqueda con Optuna de K-means, ronda 2.

Lo que salió en bus60:
    - la mejor prueba fue la última (149 de 150), así que la búsqueda todavía
      estaba mejorando: aquí se hacen más pruebas (300).
    - el mejor cierre salió en el borde del rango (9, el máximo), así que el
      cierre se amplía hasta 15 (y la apertura también, por simetría), igual
      que en la ronda 2 de la adaptativa.

Uso:
    uv run python scripts/optimizar.py bus61 --pruebas 300
    uv run python scripts/optimizar.py bus61 --evaluar-test     # al final, una vez
"""

from src.optimizacion import sugerir_preprocesado

PUNTOS_DE_PARTIDA = [
    # mejor de la ronda 1, se lee de busquedas_optuna/mejores/bus60_kmeans_ronda1.json
    "bus60_kmeans_ronda1",
]


def espacio(trial):
    """Define los valores que puede probar Optuna en cada prueba.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        dict: experimento con el formato de src/evaluacion.py.
    """
    params = {
        "caracteristicas": trial.suggest_categorical("caracteristicas", ["ab", "Cr_b"]),
        "k": trial.suggest_int("k", 3, 16),
        "seleccion": trial.suggest_categorical("seleccion", ["max_Cr", "max_suma", "max_Cr_o_max_b", "relativa"]),
    }
    # el margen solo se usa con la selección relativa
    if params["seleccion"] == "relativa":
        params["margen"] = trial.suggest_float("margen", 10.0, 50.0)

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
        "modelo": ("kmeans", params),
        "postprocesado": post,
    }

