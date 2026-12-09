"""Búsqueda con Optuna de K-means, ronda 2.

En bus60, con 100 pruebas (60 completas), Optuna no llegó a la mejor
combinación de la rejilla aunque estaba dentro de su zona de búsqueda: se
quedó en max_Cr con K = 6. El problema no era la zona sino el número de
pruebas, así que:
    - el espacio de búsqueda es el mismo que en bus60,
    - se hacen más pruebas (300),
    - empieza probando lo mejor de la rejilla y lo mejor de bus60 (puntos de
      partida), así que nunca acaba por debajo de ellos en ajuste.

Uso:
    uv run python scripts/optimizar.py bus61 --pruebas 300
    uv run python scripts/optimizar.py bus61 --evaluar-test     # al final, una vez
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado

PUNTOS_DE_PARTIDA = [
    # mejor de la rejilla (exp62_kmeans_post_sin)
    {"caracteristicas": "Cr_b", "k": 12, "seleccion": "relativa", "margen": 30.0,
     "preprocesado": "P2_bilateral", "post_apertura": 0, "post_cierre": 0, "post_area": 0},
    # mejor de la primera ronda de Optuna (bus60, prueba 97)
    {"caracteristicas": "Cr_b", "k": 6, "seleccion": "max_Cr",
     "preprocesado": "P2_bilateral", "post_apertura": 0, "post_cierre": 9, "post_area": 20},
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
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": ("kmeans", params),
        "postprocesado": sugerir_postprocesado(trial),
    }
