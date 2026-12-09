"""Búsqueda con Optuna de K-means, ronda 1.

Optuna ajusta a la vez preprocesado, modelo y postprocesado con las imágenes
de ajuste. Rangos elegidos a partir de la rejilla (exp60-exp62):
    - características: ab o Cr_b (bgr y lab, que incluyen el brillo, fueron
      claramente peores).
    - K: de 3 a 16. Con un solo clúster el mejor K fue pequeño (7), pero con la
      regla relativa, que elige varios, seguía mejorando al subir K.
    - selección del clúster manzana: las cuatro reglas; el margen solo para la relativa.

Uso:
    uv run python scripts/optimizar.py bus60 --pruebas 150
    uv run python scripts/optimizar.py bus60 --evaluar-test     # al final
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado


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
