"""Búsqueda de crecimiento de regiones, ronda 2 (rangos más estrechos según bus40).

Lo que vimos en la ronda 1:
    - H es claramente el mejor color, así que se deja fijo.
    - factor > 1.15 empeora -> rango 1.0-1.15
    - iteraciones < 20 empeora; de 20 a 40 da igual
    - percentil < 3 deja pocas semillas -> rango 3.5-7.5
    - tolerancia de H más o menos igual entre 2.5 y 7.5
    - las semillas de Otsu con H casi no se probaron, ahora Optuna puede compararlas bien

Uso:
    uv run python scripts/optimizar.py bus41 --pruebas 60 --nuevo
    uv run python scripts/optimizar.py bus41 --evaluar-test     # al final
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado


def espacio(trial):
    params = {"geometrico": True, "color": "H"}
    params["tolerancia"] = trial.suggest_float("tolerancia_H", 2.5, 8.0)
    params["factor"] = trial.suggest_float("factor", 1.0, 1.15)
    params["iteraciones"] = trial.suggest_int("iteraciones", 20, 40)
    params["semillas"] = trial.suggest_categorical("semillas", ["otsu", "percentil"])
    if params["semillas"] == "percentil":
        params["percentil"] = trial.suggest_float("percentil", 3.5, 7.5)
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": ("crecimiento", params),
        "postprocesado": sugerir_postprocesado(trial),
    }