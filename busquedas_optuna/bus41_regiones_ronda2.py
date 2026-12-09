"""Búsqueda con Optuna del crecimiento de regiones, ronda 2.

Los rangos se estrechan según lo que salió en la ronda 1 (bus40):
    - H es el mejor color, así que se deja fijo.
    - factor mayor que 1.15 empeora, así que el rango pasa a 1.0-1.15.
    - menos de 20 iteraciones empeora; de 20 a 40 da igual.
    - la tolerancia de H da más o menos lo mismo entre 2.5 y 7.5.

Uso:
    uv run python scripts/optimizar.py bus41 --pruebas 60 --nuevo
    uv run python scripts/optimizar.py bus41 --evaluar-test     # al final
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado


def espacio(trial):
    """Define los valores que puede probar Optuna en cada prueba.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        dict: experimento con el formato de src/evaluacion.py.
    """
    # color fijo en H, que fue el mejor en la ronda 1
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
