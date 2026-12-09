"""Búsqueda con Optuna del crecimiento de regiones, ronda 1.

Rangos sacados de la rejilla (exp40):
    - criterio geométrico siempre activado, sin él el crecimiento se escapa al fondo.
    - color: H (el mejor), ab o Crb. Cada uno tiene su rango de tolerancia.
    - factor del círculo envolvente de 1.0 a 1.3.
    - semillas de Otsu o por percentil.

Es bastante más lento que Otsu (0.3 s por imagen).

Uso:
    uv run python scripts/optimizar.py bus40 --pruebas 60
"""

from src.optimizacion import sugerir_postprocesado, sugerir_preprocesado


def espacio(trial):
    """Define los valores que puede probar Optuna en cada prueba.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        dict: experimento con el formato de src/evaluacion.py.
    """
    params = {"geometrico": True}
    params["color"] = trial.suggest_categorical("color", ["H", "ab", "Crb"])
    # H y las otras dos opciones tienen escalas distintas, por eso cada una tiene su tolerancia
    if params["color"] == "H":
        params["tolerancia"] = trial.suggest_float("tolerancia_H", 1.0, 10.0)
    else:
        params["tolerancia"] = trial.suggest_float("tolerancia_crominancia", 4.0, 20.0)
    params["factor"] = trial.suggest_float("factor", 1.0, 1.3)
    params["iteraciones"] = trial.suggest_int("iteraciones", 10, 40)
    params["semillas"] = trial.suggest_categorical("semillas", ["otsu", "percentil"])
    if params["semillas"] == "percentil":
        params["percentil"] = trial.suggest_float("percentil", 2.0, 8.0)
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": ("crecimiento", params),
        "postprocesado": sugerir_postprocesado(trial),
    }
