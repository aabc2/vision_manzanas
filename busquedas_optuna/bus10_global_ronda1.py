"""Búsqueda con Optuna del umbral global, ronda 1.

Optuna elige a la vez el canal (o la combinación de Cr y b*), los umbrales,
el preprocesado y el postprocesado comunes.

Uso:
    uv run python scripts/optimizar.py bus10 --pruebas 100
    uv run python scripts/optimizar.py bus10 --evaluar-test     # al final
"""

from src.optimizacion import sugerir_preprocesado, sugerir_postprocesado


def espacio(trial):
    """Define los valores que puede probar Optuna en cada prueba.

    Parámetros:
        trial (optuna.Trial): prueba actual de Optuna.

    Devuelve:
        dict: experimento con el formato de src/evaluacion.py.
    """
    # un canal solo (Cr o b) o los dos combinados con and u or
    modalidad = trial.suggest_categorical("modalidad", ["Cr", "b", "Cr_b_and", "Cr_b_or"])
    parametros = {
        "canal": "b" if modalidad == "b" else "Cr",
        "minimo": trial.suggest_int("minimo", 125, 185, step=5),
    }
    # el segundo canal solo existe en las combinaciones
    if modalidad.startswith("Cr_b_"):
        parametros.update({
            "canal2": "b",
            "minimo2": trial.suggest_int("minimo2", 125, 185, step=5),
            "operacion": "and" if modalidad.endswith("and") else "or",
        })
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": ("umbral_global", parametros),
        "postprocesado": sugerir_postprocesado(trial),
        "escala": 1.0,
    }
