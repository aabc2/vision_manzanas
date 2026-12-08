"""Optuna: umbrales fijos, preprocesado común y postprocesado común."""

from src.optimizacion import sugerir_preprocesado, sugerir_postprocesado


def espacio(trial):
    modalidad = trial.suggest_categorical("modalidad", ["Cr", "b", "Cr_b_and", "Cr_b_or"])
    parametros = {
        "canal": "b" if modalidad == "b" else "Cr",
        "minimo": trial.suggest_int("minimo", 125, 185, step=5),
    }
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
