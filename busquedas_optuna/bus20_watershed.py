"""Optuna: marcadores Watershed, preprocesado y postprocesado comunes."""

from src.optimizacion import sugerir_preprocesado, sugerir_postprocesado


def espacio(trial):
    semillas = trial.suggest_categorical("semillas", ["distancia", "erosion"])
    parametros = {
        "umbral_cr": trial.suggest_int("umbral_cr", 130, 175, step=5),
        "umbral_b": trial.suggest_int("umbral_b", 130, 175, step=5),
        "operacion": trial.suggest_categorical("operacion", ["or", "and"]),
        "apertura_k": trial.suggest_categorical("apertura_k", [1, 3, 5]),
        "dilatacion_k": trial.suggest_categorical("dilatacion_k", [3, 5]),
        "iter_dilatacion": trial.suggest_int("iter_dilatacion", 1, 3),
        "semillas": semillas,
    }
    if semillas == "distancia":
        parametros["distancia_rel"] = trial.suggest_float("distancia_rel", 0.20, 0.65, step=0.05)
    else:
        parametros["erosion_k"] = trial.suggest_categorical("erosion_k", [3, 5, 7])
    return {
        "preprocesado": sugerir_preprocesado(trial),
        "modelo": ("watershed", parametros),
        "postprocesado": sugerir_postprocesado(trial),
        "escala": 0.5,
    }
