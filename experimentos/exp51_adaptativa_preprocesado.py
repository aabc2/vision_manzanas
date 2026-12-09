from src.preprocesado.variantes import PREPROCESADOS

MEJORES = {
    "media_Cr_or_b_b301_C-30": ("adaptativa_combinada", {
        "canales": ("Cr", "b"), "operacion": "or", "metodo": "media", "bloque": 301, "C": -30}),
    "niblack_Cr_and_b_b401_k0.5": ("adaptativa_combinada", {
        "canales": ("Cr", "b"), "operacion": "and", "metodo": "niblack", "bloque": 401, "k": 0.5, "C": -5}),
}

EXPERIMENTOS = [
    {
        "nombre": f"exp51_adapt_{id_modelo}_{id_pre}",
        "descripcion": f"Adaptativa {id_modelo} con preprocesado {id_pre}",
        "preprocesado": pasos,
        "modelo": modelo,
    }
    for id_modelo, modelo in MEJORES.items()
    for id_pre, pasos in PREPROCESADOS.items()
]